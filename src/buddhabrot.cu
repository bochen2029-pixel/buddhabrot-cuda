// Buddhabrot CUDA kernels — v4.
//
// Algorithm contract (unchanged from the TheCymaera reference):
//   Per-orbit-STEP channel writes. For each escaping orbit, replay it; at step
//   i the R channel is incremented if i <= budget_r, G if i <= budget_g, B if
//   i <= budget_b. Sample disk radius 2.5 at origin, bailout |z|^2 > 16,
//   canonical 90-degree rotation.
//
// v4 changes (BUILD_LOG.md 2026-06-10):
//   1. uint64 histogram with importance-sampling weights. Every deposit is
//      w = kHistScale * p_uniform(c) / p_mix(c), stochastically rounded, so
//      the histogram is an unbiased estimate of the uniform-disk reference
//      measure regardless of how c was drawn. Pure uniform => w = kHistScale.
//   2. Defensive mixture sampling: uniform disk + global boundary map +
//      view-hit map, drawn via Vose alias tables. Replaces Metropolis-
//      Hastings (whose unweighted deposits overcounted long orbits by a
//      factor of E, the source of the v2/v3 deep-zoom sepia bias).
//   3. No atomicMax in the deposit path (the old per-increment global
//      atomicMax was a 3-address contention point). Display statistics come
//      from the EQ pass.
//   4. Pixel projection in double with the rotation as an exact axis swap;
//      orbit iteration in float32, or double-single (df64) at deep zoom.
//   5. Display: per-channel histogram equalisation over log2-domain bins
//      with CLAHE-style clipping and a temporally smoothed CDF, blended with
//      the legacy reference curve by eq_strength.
//   All kernels are launched on a caller stream; nothing here synchronises.

#include "buddhabrot.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>

namespace {

using buddhabrot::kImapGrid;
using buddhabrot::kImapCells;
using buddhabrot::kEqBins;
using buddhabrot::kHistScale;
using buddhabrot::kRefineSlots;
using buddhabrot::kSubGrid;
using buddhabrot::kSubCells;

#define CK(call) do {                                                    \
    cudaError_t e = (call);                                              \
    if (e != cudaSuccess) {                                              \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",             \
                     #call, __FILE__, __LINE__, cudaGetErrorString(e));  \
    }                                                                    \
} while (0)

// ---------------- RNG ----------------

__device__ __forceinline__ uint32_t pcg_hash(uint32_t input) {
    uint32_t state = input * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float u01(uint32_t& s) {
    return (float)xorshift32(s) * (1.0f / 4294967296.0f);
}

// ---------------- double-single (df64) arithmetic ----------------
//
// Two-float arithmetic per Dekker/Knuth, ~2^-47 relative precision. The
// project compiles CUDA with --use_fast_math, which permits mul+add
// contraction — that would silently break TwoProd/TwoSum, so every operation
// here uses the explicitly rounded intrinsics, which fast-math cannot touch.

struct ds { float hi, lo; };

__device__ __forceinline__ ds ds_from_double(double d) {
    float hi = (float)d;
    float lo = (float)(d - (double)hi);
    return { hi, lo };
}

__device__ __forceinline__ double ds_to_double(ds a) {
    return (double)a.hi + (double)a.lo;
}

__device__ __forceinline__ ds two_sum(float a, float b) {
    float s  = __fadd_rn(a, b);
    float bb = __fsub_rn(s, a);
    float err = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
    return { s, err };
}

__device__ __forceinline__ ds two_prod(float a, float b) {
    float p = __fmul_rn(a, b);
    float e = __fmaf_rn(a, b, -p);
    return { p, e };
}

__device__ __forceinline__ ds ds_renorm(float hi, float lo) {
    float s = __fadd_rn(hi, lo);
    float e = __fadd_rn(__fsub_rn(hi, s), lo);
    return { s, e };
}

__device__ __forceinline__ ds ds_add(ds a, ds b) {
    ds s = two_sum(a.hi, b.hi);
    float lo = __fadd_rn(__fadd_rn(s.lo, a.lo), b.lo);
    return ds_renorm(s.hi, lo);
}

__device__ __forceinline__ ds ds_neg(ds a) { return { -a.hi, -a.lo }; }

__device__ __forceinline__ ds ds_sub(ds a, ds b) { return ds_add(a, ds_neg(b)); }

__device__ __forceinline__ ds ds_mul(ds a, ds b) {
    ds p = two_prod(a.hi, b.hi);
    float cross = __fadd_rn(__fmul_rn(a.hi, b.lo), __fmul_rn(a.lo, b.hi));
    float lo = __fadd_rn(p.lo, cross);
    return ds_renorm(p.hi, lo);
}

// Multiply by 2 is exact in binary floating point.
__device__ __forceinline__ ds ds_mul2(ds a) { return { a.hi * 2.0f, a.lo * 2.0f }; }

// ---------------- projection ----------------
//
// World -> pixel with the canonical Buddha rotation. rotation = pi/2 always,
// so instead of cos/sin (whose float32 values are not exactly {0,-1} and
// introduced a tiny shear in v1..v3) the rotation is the exact axis swap:
//   rx = oy, ry = -ox.
// Projection runs in double regardless of orbit precision: float32 binning
// caused visible Moire/banding past ~1e3 zoom even when the orbit itself was
// still accurate enough.

struct ProjParams {
    double cx, cy;        // view centre
    double half_w, half_h;
    double sx, sy;        // W / (2*half_w), H / (2*half_h)
    int    W, H;
};

__device__ __forceinline__ int2 project(double wx, double wy, const ProjParams& v) {
    double ox = wx - v.cx;
    double oy = wy - v.cy;
    double rx = oy;
    double ry = -ox;
    int px = (int)floor((rx + v.half_w) * v.sx);
    int py = (int)floor((ry + v.half_h) * v.sy);
    return make_int2(px, py);
}

// ---------------- c-space maps ----------------

__device__ __forceinline__ int cell_of(float cre, float cim) {
    const float k = (float)kImapGrid / 5.0f;       // domain [-2.5, 2.5]
    int ix = (int)((cre + 2.5f) * k);
    int iy = (int)((cim + 2.5f) * k);
    if (ix < 0 || ix >= kImapGrid || iy < 0 || iy >= kImapGrid) return -1;
    return iy * kImapGrid + ix;
}

// ---------------- orbit iteration ----------------

// Escape test with Brent-style periodicity bailout: interior orbits converge
// to attracting cycles, so compare against a reference point saved at
// power-of-two step indices and bail as soon as the orbit returns within
// ~1e-11 of it. Interior proposals would otherwise burn the FULL budget
// (10k+ iterations at deep zoom) for zero contribution — near the boundary,
// where the guided sampler concentrates, that is most of the compute.
template <bool USE_DS>
__device__ __forceinline__ int orbit_escape(double c_re, double c_im, int max_iter) {
    if constexpr (!USE_DS) {
        const float cx = (float)c_re, cy = (float)c_im;
        float zx = 0.0f, zy = 0.0f;
        float rx = 0.0f, ry = 0.0f;       // periodicity reference
        int next_save = 8;
        int it = 0;
        while (it < max_iter) {
            float zx2 = zx * zx;
            float zy2 = zy * zy;
            float nzx = zx2 - zy2 + cx;
            zy = 2.0f * zx * zy + cy;
            zx = nzx;
            it++;
            if (zx * zx + zy * zy > 16.0f) return it;
            float dx = zx - rx, dy = zy - ry;
            // Periodicity bailout: |delta|^2 threshold. Phase 6c loosened from
            // 1e-22 to 1e-18 (~3e-9 |delta|) — catches attracting cycles ~2
            // save-intervals sooner, halving worst-case interior-orbit cost
            // near the boundary where guiding concentrates. Conservative: a
            // slow escaper diverges past 16 long before its orbit repeats this
            // closely, so false positives are rare.
            if (dx * dx + dy * dy < 1e-18f) return -1;   // cycle: interior
            if (it == next_save) { rx = zx; ry = zy; next_save <<= 1; }
        }
        return -1;   // interior
    } else {
        const ds cx = ds_from_double(c_re), cy = ds_from_double(c_im);
        ds zx = { 0, 0 }, zy = { 0, 0 };
        float rx = 0.0f, ry = 0.0f;
        int next_save = 8;
        int it = 0;
        while (it < max_iter) {
            ds zx2 = ds_mul(zx, zx);
            ds zy2 = ds_mul(zy, zy);
            ds nzx = ds_add(ds_sub(zx2, zy2), cx);
            zy = ds_add(ds_mul2(ds_mul(zx, zy)), cy);
            zx = nzx;
            it++;
            float mag = __fadd_rn(__fmul_rn(zx.hi, zx.hi), __fmul_rn(zy.hi, zy.hi));
            if (mag > 16.0f) return it;
            float dx = zx.hi - rx, dy = zy.hi - ry;
            if (dx * dx + dy * dy < 1e-18f) return -1;   // cycle: interior (Phase 6c)
            if (it == next_save) { rx = zx.hi; ry = zy.hi; next_save <<= 1; }
        }
        return -1;
    }
}

// Replay `iterations` steps verbatim (no bailout check — the orbit may
// overshoot the escape radius briefly and still be on the visible image),
// depositing weight w per channel under the step gates. Returns the number
// of steps that landed NEAR the viewport (a 4x-span window) — the guide maps
// learn from close approaches too, which converges them far faster at deep
// zoom where exact crossings are rare. Deposits remain strictly in-bounds.
// Optional sum(w^2) deposit value for slot 3 (kW2Scale fixed point, descaled^2
// units). Zero when tracking is off — the deposit branch skips the atomic.
__device__ __forceinline__ unsigned long long w2_of(float wf, bool track) {
    if (!track) return 0ull;
    float d = wf * (1.0f / (float)kHistScale);
    return (unsigned long long)(d * d * (float)buddhabrot::kW2Scale + 0.5f);
}

template <bool USE_DS>
__device__ __forceinline__ int orbit_replay_deposit(
    double c_re, double c_im, int iterations,
    int budget_r, int budget_g, int budget_b,
    unsigned long long w, unsigned long long w2,
    unsigned long long* hist, const ProjParams& v,
    int* strict_out
) {
    int near_hits = 0;
    int strict = 0;
    if constexpr (!USE_DS) {
        const float cx = (float)c_re, cy = (float)c_im;
        float zx = 0.0f, zy = 0.0f;
        for (int i = 0; i < iterations; i++) {
            float zx2 = zx * zx;
            float zy2 = zy * zy;
            float nzx = zx2 - zy2 + cx;
            zy = 2.0f * zx * zy + cy;
            zx = nzx;
            int2 p = project((double)zx, (double)zy, v);
            if (p.x > -2 * v.W && p.x < 3 * v.W && p.y > -2 * v.H && p.y < 3 * v.H) {
                near_hits++;
                if (p.x >= 0 && p.y >= 0 && p.x < v.W && p.y < v.H) {
                    strict++;
                    if (w) {
                        size_t idx = ((size_t)p.y * v.W + p.x) * 4;
                        if (i <= budget_r) atomicAdd(&hist[idx + 0], w);
                        if (i <= budget_g) atomicAdd(&hist[idx + 1], w);
                        if (i <= budget_b) atomicAdd(&hist[idx + 2], w);
                        if (w2) atomicAdd(&hist[idx + 3], w2);
                    }
                }
            }
        }
    } else {
        const ds cx = ds_from_double(c_re), cy = ds_from_double(c_im);
        ds zx = { 0, 0 }, zy = { 0, 0 };
        for (int i = 0; i < iterations; i++) {
            ds zx2 = ds_mul(zx, zx);
            ds zy2 = ds_mul(zy, zy);
            ds nzx = ds_add(ds_sub(zx2, zy2), cx);
            zy = ds_add(ds_mul2(ds_mul(zx, zy)), cy);
            zx = nzx;
            int2 p = project(ds_to_double(zx), ds_to_double(zy), v);
            if (p.x > -2 * v.W && p.x < 3 * v.W && p.y > -2 * v.H && p.y < 3 * v.H) {
                near_hits++;
                if (p.x >= 0 && p.y >= 0 && p.x < v.W && p.y < v.H) {
                    strict++;
                    if (w) {
                        size_t idx = ((size_t)p.y * v.W + p.x) * 4;
                        if (i <= budget_r) atomicAdd(&hist[idx + 0], w);
                        if (i <= budget_g) atomicAdd(&hist[idx + 1], w);
                        if (i <= budget_b) atomicAdd(&hist[idx + 2], w);
                        if (w2) atomicAdd(&hist[idx + 3], w2);
                    }
                }
            }
        }
    }
    if (strict_out) *strict_out = strict;
    return near_hits;
}

// ---------------- guided sampling kernel ----------------

struct SampleDev {
    unsigned long long* hist;
    ProjParams view;
    int budget_r, budget_g, budget_b, max_iter;
    int samples_per_thread;
    uint32_t seed;

    float alpha_uniform, alpha_global, alpha_view;
    const float*    prob_global;
    const uint32_t* alias_global;
    const float*    thresh_global;
    const float*    prob_view;
    const uint32_t* alias_view;
    const float*    thresh_view;

    const int*      cell_slot;     // refinement: L0 cell -> slot or -1
    const float*    prob_sub;      // [kRefineSlots * kSubCells]
    const uint32_t* alias_sub;
    const float*    thresh_sub;
    unsigned int*   sub_counts;

    unsigned int* imap_global;
    unsigned int* imap_view;

    double2*            ring;       // crossing c-values for the MH miner
    unsigned int*       ring_meta;
    unsigned long long* mh_stats;   // [0] sum strict_hits*w, [1] sum w

    // MIS across the two estimators (balance heuristic). When the miner is
    // running with proposal share f, every deposit from EITHER stream is
    // weighted against the combined density
    //   q(c) = (1-f) * p_mix(c) + f * pi_mh(c),  pi_mh = E(c) * p_u / b.
    // This is what kills fireflies: a lucky uniform draw landing on a
    // crossing family is exactly where pi_mh is enormous, so its weight
    // collapses to the miner's scale instead of kHistScale/alpha_uniform.
    float mis_share = 0.0f;        // f
    float inv_b     = 0.0f;        // 1/b

    bool  track_w2  = false;       // accumulate sum(w^2) into pixel slot 3
};

__device__ __forceinline__ int sub_of(float cre, float cim);

// Mixture density at c, shared by the sampler and the miner. Outputs the
// cell/slot/sub indices for reuse (map updates).
__device__ __forceinline__ float eval_pmix(
    const SampleDev& p, float cre, float cim,
    int* out_cell, int* out_slot, int* out_sub
) {
    const float p_u_disk = 1.0f / (3.14159265359f * 6.25f);
    const float cells_per_area = ((float)kImapGrid / 5.0f) * ((float)kImapGrid / 5.0f);
    const int cell = cell_of(cre, cim);
    const bool refine = (p.cell_slot != nullptr) && (p.prob_sub != nullptr);
    const int slot = (refine && cell >= 0) ? p.cell_slot[cell] : -1;
    const int sub  = (slot >= 0) ? sub_of(cre, cim) : 0;
    float p_mix = p.alpha_uniform * p_u_disk;
    if (p.alpha_global > 0.0f && cell >= 0)
        p_mix += p.alpha_global * p.prob_global[cell] * cells_per_area;
    if (p.alpha_view > 0.0f && cell >= 0) {
        float pv = p.prob_view[cell] * cells_per_area;
        if (slot >= 0)
            pv *= p.prob_sub[(size_t)slot * kSubCells + sub] * (float)kSubCells;
        p_mix += p.alpha_view * pv;
    }
    *out_cell = cell;
    *out_slot = slot;
    *out_sub  = sub;
    return p_mix;
}

// Balance-heuristic deposit weight (in kHistScale units) for a c with strict
// viewport-hit count E, drawn under combined sampling.
__device__ __forceinline__ float mis_weight(
    const SampleDev& p, float p_mix, int strict
) {
    const float p_u_disk = 1.0f / (3.14159265359f * 6.25f);
    float q = p_mix;
    if (p.mis_share > 0.0f) {
        float pi_mh = (float)strict * p_u_disk * p.inv_b;
        q = (1.0f - p.mis_share) * p_mix + p.mis_share * pi_mh;
    }
    return (float)kHistScale * p_u_disk / q;
}

__device__ __forceinline__ uint32_t draw_alias_index(
    uint32_t& s, const uint32_t* alias, const float* thresh, uint32_t n
) {
    uint32_t j = xorshift32(s) % n;
    float v = u01(s);
    return (v < thresh[j]) ? j : alias[j];
}

__device__ __forceinline__ float2 jitter_cell(uint32_t& s, uint32_t cell) {
    int iy = (int)(cell / kImapGrid);
    int ix = (int)(cell % kImapGrid);
    const float cs = 5.0f / (float)kImapGrid;
    float cre = -2.5f + ((float)ix + u01(s)) * cs;
    float cim = -2.5f + ((float)iy + u01(s)) * cs;
    return make_float2(cre, cim);
}

// Sub-cell index of c within its L0 cell (kSubGrid x kSubGrid).
__device__ __forceinline__ int sub_of(float cre, float cim) {
    const float k = (float)kImapGrid / 5.0f;
    float fx = (cre + 2.5f) * k;
    float fy = (cim + 2.5f) * k;
    int sx = (int)((fx - floorf(fx)) * (float)kSubGrid);
    int sy = (int)((fy - floorf(fy)) * (float)kSubGrid);
    sx = min(max(sx, 0), kSubGrid - 1);
    sy = min(max(sy, 0), kSubGrid - 1);
    return sy * kSubGrid + sx;
}

template <bool USE_DS>
__global__ void __launch_bounds__(256) k_sample(SampleDev p) {
    uint32_t state = pcg_hash(p.seed + (blockIdx.x * blockDim.x + threadIdx.x) * 747796405u + 1u);
    if (state == 0u) state = 1u;

    // Per-block aggregation of the b-estimate sums (one global atomic per
    // block instead of one per proposal).
    __shared__ unsigned long long s_sum_hw, s_sum_w;
    if (threadIdx.x == 0) { s_sum_hw = 0; s_sum_w = 0; }
    __syncthreads();

    // Uniform-disk density (the reference measure).
    const float p_u_disk = 1.0f / (3.14159265359f * 6.25f);

    const bool refine = (p.cell_slot != nullptr) && (p.prob_sub != nullptr)
                     && (p.alias_sub != nullptr) && (p.thresh_sub != nullptr);

    for (int s = 0; s < p.samples_per_thread; s++) {
        // ---- draw c from the defensive mixture ----
        float pick = u01(state);
        float cre, cim;
        bool from_uniform = false;
        if (pick < p.alpha_uniform || (p.alpha_global <= 0.0f && p.alpha_view <= 0.0f)) {
            // uniform disk, area-uniform via sqrt radial
            float t = 6.28318530718f * u01(state);
            float r = 2.5f * sqrtf(u01(state));
            cre = r * cosf(t);
            cim = r * sinf(t);
            from_uniform = true;
        } else if (pick < p.alpha_uniform + p.alpha_global) {
            uint32_t cell = draw_alias_index(state, p.alias_global, p.thresh_global,
                                             (uint32_t)kImapCells);
            float2 c = jitter_cell(state, cell);
            cre = c.x; cim = c.y;
        } else {
            uint32_t cell = draw_alias_index(state, p.alias_view, p.thresh_view,
                                             (uint32_t)kImapCells);
            int slot = refine ? p.cell_slot[cell] : -1;
            if (slot >= 0) {
                // refined cell: draw a sub-cell, jitter within it
                uint32_t sub = draw_alias_index(state,
                                                p.alias_sub  + (size_t)slot * kSubCells,
                                                p.thresh_sub + (size_t)slot * kSubCells,
                                                (uint32_t)kSubCells);
                int iy = (int)(cell / kImapGrid), ix = (int)(cell % kImapGrid);
                int sy = (int)(sub / kSubGrid),  sx = (int)(sub % kSubGrid);
                const float cs  = 5.0f / (float)kImapGrid;
                const float scs = cs / (float)kSubGrid;
                cre = -2.5f + (float)ix * cs + ((float)sx + u01(state)) * scs;
                cim = -2.5f + (float)iy * cs + ((float)sy + u01(state)) * scs;
            } else {
                float2 c = jitter_cell(state, cell);
                cre = c.x; cim = c.y;
            }
        }

        // ---- mixture density at c and IS weight (b-estimate bookkeeping
        //      always uses the PURE mixture weight, independent of MIS) ----
        const bool in_disk = (cre * cre + cim * cim) <= 6.25f;
        if (!in_disk) continue;            // outside the reference measure: weight 0
        int cell, slot, sub;
        const float p_mix = eval_pmix(p, cre, cim, &cell, &slot, &sub);
        if (p_mix <= 0.0f) continue;

        const float wf = (float)kHistScale * p_u_disk / p_mix;
        unsigned long long w = (unsigned long long)wf;
        float frac = wf - (float)w;
        if (u01(state) < frac) w += 1;
        if (p.mh_stats) atomicAdd(&s_sum_w, w);
        if (w == 0) continue;              // Russian-roulette: skip the whole orbit

        // ---- orbit ----
        int it = orbit_escape<USE_DS>(cre, cim, p.max_iter);
        if (it < 0) continue;              // interior

        // Global boundary map: escape-length density. Fed only by the uniform
        // component so the map stays an unbiased boundary estimate (guided
        // draws feeding it back would compound their own bias).
        if (from_uniform && p.imap_global && cell >= 0)
            atomicAdd(&p.imap_global[cell], (unsigned int)min(it, 1023));

        int strict = 0;
        int hits;
        if (p.mis_share > 0.0f) {
            // MIS active: count first, then deposit at the balance-heuristic
            // weight (which depends on the strict count). Non-crossing orbits
            // pay one replay either way; crossers pay one extra — rare here.
            hits = orbit_replay_deposit<USE_DS>(
                cre, cim, it, p.budget_r, p.budget_g, p.budget_b, 0ull, 0ull,
                p.hist, p.view, &strict);
            if (strict > 0) {
                float wf2 = mis_weight(p, p_mix, strict);
                unsigned long long wmis = (unsigned long long)wf2;
                if (u01(state) < wf2 - (float)wmis) wmis += 1;
                if (wmis > 0) {
                    int dummy = 0;
                    orbit_replay_deposit<USE_DS>(
                        cre, cim, it, p.budget_r, p.budget_g, p.budget_b, wmis,
                        w2_of(wf2, p.track_w2), p.hist, p.view, &dummy);
                }
            }
        } else {
            hits = orbit_replay_deposit<USE_DS>(
                cre, cim, it, p.budget_r, p.budget_g, p.budget_b, w,
                w2_of(wf, p.track_w2), p.hist, p.view, &strict);
        }

        // Crossing support: feed the b estimate and the miner's seed ring.
        // The ring is cell-stratified: a crossing pushes into the stratum for
        // its c-space cell, evicting the oldest entry there (FIFO). This keeps
        // crossings spread across distinct c-space regions so the miner
        // explores more distinct families instead of re-walking one cluster.
        if (strict > 0) {
            if (p.mh_stats)
                atomicAdd(&s_sum_hw, (unsigned long long)strict * w);
            if (p.ring && p.ring_meta) {
                atomicAdd(&p.ring_meta[0], 1u);   // global count (empty check)
                unsigned int stratum = (cell >= 0)
                    ? (unsigned int)cell % (unsigned int)buddhabrot::kRingStrata
                    : 0u;
                unsigned int cur = atomicAdd(&p.ring_meta[1 + stratum], 1u)
                                 % (unsigned int)buddhabrot::kRingPerStratum;
                size_t slot_i = (size_t)stratum * buddhabrot::kRingPerStratum + cur;
                p.ring[slot_i] = make_double2(cre, cim);
            }
        }

        // View map: raw near-viewport hits. Deliberately NOT effort-corrected
        // — a guided draw feeding its own cell back is a rich-get-richer bias
        // in the GUIDE only (the image stays unbiased via the weights), and
        // raw counts are what lets the map warm up at deep zoom, where the
        // corrected contribution would shrink with the weights and stall the
        // bootstrap. Over-concentration is kept in check by the per-rebuild
        // halving and the defensive uniform/global components.
        if (p.imap_view && cell >= 0 && hits > 0) {
            unsigned int h = (unsigned int)min(hits, 4095);
            atomicAdd(&p.imap_view[cell], h);
            if (slot >= 0 && p.sub_counts)
                atomicAdd(&p.sub_counts[(size_t)slot * kSubCells + sub], h);
        }
    }

    __syncthreads();
    if (p.mh_stats && threadIdx.x == 0) {
        if (s_sum_hw) atomicAdd(&p.mh_stats[0], s_sum_hw);
        if (s_sum_w)  atomicAdd(&p.mh_stats[1], s_sum_w);
    }
}

// ---------------- Metropolis miner ----------------
//
// Chains live where the mixture stream found crossings and walk locally with
// log-uniform mutation radii. Every escaping proposal with strict hits E' is
// deposited at the MIS balance-heuristic weight (shared with the sampler),
// which at mined c-values reduces to ~b/(f*E') — so a state's deposit mass
// cancels its visitation frequency and the long-orbit overcounting that
// produced the v2/v3 sepia cannot recur. Acceptance alpha = E'/E keeps the
// chain on pi(c) ∝ E(c). Respawn from the ring on stale epoch, dead energy,
// or a 5% kick (keeps chains spread over every discovered crossing family).

struct MhDev {
    SampleDev base;                 // view/budgets/guide tables/MIS terms
    int steps_per_chain;
    uint32_t epoch;
    buddhabrot::MhChain* chains;
    const double2* ring;
    const unsigned int* ring_meta;
};

template <bool USE_DS>
__global__ void __launch_bounds__(256) k_mh(MhDev p) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= buddhabrot::kMhChains) return;
    buddhabrot::MhChain st = p.chains[tid];
    uint32_t state = st.rng;
    if (state == 0u) {
        state = pcg_hash(p.base.seed + tid * 747796405u + 1u);
        if (state == 0u) state = 1u;
    }

    // Cell-stratified ring read (Phase 5): pick a random non-empty stratum,
    // then a random entry within it. This spreads miner respawns across
    // distinct c-space regions (the strata are keyed by cell), so the chain
    // explores more crossing families instead of re-walking one cluster.
    if (p.ring_meta[0] == 0u) { p.chains[tid].rng = state; return; }

    const float sigma_cap = (float)p.base.view.half_h;

    for (int s = 0; s < p.steps_per_chain; s++) {
        double pcx, pcy;
        bool respawn = (st.epoch != p.epoch) || (st.energy <= 0.0f)
                    || (u01(state) < 0.05f);
        if (respawn) {
            // Try a few strata to find a non-empty one; fall back to mutating
            // the current state if the ring is still sparse (early frames).
            double2 c = make_double2(st.cx, st.cy);
            for (int tries = 0; tries < 4; tries++) {
                unsigned int stratum = xorshift32(state)
                                     % (unsigned int)buddhabrot::kRingStrata;
                unsigned int cur = p.ring_meta[1 + stratum];
                if (cur == 0u) continue;
                unsigned int n = min(cur, (unsigned int)buddhabrot::kRingPerStratum);
                unsigned int k = xorshift32(state) % n;
                c = p.ring[(size_t)stratum * buddhabrot::kRingPerStratum + k];
                break;
            }
            pcx = c.x; pcy = c.y;
        } else {
            // Log-uniform mutation radius spanning 8 decades below the
            // viewport scale (Boswell's design). Orbit sensitivity to c grows
            // exponentially with the step index, so the radius that preserves
            // a crossing varies wildly per orbit — the log-uniform proposal
            // lets the acceptance test self-select productive scales instead
            // of committing to one sigma that is wrong almost everywhere.
            float r = sigma_cap * exp10f(-8.0f * u01(state));
            float ang = 6.2831853f * u01(state);
            pcx = st.cx + (double)(r * cosf(ang));
            pcy = st.cy + (double)(r * sinf(ang));
        }
        if (pcx * pcx + pcy * pcy > 6.25) continue;   // outside reference disk

        int it = orbit_escape<USE_DS>(pcx, pcy, p.base.max_iter);
        if (it < 0) continue;

        // Count strict hits first (w = 0 replay), then deposit at the shared
        // MIS weight evaluated for this c and E'.
        int strict = 0;
        orbit_replay_deposit<USE_DS>(pcx, pcy, it,
                                     p.base.budget_r, p.base.budget_g, p.base.budget_b,
                                     0ull, 0ull, p.base.hist, p.base.view, &strict);
        if (strict <= 0) continue;

        int cell, slot, sub;
        float p_mix = eval_pmix(p.base, (float)pcx, (float)pcy, &cell, &slot, &sub);
        float wf = mis_weight(p.base, p_mix, strict);
        unsigned long long w = (unsigned long long)wf;
        if (u01(state) < wf - (float)w) w += 1;
        if (w > 0) {
            int dummy = 0;
            orbit_replay_deposit<USE_DS>(pcx, pcy, it,
                                         p.base.budget_r, p.base.budget_g, p.base.budget_b,
                                         w, w2_of(wf, p.base.track_w2),
                                         p.base.hist, p.base.view, &dummy);
        }

        // Mined crossings are the strongest guide signal — feed the maps.
        if (p.base.imap_view && cell >= 0) {
            unsigned int h = (unsigned int)min(strict, 4095);
            atomicAdd(&p.base.imap_view[cell], h);
            if (slot >= 0 && p.base.sub_counts)
                atomicAdd(&p.base.sub_counts[(size_t)slot * kSubCells + sub], h);
        }

        // Metropolis accept on energy ratio (respawn always adopts).
        float E_prop = (float)strict;
        bool accept = respawn || (E_prop >= st.energy)
                   || (u01(state) * st.energy < E_prop);
        if (accept) {
            st.cx = pcx;
            st.cy = pcy;
            st.energy = E_prop;
            st.epoch = p.epoch;
        }
    }
    st.rng = state;
    p.chains[tid] = st;
}

// ---------------- histogram equalisation ----------------
//
// Fixed 512 log2-domain bins (8 per octave) cover any uint64 count with no
// dependence on a global max — which is what lets the whole display pipeline
// stay on-device with zero host round-trips.

__device__ __forceinline__ int eq_bin_of(unsigned long long v) {
    float lv = log2f((float)v + 1.0f);
    int b = (int)(lv * 8.0f);
    return min(max(b, 0), kEqBins - 1);
}

__global__ void k_eq_accum(
    const unsigned long long* __restrict__ hist, long long n_pixels,
    unsigned int* __restrict__ bins
) {
    __shared__ unsigned int sbins[3 * kEqBins];
    for (int i = threadIdx.x; i < 3 * kEqBins; i += blockDim.x) sbins[i] = 0;
    __syncthreads();

    for (long long i = blockIdx.x * blockDim.x + threadIdx.x;
         i < n_pixels;
         i += (long long)gridDim.x * blockDim.x) {
        size_t base = (size_t)i * 4;
        #pragma unroll
        for (int ch = 0; ch < 3; ch++) {
            unsigned long long v = hist[base + ch];
            if (v) atomicAdd(&sbins[ch * kEqBins + eq_bin_of(v)], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 3 * kEqBins; i += blockDim.x)
        if (sbins[i]) atomicAdd(&bins[i], sbins[i]);
}

// Single-block finalize: CLAHE clip -> prefix sum -> normalise -> EMA against
// the previous CDF -> stats. Also zeroes the bin scratch for the next frame.
//
// The clip-redistribution and the CDF are confined to the OCCUPIED bin span
// [lo, hi]: the 512 fixed bins cover all of uint64, but real data spans a few
// dozen octaves at most, and spreading redistributed mass over empty bins
// would compress the usable tonal range into a gray sliver (Ward Larson's
// operator likewise builds its histogram over the actual data range).
__global__ void k_eq_finalize(
    unsigned int* __restrict__ bins,
    float* __restrict__ cdf,            // 3 * kEqBins, persistent
    float* __restrict__ stats,          // 8 floats
    long long n_pixels,
    float clip_limit, float ema_alpha, int reset
) {
    __shared__ float sh[kEqBins];
    __shared__ float s_total, s_clip_total;
    __shared__ int   s_hi_bin, s_lo_bin;
    const int tid = threadIdx.x;

    float nonzero_total[3];

    for (int ch = 0; ch < 3; ch++) {
        float raw = (float)bins[ch * kEqBins + tid];

        // total
        sh[tid] = raw;
        __syncthreads();
        for (int off = kEqBins / 2; off > 0; off >>= 1) {
            if (tid < off) sh[tid] += sh[tid + off];
            __syncthreads();
        }
        if (tid == 0) s_total = sh[0];
        __syncthreads();
        const float total = s_total;
        nonzero_total[ch] = total;

        // highest occupied bin -> approximate channel max (upper bin edge)
        sh[tid] = (raw > 0.0f) ? (float)tid : -1.0f;
        __syncthreads();
        for (int off = kEqBins / 2; off > 0; off >>= 1) {
            if (tid < off) sh[tid] = fmaxf(sh[tid], sh[tid + off]);
            __syncthreads();
        }
        if (tid == 0) s_hi_bin = (int)sh[0];
        __syncthreads();
        const int hi = s_hi_bin;
        if (tid == 0 && stats)
            stats[ch] = (hi >= 0) ? exp2f(((float)hi + 1.0f) * 0.125f) : 1.0f;

        // lowest occupied bin
        sh[tid] = (raw > 0.0f) ? (float)tid : (float)kEqBins;
        __syncthreads();
        for (int off = kEqBins / 2; off > 0; off >>= 1) {
            if (tid < off) sh[tid] = fminf(sh[tid], sh[tid + off]);
            __syncthreads();
        }
        if (tid == 0) s_lo_bin = (int)sh[0];
        __syncthreads();
        const int lo = s_lo_bin;
        const float span = (float)max(hi - lo + 1, 1);

        // clip + redistribute within [lo, hi]
        // (clip_limit = 1 -> flat occupied bins -> pure log-density display)
        float val;
        if (total <= 0.0f) {
            val = 1.0f;   // empty channel: identity ramp
        } else {
            float cap = clip_limit * total / span;
            float clipped = fminf(raw, cap);
            sh[tid] = raw - clipped;     // excess
            __syncthreads();
            for (int off = kEqBins / 2; off > 0; off >>= 1) {
                if (tid < off) sh[tid] += sh[tid + off];
                __syncthreads();
            }
            if (tid == 0) s_clip_total = sh[0];
            __syncthreads();
            const bool in_span = (tid >= lo) && (tid <= hi);
            val = in_span ? (clipped + s_clip_total / span) : 0.0f;
        }

        // inclusive prefix sum (Hillis-Steele)
        sh[tid] = val;
        __syncthreads();
        for (int off = 1; off < kEqBins; off <<= 1) {
            float t = (tid >= off) ? sh[tid - off] : 0.0f;
            __syncthreads();
            sh[tid] += t;
            __syncthreads();
        }
        const float denom = fmaxf(sh[kEqBins - 1], 1e-9f);
        float c = sh[tid] / denom;

        // temporal smoothing
        float prev = cdf[ch * kEqBins + tid];
        cdf[ch * kEqBins + tid] = reset ? c : prev + ema_alpha * (c - prev);
        __syncthreads();

        bins[ch * kEqBins + tid] = 0;    // scratch ready for next frame
    }

    if (tid == 0 && stats) {
        stats[3] = (n_pixels > 0)
                 ? (nonzero_total[0] / (float)n_pixels) : 0.0f;
        stats[4] = nonzero_total[0];
        stats[5] = nonzero_total[1];
        stats[6] = nonzero_total[2];
        stats[7] = 0.0f;
    }
}

// ---------------- tone map ----------------

__global__ void k_tonemap(
    const unsigned long long* __restrict__ hist,
    float* __restrict__ out,
    int W, int H,
    const float* __restrict__ cdf,
    const float* __restrict__ stats,
    float eq_strength, float exposure, float gamma,
    float norm_floor, float shared_max_blend
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    size_t idx = ((size_t)y * W + x) * 4;

    // Reference normalisation (approx per-channel max from the EQ stats,
    // optional shared-max hybrid, floor in unit-orbit counts).
    const float floor_eff = norm_floor * (float)kHistScale;
    float max_r = fmaxf(stats[0], floor_eff);
    float max_g = fmaxf(stats[1], floor_eff);
    float max_b = fmaxf(stats[2], floor_eff);
    float shared = fmaxf(max_r, fmaxf(max_g, max_b));
    float ref_r = max_r + (shared - max_r) * shared_max_blend;
    float ref_g = max_g + (shared - max_g) * shared_max_blend;
    float ref_b = max_b + (shared - max_b) * shared_max_blend;

    const float eq_gamma = fmaxf(gamma, 0.05f) * 0.25f;   // gamma=4 -> 1.0

    float rgb[3];
    const float refs[3] = { ref_r, ref_g, ref_b };
    #pragma unroll
    for (int ch = 0; ch < 3; ch++) {
        unsigned long long v = hist[idx + ch];
        if (v == 0) { rgb[ch] = 0.0f; continue; }

        // reference curve
        float t = fminf(fmaxf(((float)v * exposure) / refs[ch], 0.0f), 1.0f);
        float toned_ref = 1.0f - powf(1.0f - t, gamma);

        // equalised value: interpolate the smoothed CDF in log2 space
        float xbin = log2f((float)v + 1.0f) * 8.0f;
        int b = min((int)xbin, kEqBins - 1);
        float fracb = xbin - (float)b;
        float c0 = (b > 0) ? cdf[ch * kEqBins + b - 1] : 0.0f;
        float c1 = cdf[ch * kEqBins + b];
        float t_eq = c0 + (c1 - c0) * fminf(fracb, 1.0f);
        float toned_eq = powf(fminf(fmaxf(t_eq, 0.0f), 1.0f), eq_gamma);

        rgb[ch] = toned_ref + (toned_eq - toned_ref) * eq_strength;
    }

    out[idx + 0] = rgb[0];
    out[idx + 1] = rgb[1];
    out[idx + 2] = rgb[2];
    out[idx + 3] = 1.0f;
}

// Fused tonemap -> RGBA8 (Phase 6a). When the denoise path is inactive this
// saves a full-frame float4 write + read + a second launch: the histogram is
// tonemapped straight to the RGBA8 PBO buffer. Identical math to k_tonemap +
// k_float4_to_rgba8; the denoise path still uses the separate passes (it
// needs the float4 intermediate as denoiser input).
__global__ void k_tonemap_to_rgba8(
    const unsigned long long* __restrict__ hist,
    unsigned int* __restrict__ out,
    int W, int H,
    const float* __restrict__ cdf,
    const float* __restrict__ stats,
    float eq_strength, float exposure, float gamma,
    float norm_floor, float shared_max_blend
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    size_t idx = ((size_t)y * W + x) * 4;

    const float floor_eff = norm_floor * (float)kHistScale;
    float max_r = fmaxf(stats[0], floor_eff);
    float max_g = fmaxf(stats[1], floor_eff);
    float max_b = fmaxf(stats[2], floor_eff);
    float shared = fmaxf(max_r, fmaxf(max_g, max_b));
    float ref_r = max_r + (shared - max_r) * shared_max_blend;
    float ref_g = max_g + (shared - max_g) * shared_max_blend;
    float ref_b = max_b + (shared - max_b) * shared_max_blend;
    const float eq_gamma = fmaxf(gamma, 0.05f) * 0.25f;

    unsigned int ch_out[3];
    const float refs[3] = { ref_r, ref_g, ref_b };
    #pragma unroll
    for (int ch = 0; ch < 3; ch++) {
        unsigned long long v = hist[idx + ch];
        float c;
        if (v == 0) {
            c = 0.0f;
        } else {
            float t = fminf(fmaxf(((float)v * exposure) / refs[ch], 0.0f), 1.0f);
            float toned_ref = 1.0f - powf(1.0f - t, gamma);
            float xbin = log2f((float)v + 1.0f) * 8.0f;
            int b = min((int)xbin, kEqBins - 1);
            float fracb = xbin - (float)b;
            float c0 = (b > 0) ? cdf[ch * kEqBins + b - 1] : 0.0f;
            float c1 = cdf[ch * kEqBins + b];
            float t_eq = c0 + (c1 - c0) * fminf(fracb, 1.0f);
            float toned_eq = powf(fminf(fmaxf(t_eq, 0.0f), 1.0f), eq_gamma);
            c = toned_ref + (toned_eq - toned_ref) * eq_strength;
        }
        ch_out[ch] = (unsigned int)fminf(fmaxf(c * 255.0f + 0.5f, 0.0f), 255.0f);
    }
    out[(size_t)y * W + x] = ch_out[0] | (ch_out[1] << 8) | (ch_out[2] << 16) | (255u << 24);
}

__global__ void k_float4_to_rgba8(
    const float* __restrict__ in,
    unsigned int* __restrict__ out,
    int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    size_t i = (size_t)y * W + x;
    size_t fi = i * 4;
    unsigned int r = (unsigned int)fminf(fmaxf(in[fi + 0] * 255.0f + 0.5f, 0.0f), 255.0f);
    unsigned int g = (unsigned int)fminf(fmaxf(in[fi + 1] * 255.0f + 0.5f, 0.0f), 255.0f);
    unsigned int b = (unsigned int)fminf(fmaxf(in[fi + 2] * 255.0f + 0.5f, 0.0f), 255.0f);
    out[i] = r | (g << 8) | (b << 16) | (255u << 24);
}

// ---------------- bilateral fallback denoise ----------------
//
// Edge-aware separable smoothing used when the OptiX denoiser is unavailable
// (no OptiX, old driver, or >=8K before the tiling fix). Operates on the
// tonemapped float4 in-place-ish (input -> output), edge-stopping on
// luminance so it smooths noise in flat regions without blurring filaments.
// Radius 2 (5-tap), two passes (H then V). Cheap: ~10 reads/pixel/pass.

// One separable pass. dir = (dx, dy). Reads `in`, writes `out`.
__global__ void k_bilateral_pass(
    const float* __restrict__ in, float* __restrict__ out,
    int W, int H, int dx, int dy, float range_sigma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    const float inv_2s2 = 1.0f / (2.0f * range_sigma * range_sigma);
    size_t i = ((size_t)y * W + x) * 4;
    float cr = in[i], cg = in[i + 1], cb = in[i + 2];
    float cl = 0.2126f * cr + 0.7152f * cg + 0.0722f * cb;

    float wr = cr, wg = cg, wb = cb, wsum = 1.0f;   // center tap weight 1
    #pragma unroll
    for (int t = -2; t <= 2; t++) {
        if (t == 0) continue;
        int xx = x + dx * t;
        int yy = y + dy * t;
        if (xx < 0 || xx >= W || yy < 0 || yy >= H) continue;
        size_t j = ((size_t)yy * W + xx) * 4;
        float nr = in[j], ng = in[j + 1], nb = in[j + 2];
        float nl = 0.2126f * nr + 0.7152f * ng + 0.0722f * nb;
        float dl = nl - cl;
        float w = __expf(-(dl * dl) * inv_2s2);
        wr += nr * w; wg += ng * w; wb += nb * w; wsum += w;
    }
    float inv = 1.0f / wsum;
    out[i]     = wr * inv;
    out[i + 1] = wg * inv;
    out[i + 2] = wb * inv;
    out[i + 3] = 1.0f;
}

__global__ void k_halve_u32(unsigned int* p, long long n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] >>= 1;
}

__global__ void k_halve_u64(unsigned long long* p, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < n; i += (long long)gridDim.x * blockDim.x) p[i] >>= 1;
}

}  // namespace

namespace buddhabrot {

unsigned long long* alloc_hist(int width, int height) {
    size_t count = (size_t)width * height * 4;
    unsigned long long* p = nullptr;
    CK(cudaMalloc(&p, sizeof(unsigned long long) * count));
    CK(cudaMemset(p, 0, sizeof(unsigned long long) * count));
    return p;
}

void free_hist(unsigned long long* d_hist) {
    if (d_hist) cudaFree(d_hist);
}

void zero_hist(unsigned long long* d_hist, int width, int height, cudaStream_t stream) {
    if (!d_hist) return;
    cudaMemsetAsync(d_hist, 0, sizeof(unsigned long long) * (size_t)width * height * 4, stream);
}

void halve_hist(unsigned long long* d_hist, int width, int height, cudaStream_t stream) {
    if (!d_hist) return;
    const long long n = (long long)width * height * 4;
    k_halve_u64<<<1024, 256, 0, stream>>>(d_hist, n);
}

unsigned int* alloc_imap() {
    unsigned int* p = nullptr;
    CK(cudaMalloc(&p, sizeof(unsigned int) * kImapCells));
    CK(cudaMemset(p, 0, sizeof(unsigned int) * kImapCells));
    return p;
}

void free_imap(unsigned int* d_map) { if (d_map) cudaFree(d_map); }

void zero_imap(unsigned int* d_map, cudaStream_t stream) {
    if (!d_map) return;
    cudaMemsetAsync(d_map, 0, sizeof(unsigned int) * kImapCells, stream);
}

void halve_imap(unsigned int* d_map, int n, cudaStream_t stream) {
    if (!d_map || n <= 0) return;
    const int tpb = 256;
    const int blocks = (n + tpb - 1) / tpb;
    k_halve_u32<<<blocks, tpb, 0, stream>>>(d_map, n);
}

namespace {
SampleDev make_sample_dev(const buddhabrot::SampleParams& p);
}

void launch_sample(const SampleParams& p) {
    SampleDev d = make_sample_dev(p);
    const int tpb = 256;
    const int blocks = 1024;
    long long total = p.total_samples > 0 ? p.total_samples : 1;
    int spt = (int)((total + (long long)tpb * blocks - 1) / ((long long)tpb * blocks));
    if (spt < 1) spt = 1;
    d.samples_per_thread = spt;

    if (p.use_ds) k_sample<true ><<<blocks, tpb, 0, p.stream>>>(d);
    else          k_sample<false><<<blocks, tpb, 0, p.stream>>>(d);
}

namespace {
SampleDev make_sample_dev(const buddhabrot::SampleParams& p) {
    SampleDev d{};
    d.hist = p.d_hist;
    d.view.cx = p.center_re;
    d.view.cy = p.center_im;
    d.view.half_h = p.scale;
    d.view.half_w = p.scale * ((double)p.width / (double)p.height);
    d.view.sx = (double)p.width  / (2.0 * d.view.half_w);
    d.view.sy = (double)p.height / (2.0 * d.view.half_h);
    d.view.W = p.width;
    d.view.H = p.height;
    d.budget_r = p.budget_r;
    d.budget_g = p.budget_g;
    d.budget_b = p.budget_b;
    d.max_iter = std::max(p.budget_r, std::max(p.budget_g, p.budget_b));
    d.seed = p.rng_seed;

    // Normalise alphas defensively; a component without tables is folded into
    // uniform so the kernel's draw and density always agree.
    float au = p.alpha_uniform, ag = p.alpha_global, av = p.alpha_view;
    if (!p.d_prob_global || !p.d_alias_global || !p.d_thresh_global) { au += ag; ag = 0; }
    if (!p.d_prob_view   || !p.d_alias_view   || !p.d_thresh_view)   { au += av; av = 0; }
    float asum = au + ag + av;
    if (asum <= 0.0f) { au = 1.0f; ag = av = 0.0f; asum = 1.0f; }
    d.alpha_uniform = au / asum;
    d.alpha_global  = ag / asum;
    d.alpha_view    = av / asum;
    d.prob_global   = p.d_prob_global;
    d.alias_global  = p.d_alias_global;
    d.thresh_global = p.d_thresh_global;
    d.prob_view     = p.d_prob_view;
    d.alias_view    = p.d_alias_view;
    d.thresh_view   = p.d_thresh_view;
    d.cell_slot     = p.d_cell_slot;
    d.prob_sub      = p.d_prob_sub;
    d.alias_sub     = p.d_alias_sub;
    d.thresh_sub    = p.d_thresh_sub;
    d.sub_counts    = p.d_sub_counts;
    d.imap_global   = p.d_imap_global;
    d.imap_view     = p.d_imap_view;
    d.ring          = p.d_ring;
    d.ring_meta     = p.d_ring_meta;
    d.mh_stats      = p.d_mh_stats;
    d.mis_share     = p.mis_share;
    d.inv_b         = p.inv_b;
    d.track_w2      = p.track_w2;
    return d;
}
}  // namespace

MhChain* alloc_mh_chains() {
    MhChain* p = nullptr;
    CK(cudaMalloc(&p, sizeof(MhChain) * (size_t)kMhChains));
    CK(cudaMemset(p, 0, sizeof(MhChain) * (size_t)kMhChains));
    return p;
}
void free_mh_chains(MhChain* p) { if (p) cudaFree(p); }

double2* alloc_ring() {
    double2* p = nullptr;
    CK(cudaMalloc(&p, sizeof(double2) * (size_t)kRingSize));
    CK(cudaMemset(p, 0, sizeof(double2) * (size_t)kRingSize));
    return p;
}
void free_ring(double2* p) { if (p) cudaFree(p); }

unsigned int* alloc_ring_meta() {
    // [0]            = global monotone count of crossings ever pushed (for the
    //                   "is the ring empty" check; not a write cursor).
    // [1..kRingStrata] = per-stratum write cursor (mod kRingPerStratum).
    unsigned int* p = nullptr;
    CK(cudaMalloc(&p, sizeof(unsigned int) * (kRingStrata + 1)));
    CK(cudaMemset(p, 0, sizeof(unsigned int) * (kRingStrata + 1)));
    return p;
}
void free_ring_meta(unsigned int* p) { if (p) cudaFree(p); }

unsigned long long* alloc_mh_stats() {
    unsigned long long* p = nullptr;
    CK(cudaMalloc(&p, sizeof(unsigned long long) * 2));
    CK(cudaMemset(p, 0, sizeof(unsigned long long) * 2));
    return p;
}
void free_mh_stats(unsigned long long* p) { if (p) cudaFree(p); }

void launch_mh(const MhParams& p) {
    MhDev d{};
    d.base = make_sample_dev(p.sampler);
    d.base.seed = p.sampler.rng_seed ^ 0x9E3779B9u;   // decorrelate from sampler
    // The miner never pushes the ring or the b stats (it would feed back its
    // own equilibrium); it reads the ring through its own pointers.
    d.base.ring = nullptr;
    d.base.ring_meta = nullptr;
    d.base.mh_stats = nullptr;
    d.epoch = p.epoch;
    d.chains = p.d_chains;
    d.ring = p.d_ring;
    d.ring_meta = p.d_ring_meta;
    int spc = (int)(p.total_steps / kMhChains);
    d.steps_per_chain = spc < 1 ? 1 : spc;

    const int tpb = 256;
    const int blocks = (kMhChains + tpb - 1) / tpb;
    if (p.sampler.use_ds) k_mh<true ><<<blocks, tpb, 0, p.sampler.stream>>>(d);
    else                  k_mh<false><<<blocks, tpb, 0, p.sampler.stream>>>(d);
}

void launch_eq_build(const EqParams& p) {
    const long long n_pixels = (long long)p.width * p.height;
    const int tpb = 256;
    int blocks = (int)std::min<long long>((n_pixels + tpb - 1) / tpb, 1024);
    k_eq_accum<<<blocks, tpb, 0, p.stream>>>(p.d_hist, n_pixels, p.d_bins);
    k_eq_finalize<<<1, kEqBins, 0, p.stream>>>(
        p.d_bins, p.d_cdf, p.d_stats, n_pixels,
        p.clip_limit, p.ema_alpha, p.reset ? 1 : 0);
}

void launch_tonemap_to_float4(const TonemapParams& p) {
    dim3 block(16, 16);
    dim3 grid((p.width + block.x - 1) / block.x, (p.height + block.y - 1) / block.y);
    k_tonemap<<<grid, block, 0, p.stream>>>(
        p.d_hist, p.d_out, p.width, p.height,
        p.d_cdf, p.d_stats,
        p.eq_strength, p.exposure, p.gamma, p.norm_floor, p.shared_max_blend);
}

// Fused tonemap -> RGBA8 (Phase 6a): used when the denoise path is inactive.
// Saves a full-frame float4 write+read and a second kernel launch.
void launch_tonemap_to_rgba8(const TonemapParams& p, unsigned int* d_out_rgba8) {
    dim3 block(16, 16);
    dim3 grid((p.width + block.x - 1) / block.x, (p.height + block.y - 1) / block.y);
    k_tonemap_to_rgba8<<<grid, block, 0, p.stream>>>(
        p.d_hist, d_out_rgba8, p.width, p.height,
        p.d_cdf, p.d_stats,
        p.eq_strength, p.exposure, p.gamma, p.norm_floor, p.shared_max_blend);
}

void launch_float4_to_rgba8(const float* d_in, unsigned int* d_out_rgba8,
                            int width, int height, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    k_float4_to_rgba8<<<grid, block, 0, stream>>>(d_in, d_out_rgba8, width, height);
}

// Bilateral fallback denoise: H then V pass over the tonemapped float4.
// d_in and d_out may alias d_denoised_ <-> d_tonemap_; the two-pass ping-pong
// uses `tmp` as the intermediate. range_sigma is in tonemapped [0,1] units.
void launch_bilateral_denoise(const float* d_in, float* d_out, float* tmp,
                              int width, int height, float range_sigma,
                              cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    k_bilateral_pass<<<grid, block, 0, stream>>>(d_in, tmp, width, height, 1, 0, range_sigma);
    k_bilateral_pass<<<grid, block, 0, stream>>>(tmp, d_out, width, height, 0, 1, range_sigma);
}

}  // namespace buddhabrot
