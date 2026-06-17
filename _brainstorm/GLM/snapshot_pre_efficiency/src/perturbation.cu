// Perturbation-theoretic deep-zoom Buddhabrot — CUDA implementation.
//
// See perturbation.cuh for the math + design rationale.
//
// Phase-1+2 deliverable:
//   * CPU reference orbit in double precision (MPFR upgrade is a Phase-3
//     swap — drop in for c0_re/c0_im/z0 evolution; everything downstream
//     is float32 already).
//   * float32 Delta iteration on GPU.
//   * Pre-centered Gamma_n projection (no catastrophic V_c subtraction).
//   * Glitch-discard policy (no GPU rebase).
//   * MH chains in delta-space with Gaussian mutation + viewport-hit MH.
//   * Continuous seed tracking via persistent chain state across frames.
//
// Phase-3+ deferrals (called out where they slot in):
//   * Double-Single (float2-emulated double) Delta iteration for zoom > 1e7.
//   * Bilinear-Approximation off-screen culling for n_iter > 10K.
//   * Anscombe + spatial denoise visual pipeline.
//   * MPFR reference orbit for zoom > 1e15.

#include "perturbation.cuh"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>

namespace {

cudaEvent_t g_pt_t0 = nullptr;
cudaEvent_t g_pt_t1 = nullptr;
double      g_pt_last_ms = 0.0;

inline void ensure_events() {
    if (!g_pt_t0) cudaEventCreate(&g_pt_t0);
    if (!g_pt_t1) cudaEventCreate(&g_pt_t1);
}

#define CK(call) do {                                                    \
    cudaError_t e = (call);                                              \
    if (e != cudaSuccess) {                                              \
        std::fprintf(stderr, "[pt] CUDA error %s at %s:%d: %s\n",        \
                     #call, __FILE__, __LINE__, cudaGetErrorString(e));  \
    }                                                                    \
} while (0)

__device__ __forceinline__ uint32_t pt_pcg_hash(uint32_t input) {
    uint32_t state = input * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

__device__ __forceinline__ uint32_t pt_xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

__device__ __forceinline__ float pt_u01(uint32_t& s) {
    return (float)pt_xorshift32(s) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ void pt_gauss2(uint32_t& s, float& g0, float& g1) {
    float u1 = fmaxf(pt_u01(s), 1e-7f);
    float u2 = pt_u01(s);
    float r = sqrtf(-2.0f * logf(u1));
    float a = 6.2831853f * u2;
    g0 = r * cosf(a);
    g1 = r * sinf(a);
}

// Project (Gamma + Delta) world offset to integer pixel coordinate.
// View center is implicit (baked into Gamma). Rotation handled by passing
// cos(-rot), sin(-rot). Returns out-of-bounds (-1, -1) if outside viewport.
__device__ __forceinline__ int2 pt_project(
    float gx, float gy, float dx_, float dy_,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect,
    int W, int H
) {
    // Combined offset (already centered around V_c).
    float ox = gx + dx_;
    float oy = gy + dy_;
    // Rotate by -rotation.
    float rx = cos_neg_rot * ox - sin_neg_rot * oy;
    float ry = sin_neg_rot * ox + cos_neg_rot * oy;
    float half_w = view_y_span * 0.5f * view_aspect;
    float half_h = view_y_span * 0.5f;
    float nx = (rx + half_w) / (2.0f * half_w);
    float ny = (ry + half_h) / (2.0f * half_h);
    if (nx < 0.0f || nx >= 1.0f || ny < 0.0f || ny >= 1.0f) {
        return make_int2(-1, -1);
    }
    int px = (int)floorf(nx * (float)W);
    int py = (int)floorf(ny * (float)H);
    return make_int2(px, py);
}

// Atomic histogram increment with 4-stride RGBA32UI layout.
// Mirrors increment_pixel_channel in buddhabrot.cu so the histograms are
// interchangeable (perturbation and uniform paths can both write into the
// same buffer).
__device__ __forceinline__ void pt_increment(
    unsigned int* hist, int W, int H, int px, int py, int channel
) {
    if (px < 0 || py < 0 || px >= W || py >= H) return;
    int pixels = W * H;
    int index = (py * W + px) * 4 + channel;
    unsigned int new_value = atomicAdd(&hist[index], 1u) + 1u;
    int max_index = pixels * 4 + channel;
    atomicMax(&hist[max_index], new_value);
}

// Run a Delta orbit at offset (dx, dy) from the reference c. Iterates up to
// n_iter steps using the precomputed reference. Atomically writes histogram
// hits at every iteration step that lands in the viewport, capped per channel.
//
// Returns the number of viewport hits, or -1 if the orbit glitched before
// completing (caller can use this for MH rejection if desired — though
// glitched orbits still produced valid hits up to the discard point, so
// they should still inform the chain).
__device__ __forceinline__ int pt_run_delta_orbit(
    float dx0, float dy0,
    const float2* __restrict__ d_z0,
    const float2* __restrict__ d_gamma,
    int n_iter,
    unsigned int* hist, int W, int H,
    int budget_r, int budget_g, int budget_b,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect,
    float glitch_threshold_sq,
    bool record_hits
) {
    // Initial Delta = delta (since z(0) = 0, so z = z0 + Delta = c = c0 + delta
    // and Delta(0) = delta).
    float Dx = dx0;
    float Dy = dy0;
    int hits = 0;

    for (int n = 0; n < n_iter; n++) {
        // Glitch check on Delta magnitude. If we glitch, no more histogram
        // writes — the linearisation past this point is mathematical garbage.
        float D2 = Dx * Dx + Dy * Dy;
        if (D2 > glitch_threshold_sq) {
            return -1 - hits;  // sentinel: "glitched after `hits` valid hits"
        }

        // Project to pixel and accumulate (per-step Nebulabrot: write to
        // each channel that this step is within budget for).
        if (record_hits) {
            float2 g = d_gamma[n];
            int2 p = pt_project(g.x, g.y, Dx, Dy,
                                cos_neg_rot, sin_neg_rot,
                                view_y_span, view_aspect, W, H);
            if (p.x >= 0) {
                hits++;
                if (n <= budget_r) pt_increment(hist, W, H, p.x, p.y, 0);
                if (n <= budget_g) pt_increment(hist, W, H, p.x, p.y, 1);
                if (n <= budget_b) pt_increment(hist, W, H, p.x, p.y, 2);
            }
        } else {
            // Hit-counting only (no histogram write) — used by chain init.
            float2 g = d_gamma[n];
            int2 p = pt_project(g.x, g.y, Dx, Dy,
                                cos_neg_rot, sin_neg_rot,
                                view_y_span, view_aspect, W, H);
            if (p.x >= 0) hits++;
        }

        // Iterate Delta.  Delta_{n+1} = 2 * z0(n) * Delta + Delta^2 + delta.
        // All in float32.  z0(n) is broadcast-loaded from L1 (all warp threads
        // share the same n at this iteration, so it's a single coalesced
        // 8-byte load per warp).
        float2 z0n = d_z0[n];
        float two_z0_dx = 2.0f * (z0n.x * Dx - z0n.y * Dy);
        float two_z0_dy = 2.0f * (z0n.x * Dy + z0n.y * Dx);
        float D2x = Dx * Dx - Dy * Dy;
        float D2y = 2.0f * Dx * Dy;
        Dx = two_z0_dx + D2x + dx0;
        Dy = two_z0_dy + D2y + dy0;
    }
    return hits;
}

// ---------- Init kernel ---------------------------------------------------
//
// Each thread searches up to 256 random delta values within delta_radius,
// counting viewport hits (no histogram writes — too noisy on first frame).
// Keeps the best delta found. After init, init_pt_chains() copies the
// per-thread chains back. On subsequent frames, the persistent chain state
// continues from this seed — that's the "continuous seed tracking" loop.

__global__ void k_pt_init_chains(
    buddhabrot::PtChainState* chains, int n_chains,
    const float* d_z0,
    const float* d_gamma,
    int n_iter,
    int W, int H,
    float view_y_span, float view_aspect,
    float cos_neg_rot, float sin_neg_rot,
    float delta_radius,
    float glitch_threshold_sq,
    uint32_t seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_chains) return;
    uint32_t state = seed + tid * 747796405u + 1u;
    state = pt_pcg_hash(state);
    if (state == 0u) state = 1u;

    const float2* z0_arr    = reinterpret_cast<const float2*>(d_z0);
    const float2* gamma_arr = reinterpret_cast<const float2*>(d_gamma);

    float best_dx = 0.0f, best_dy = 0.0f;
    int   best_hits = 0;
    for (int t = 0; t < 256; t++) {
        float u1 = pt_u01(state);
        float u2 = pt_u01(state);
        // Square-root radial distribution for area-uniform.
        float r = delta_radius * sqrtf(u2);
        float theta = 6.28318530718f * u1;
        float dx = r * cosf(theta);
        float dy = r * sinf(theta);
        int hits = pt_run_delta_orbit(
            dx, dy, z0_arr, gamma_arr, n_iter,
            /*hist*/ nullptr, W, H,
            0, 0, 0,                              // no histogram writes
            cos_neg_rot, sin_neg_rot,
            view_y_span, view_aspect,
            glitch_threshold_sq,
            /*record_hits*/ false
        );
        if (hits < 0) hits = -1 - hits;           // recover from glitch sentinel
        if (hits > best_hits) {
            best_hits = hits;
            best_dx = dx;
            best_dy = dy;
            if (best_hits >= 4) break;            // good seed, stop hunting
        }
    }

    chains[tid].dx     = best_dx;
    chains[tid].dy     = best_dy;
    chains[tid].energy = (float)max(best_hits, 1);
    chains[tid].rng    = state;
}

// ---------- Step kernel (the main per-frame inner loop) -------------------

__global__ void k_pt_step(
    buddhabrot::PtChainState* chains, int n_chains,
    const float* d_z0,
    const float* d_gamma,
    int n_iter,
    unsigned int* hist, int W, int H,
    int orbits_per_thread,
    int budget_r, int budget_g, int budget_b,
    float view_y_span, float view_aspect,
    float cos_neg_rot, float sin_neg_rot,
    float sigma_small, float sigma_large,
    float delta_radius,
    float glitch_threshold_sq
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_chains) return;
    buddhabrot::PtChainState st = chains[tid];
    uint32_t state = st.rng;

    const float2* z0_arr    = reinterpret_cast<const float2*>(d_z0);
    const float2* gamma_arr = reinterpret_cast<const float2*>(d_gamma);

    for (int s = 0; s < orbits_per_thread; s++) {
        // Mutation: 60% small Gaussian, 30% large Gaussian, 10% uniform redraw.
        float u = pt_u01(state);
        float prop_dx, prop_dy;
        if (u < 0.10f) {
            // Uniform redraw within delta_radius (rescues stuck chains).
            float u1 = pt_u01(state);
            float u2 = pt_u01(state);
            float r = delta_radius * sqrtf(u2);
            float theta = 6.28318530718f * u1;
            prop_dx = r * cosf(theta);
            prop_dy = r * sinf(theta);
        } else if (u < 0.40f) {
            float g0, g1; pt_gauss2(state, g0, g1);
            prop_dx = st.dx + g0 * sigma_large;
            prop_dy = st.dy + g1 * sigma_large;
        } else {
            float g0, g1; pt_gauss2(state, g0, g1);
            prop_dx = st.dx + g0 * sigma_small;
            prop_dy = st.dy + g1 * sigma_small;
        }
        // Reject delta values outside the chain bound.
        if (prop_dx * prop_dx + prop_dy * prop_dy > delta_radius * delta_radius) continue;

        // Run the perturbation orbit and accumulate hits in the histogram.
        int hits = pt_run_delta_orbit(
            prop_dx, prop_dy, z0_arr, gamma_arr, n_iter,
            hist, W, H,
            budget_r, budget_g, budget_b,
            cos_neg_rot, sin_neg_rot,
            view_y_span, view_aspect,
            glitch_threshold_sq,
            /*record_hits*/ true
        );
        // Glitched orbits return -1 - valid_hits. Recover the count for MH.
        bool glitched = (hits < 0);
        if (glitched) hits = -1 - hits;
        if (hits == 0) continue;             // miss — chain unchanged

        float E_prop = (float)hits;
        // Penalise glitched orbits in MH (they're locally valid up to the
        // glitch but their downstream contribution is unreliable; halving
        // the energy biases the chain back toward viable regions).
        if (glitched) E_prop *= 0.5f;
        float alpha = E_prop / fmaxf(st.energy, 1e-6f);
        bool accept = (alpha >= 1.0f) || (pt_u01(state) < alpha);
        if (accept) {
            st.dx     = prop_dx;
            st.dy     = prop_dy;
            st.energy = E_prop;
        }
    }
    st.rng = state;
    chains[tid] = st;
}

}  // anonymous namespace

namespace buddhabrot {

// ---------- Reference-orbit allocation + build ---------------------------

RefOrbit* alloc_ref_orbit(int capacity) {
    if (capacity <= 0) capacity = 1024;
    RefOrbit* r = new RefOrbit{};
    r->capacity = capacity;
    r->n_iter   = 0;
    r->c0_re    = 0.0;
    r->c0_im    = 0.0;
    r->last_view_cx    = 0.0;
    r->last_view_cy    = 0.0;
    r->last_view_scale = 0.0;
    CK(cudaMalloc(reinterpret_cast<void**>(&r->d_z0),    sizeof(float) * 2 * (size_t)capacity));
    CK(cudaMalloc(reinterpret_cast<void**>(&r->d_gamma), sizeof(float) * 2 * (size_t)capacity));
    CK(cudaMemset(r->d_z0,    0, sizeof(float) * 2 * (size_t)capacity));
    CK(cudaMemset(r->d_gamma, 0, sizeof(float) * 2 * (size_t)capacity));
    return r;
}

void free_ref_orbit(RefOrbit* r) {
    if (!r) return;
    if (r->d_z0)    cudaFree(r->d_z0);
    if (r->d_gamma) cudaFree(r->d_gamma);
    delete r;
}

int build_ref_orbit(RefOrbit* r,
                    double c0_re, double c0_im,
                    double view_cx, double view_cy,
                    double view_scale,
                    int max_iter,
                    float bailout_radius_sq) {
    if (!r) return 0;
    int cap = (max_iter > r->capacity) ? r->capacity : max_iter;
    if (cap <= 0) cap = r->capacity;
    if (cap > r->capacity) cap = r->capacity;

    // Host-side staging buffers (double precision iteration; cast to float32
    // for upload). MPFR upgrade: replace doubles below with mpfr_t and call
    // mpfr_set_d / mpfr_mul / etc. The downcast at the end is identical.
    std::vector<float> h_z0(2 * (size_t)cap, 0.0f);
    std::vector<float> h_gamma(2 * (size_t)cap, 0.0f);

    double zx = 0.0, zy = 0.0;                  // z(0) = 0
    int n = 0;
    for (; n < cap; n++) {
        // Gamma_n = z0(n) - V_c. Computed in double, downcast to float32.
        // At deep zoom |Gamma_n| ~ 1/Z which fits float32 cleanly.
        h_gamma[2*n + 0] = (float)(zx - view_cx);
        h_gamma[2*n + 1] = (float)(zy - view_cy);
        // z0(n) stored as float32. At extreme zoom this is the limiting
        // precision (Phase 3 swaps to DS for zoom > 1e7).
        h_z0[2*n + 0] = (float)zx;
        h_z0[2*n + 1] = (float)zy;
        // Iterate reference orbit in double.
        double zx2 = zx * zx;
        double zy2 = zy * zy;
        double new_zx = zx2 - zy2 + c0_re;
        zy = 2.0 * zx * zy + c0_im;
        zx = new_zx;
        // Reference orbit escape: past escape, the math z = z^2 + c diverges
        // exponentially and the orbit doesn't trace any meaningful filament.
        // No point iterating further.
        if ((float)(zx * zx + zy * zy) > bailout_radius_sq) {
            n++;
            break;
        }
    }
    r->n_iter           = n;
    r->c0_re            = c0_re;
    r->c0_im            = c0_im;
    r->last_view_cx     = view_cx;
    r->last_view_cy     = view_cy;
    r->last_view_scale  = view_scale;

    // Upload only what we filled (saves time on early-escape orbits).
    CK(cudaMemcpy(r->d_z0,    h_z0.data(),    sizeof(float) * 2 * (size_t)n, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(r->d_gamma, h_gamma.data(), sizeof(float) * 2 * (size_t)n, cudaMemcpyHostToDevice));
    return n;
}

// ---------- Chain alloc / init -------------------------------------------

PtChainState* alloc_pt_chains(int n) {
    PtChainState* p = nullptr;
    CK(cudaMalloc(&p, sizeof(PtChainState) * (size_t)n));
    return p;
}

void free_pt_chains(PtChainState* d_chains) {
    if (d_chains) cudaFree(d_chains);
}

void init_pt_chains(PtChainState* d_chains, int n_chains,
                    const RefOrbit* r,
                    int W, int H,
                    double view_scale,
                    float delta_radius,
                    uint32_t seed,
                    int max_iter_unused) {
    (void)max_iter_unused;
    if (!r || r->n_iter == 0) {
        std::fprintf(stderr, "[pt] init_pt_chains: empty reference orbit\n");
        return;
    }
    const float view_y_span  = (float)(2.0 * view_scale);
    const float view_aspect  = (float)W / (float)H;
    const float rot          = 1.5707963267948966f;
    const float cos_nr       = cosf(-rot), sin_nr = sinf(-rot);
    const float glitch_sq    = 1e-6f;     // |Delta| > 1e-3 → glitch

    const int tpb = 256;
    const int blocks = (n_chains + tpb - 1) / tpb;
    k_pt_init_chains<<<blocks, tpb>>>(
        d_chains, n_chains,
        r->d_z0, r->d_gamma, r->n_iter,
        W, H,
        view_y_span, view_aspect,
        cos_nr, sin_nr,
        delta_radius,
        glitch_sq,
        seed);
    CK(cudaDeviceSynchronize());
}

// ---------- Main step launch ---------------------------------------------

void launch_pt_step(const PtLaunchParams& p) {
    if (!p.ref || p.ref->n_iter == 0 || p.n_chains <= 0) return;
    ensure_events();
    cudaEventRecord(g_pt_t0);
    const int tpb = 256;
    const int blocks = (p.n_chains + tpb - 1) / tpb;
    k_pt_step<<<blocks, tpb>>>(
        p.d_chains, p.n_chains,
        p.ref->d_z0, p.ref->d_gamma, p.ref->n_iter,
        p.d_hist, p.W, p.H,
        p.orbits_per_thread,
        p.budget_r, p.budget_g, p.budget_b,
        p.view_y_span, p.view_aspect,
        p.cos_neg_rot, p.sin_neg_rot,
        p.sigma_small, p.sigma_large,
        p.delta_radius,
        p.glitch_threshold_sq);
    cudaEventRecord(g_pt_t1);
    cudaEventSynchronize(g_pt_t1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, g_pt_t0, g_pt_t1);
    g_pt_last_ms = ms;
}

double last_pt_kernel_ms() { return g_pt_last_ms; }

}  // namespace buddhabrot
