#pragma once
// Host-callable wrapper API for the Buddhabrot CUDA kernels (v4).
//
// v4 architecture (see BUILD_LOG.md 2026-06-10 design entry):
//   - Histogram is uint64 per channel. Deposits are importance-sampling
//     weights (HIST_SCALE / p_mix), stochastically rounded, so the image is an
//     unbiased estimate of the uniform-disk reference measure no matter how
//     aggressively sampling is guided. Pure-uniform deposits are exactly
//     HIST_SCALE.
//   - Sampling is a defensive mixture of three components:
//       uniform disk (always on; guarantees ergodicity)
//       global boundary map (escape-time-weighted c-density; view-independent)
//       view map (viewport-hit-weighted c-density; rebuilt as the view moves)
//     Cell draws use Vose alias tables built on a CPU worker thread.
//   - Display normalisation is per-channel histogram equalisation over the
//     log2 domain (512 fixed bins), CLAHE-style clip, temporally smoothed CDF.
//     Blended with the legacy reference curve by eq_strength so the canonical
//     zoom=1 look survives bit-for-bit at eq_strength=0.
//   - All launches are async on a caller-provided stream. No syncs in here.
//   - Orbit iteration is float32 by default; double-single (df64) above
//     ~2e3x zoom. Pixel projection is always double, rotation is the exact
//     90-degree axis swap (no trig).

#include <cstdint>
#include <cuda_runtime.h>

namespace buddhabrot {

// ---- compile-time constants shared with the host ----
constexpr int      kImapGrid   = 1024;                   // c-space map is kImapGrid^2
constexpr int      kImapCells  = kImapGrid * kImapGrid;
constexpr double   kDomainHalf = 2.5;                    // c-space square [-2.5, 2.5]^2
constexpr double   kSampleRadius = 2.5;                  // uniform component: disk radius
// Fixed-point scale: one uniform-proposal pixel-hit deposits kHistScale.
// Deliberately large so the Metropolis miner's b/E weights (b ~ 1e-7..1e-9
// at deep zoom) stay above the stochastic-rounding quantum. uint64 pixels
// give ~2^33 proposal-hits of headroom; the renderer halves the histogram
// globally if the max ever nears 2^62 (rank-based EQ display is invariant
// under global halving, so this is visually a no-op).
constexpr uint64_t kHistScale  = 1ull << 30;

// Slot 3 of each pixel optionally accumulates sum(w^2) in DESCALED^2 units at
// this fixed-point scale (GIGARENDER_PROPOSAL §7.1 / review R5): exact per-
// pixel effective sample size N_eff = (sum w)^2 / sum w^2 for the audit, and
// a measured sigma for grading floors. Single deposit max ~ (1/lambda)^2 *
// kW2Scale ~ 2^23.5 at lambda=0.3 — ample u64 headroom.
constexpr uint64_t kW2Scale    = 1ull << 20;
constexpr int      kEqBins     = 512;                    // log2-domain EQ bins (8 per octave)

// Refinement layer: the hottest view-map cells each get a kSubGrid^2 sub-map,
// giving the guided sampler kSubGrid-times finer aim where the heat is. This
// is what carries deep zoom past the L0 cell-resolution wall (~2e3x).
constexpr int      kRefineSlots = 128;
constexpr int      kSubGrid     = 32;
constexpr int      kSubCells    = kSubGrid * kSubGrid;

// Histogram: row-major, 4 x u64 per pixel (R, G, B, unused). No max tail —
// normalisation statistics come from the EQ pass.
unsigned long long* alloc_hist(int width, int height);
void                free_hist(unsigned long long* d_hist);
void                zero_hist(unsigned long long* d_hist, int width, int height,
                              cudaStream_t stream);
void                halve_hist(unsigned long long* d_hist, int width, int height,
                               cudaStream_t stream);

// ---- guided sampling ----

struct SampleParams {
    unsigned long long* d_hist = nullptr;
    int    width  = 0;
    int    height = 0;
    double center_re = 0.0;
    double center_im = 0.0;
    double scale     = 2.0;        // vertical half-extent (real-axis units)
    int    budget_r  = 1000;       // per-channel orbit-step caps (reference values)
    int    budget_g  = 100;
    int    budget_b  = 10;
    long long total_samples = 1 << 20;   // c-proposals this launch
    uint32_t  rng_seed = 0;
    bool   use_ds = false;         // double-single orbit iteration (deep zoom)

    // Mixture weights; must sum to 1. A component with weight 0 may pass null
    // pointers. THE SAME alphas/tables used to draw must be used for density —
    // they are, because the kernel evaluates p_mix from exactly these params.
    float  alpha_uniform = 1.0f;
    float  alpha_global  = 0.0f;
    float  alpha_view    = 0.0f;
    const float*    d_prob_global   = nullptr;  // kImapCells, sums to 1
    const uint32_t* d_alias_global  = nullptr;
    const float*    d_thresh_global = nullptr;
    const float*    d_prob_view     = nullptr;
    const uint32_t* d_alias_view    = nullptr;
    const float*    d_thresh_view   = nullptr;

    // Refinement layer (all-or-nothing; may be null).
    const int*      d_cell_slot   = nullptr;    // kImapCells, slot index or -1
    const float*    d_prob_sub    = nullptr;    // kRefineSlots * kSubCells, per-slot normalised
    const uint32_t* d_alias_sub   = nullptr;
    const float*    d_thresh_sub  = nullptr;
    unsigned int*   d_sub_counts  = nullptr;    // kRefineSlots * kSubCells accumulation

    // Online map accumulation (may be null to skip).
    unsigned int* d_imap_global = nullptr;      // += escape iterations
    unsigned int* d_imap_view   = nullptr;      // += near-viewport hits

    // Crossing support for the MH miner (may be null): orbits with strict
    // viewport hits push their c into the ring; per-block-aggregated stats
    // accumulate sum(hits*w) and sum(w) for the b estimate.
    double2*            d_ring      = nullptr;  // kRingSize entries
    unsigned int*       d_ring_meta = nullptr;  // [0] = monotone write index
    unsigned long long* d_mh_stats  = nullptr;  // [0] sum hits*w, [1] sum w

    // MIS across the two estimators (balance heuristic): share f of proposals
    // going to the miner, and 1/b for its equilibrium density. Must match the
    // actual launch split — the renderer owns both and passes the same values
    // to launch_sample and launch_mh.
    float mis_share = 0.0f;
    float inv_b     = 0.0f;

    // Accumulate sum(w^2) into pixel slot 3 (kW2Scale units). Off by default;
    // raw-tile mode turns it on for exact N_eff audits.
    bool track_w2 = false;

    cudaStream_t stream = nullptr;
};

void launch_sample(const SampleParams& p);

// ---- Metropolis miner (deep zoom) ----
//
// Chains random-walk in c-space around crossings found by the unbiased
// mixture stream, depositing each proposal's orbit with weight b / E(c')
// (Veach/MLT normalisation; b = mean strict-hit count per uniform-disk
// proposal, estimated live from the mixture stream). This multiplies the
// deposit rate per discovered crossing by orders of magnitude at deep zoom,
// where each discovery costs thousands of iterations. Asymptotically
// unbiased (exactly so as sigma -> 0); the mixture stream remains the exact
// backbone.
constexpr int kRingSize   = 4096;
constexpr int kRingStrata = 64;                              // c-space stratification
constexpr int kRingPerStratum = kRingSize / kRingStrata;     // 64 crossings per stratum
constexpr int kMhChains  = 1 << 17;

struct MhChain {
    double cx, cy;
    float  energy;       // strict viewport hits of current state
    uint32_t rng;
    uint32_t epoch;      // mismatched epoch => respawn from ring
};

MhChain*            alloc_mh_chains();
void                free_mh_chains(MhChain* p);
double2*            alloc_ring();
void                free_ring(double2* p);
unsigned int*       alloc_ring_meta();
void                free_ring_meta(unsigned int* p);
unsigned long long* alloc_mh_stats();
void                free_mh_stats(unsigned long long* p);

struct MhParams {
    // The miner shares the sampler's view/budget/guide-table/MIS parameters
    // verbatim — pass the SAME SampleParams used for launch_sample so the
    // balance-heuristic densities agree exactly across both kernels.
    SampleParams sampler;
    long long total_steps = 0;      // proposals across all chains this launch
    uint32_t epoch = 0;             // view epoch (bump on view change)
    MhChain*      d_chains = nullptr;
    const double2* d_ring = nullptr;
    const unsigned int* d_ring_meta = nullptr;
};
void launch_mh(const MhParams& p);

// Map maintenance.
unsigned int* alloc_imap();
void          free_imap(unsigned int* d_map);
void          zero_imap(unsigned int* d_map, cudaStream_t stream);
void          halve_imap(unsigned int* d_map, int n, cudaStream_t stream);

// ---- display: histogram equalisation + tone map ----

// Persistent display state buffers (allocated once per histogram size).
//   d_bins : 3 * kEqBins u32 scratch (zeroed each pass)
//   d_cdf  : 3 * kEqBins float, temporally smoothed CDF (persists across frames)
//   d_stats: 8 floats — [0..2] approx per-channel max, [3] nonzero fraction
struct EqParams {
    const unsigned long long* d_hist = nullptr;
    int width = 0, height = 0;
    unsigned int* d_bins  = nullptr;
    float*        d_cdf   = nullptr;
    float*        d_stats = nullptr;
    float clip_limit = 4.0f;   // 1 = pure log-density display, large = full EQ
    float ema_alpha  = 0.25f;  // CDF temporal smoothing
    bool  reset      = false;  // true on view change: adopt new CDF immediately
    cudaStream_t stream = nullptr;
};
void launch_eq_build(const EqParams& p);

struct TonemapParams {
    const unsigned long long* d_hist = nullptr;
    float* d_out = nullptr;          // float4 RGBA in [0,1]
    int width = 0, height = 0;
    const float* d_cdf   = nullptr;  // from launch_eq_build
    const float* d_stats = nullptr;
    float eq_strength = 0.0f;        // 0 = pure reference curve, 1 = pure EQ
    float exposure = 1.0f;           // reference-curve params (eq path ignores)
    float gamma    = 4.0f;
    float norm_floor = 15.0f;
    float shared_max_blend = 0.0f;   // legacy hybrid normalisation [0,1]
    cudaStream_t stream = nullptr;
};
void launch_tonemap_to_float4(const TonemapParams& p);

// Fused tonemap -> RGBA8 (Phase 6a): used when the denoise path is inactive,
// saving a full-frame float4 intermediate + a second launch.
void launch_tonemap_to_rgba8(const TonemapParams& p, unsigned int* d_out_rgba8);

void launch_float4_to_rgba8(const float* d_in, unsigned int* d_out_rgba8,
                            int width, int height, cudaStream_t stream);

// Cheap edge-aware bilateral fallback used when the OptiX denoiser is
// unavailable. Two separable passes (H, V), 5-tap, edge-stops on tonemapped
// luminance. `tmp` is a scratch float4 buffer of width*height*4 floats.
void launch_bilateral_denoise(const float* d_in, float* d_out, float* tmp,
                              int width, int height, float range_sigma,
                              cudaStream_t stream);

}  // namespace buddhabrot
