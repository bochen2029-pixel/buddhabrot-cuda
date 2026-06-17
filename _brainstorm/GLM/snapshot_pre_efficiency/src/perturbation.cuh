#pragma once
// Perturbation-theoretic deep-zoom Buddhabrot.
//
// At zoom >> 1, the canonical iteration z_{n+1} = z_n^2 + c suffers from two
// distinct failure modes:
//   1. Spatial cancellation: pixel_pos = (z_n - V_c) loses precision because
//      z_n and V_c share leading bits in float32/64.
//   2. Search rarity: globally-uniform c-sampling cannot find the microscopic
//      c-pre-images whose orbits visit a 1/Z^2 viewport.
//
// Perturbation theory writes c = c0 + delta and z(n) = z0(n) + Delta(n), with
// z0(n) precomputed at high precision once for the reference c0. The kernel
// iterates Delta in float32, looking up the precomputed reference orbit.
//
// The projection trick that fixes spatial cancellation: also precompute
//   Gamma_n = z0(n) - V_c
// at high precision on CPU, ship as float32 (small near viewport), and
// project Delta + Gamma directly without the catastrophic subtraction.
//
// At extreme |Delta| (|Delta| > glitch_threshold), the linearisation breaks
// down. In Buddhabrot this manifests as ghost-trajectory pollution rather
// than a single miscoloured pixel, so the kernel discards the entire orbit
// from that step onward (Pauldelbrot-style rebase is incompatible with
// warp-coherent execution; see DESIGN_SPEC.md notes on glitch handling).
//
// Sampling at deep zoom uses MCMC chains in delta-space (not c-space, since
// delta values are tiny). Chains mutate by Gaussian, accept by viewport-hit
// energy ratio. On view change, chains are re-seeded by short-burst random
// search; on subsequent frames, successful delta values seed the next frame
// (continuous seed tracking via cross-frame chain state).

#include <cstdint>

namespace buddhabrot {

// Reference orbit: precomputed once per frame (or on view change). Stored on
// device for fast warp-broadcast access during Delta iteration.
struct RefOrbit {
    // Reference c (high-precision center of the viewport-aligned c-region)
    double c0_re;
    double c0_im;

    // Reference orbit length (capped at max_iter for the deepest channel R)
    int n_iter;

    // Allocated capacity (max iterations the buffers can hold)
    int capacity;

    // Device arrays, sized [capacity]:
    //   d_z0[n]    = z0(n) as float2  (used in Delta iteration: 2 * z0 * Delta)
    //   d_gamma[n] = z0(n) - V_c as float2  (used for pixel projection)
    // Both float32. At zoom > 1e15, would need DS or MPFR; that's Phase 3.
    float* d_z0;     // float2 array, 2*capacity floats
    float* d_gamma;  // float2 array, 2*capacity floats

    // View parameters at last build (for stale detection)
    double last_view_cx;
    double last_view_cy;
    double last_view_scale;
};

RefOrbit* alloc_ref_orbit(int capacity);
void      free_ref_orbit(RefOrbit* r);

// Build the reference orbit on host (double precision), upload to device.
// c0 is the chosen reference c; V_c is the viewport center (typically c0,
// but they can differ if you want to track an orbit through a moving
// viewport). max_iter caps the iteration count; the orbit may terminate
// earlier if it escapes the bailout radius.
//
// Returns number of iterations actually computed (may be < max_iter if the
// reference orbit escapes early — perturbation past escape is meaningless).
int  build_ref_orbit(RefOrbit* r,
                     double c0_re, double c0_im,
                     double view_cx, double view_cy,
                     double view_scale,
                     int max_iter,
                     float bailout_radius_sq);

// Perturbation MCMC chain state. Lives in delta-space, NOT c-space.
// At deep zoom, |delta| < 1e-10, so float32 is sufficient (the per-step
// roundoff is ~1e-7 relative which is below the glitch threshold).
struct PtChainState {
    float dx;        // delta_re relative to ref c0
    float dy;        // delta_im
    float energy;    // viewport-hit count of last accepted orbit
    uint32_t rng;
};

PtChainState* alloc_pt_chains(int n);
void          free_pt_chains(PtChainState* d_chains);

// Seed chains with random delta values, evaluate each, keep the ones that
// hit the viewport at least once. Run from CPU after build_ref_orbit.
//
// delta_radius defines the range of delta values searched. Typically set to
// view_scale * 4 (so delta-space covers a few viewport widths in c-space).
void init_pt_chains(PtChainState* d_chains, int n_chains,
                    const RefOrbit* r,
                    int W, int H,
                    double view_scale,
                    float delta_radius,
                    uint32_t seed,
                    int max_iter);

// One sampling step: each chain proposes a delta mutation, iterates the
// perturbation orbit, atomically accumulates viewport hits to the histogram
// (R/G/B at iter caps r/g/b), and applies MH accept/reject on the energy
// ratio.
//
// Glitch handling: if |Delta_n|^2 > glitch_threshold_sq during iteration,
// the orbit is discarded from that point onward (no further atomicAdds).
//
// Auto-exposure: caller may use buddhabrot::reduce_max + the result to
// compute exposure parameters (currently the standard pipeline; perturbation
// participates in the same histogram).
struct PtLaunchParams {
    unsigned int* d_hist;
    int W;
    int H;

    const RefOrbit* ref;

    PtChainState* d_chains;
    int n_chains;

    int orbits_per_thread;     // proposals per chain per launch
    int budget_r;              // R-channel iter cap (writes if step <= budget_r)
    int budget_g;
    int budget_b;

    // Viewport parameters in WORLD-relative-to-V_c coordinates.
    // (V_c is implicit — the offset is baked into Gamma_n.)
    float view_y_span;         // 2 * view_scale; very small at deep zoom
    float view_aspect;         // W/H
    float cos_neg_rot;         // cosf(-rot)
    float sin_neg_rot;

    // Mutation sigmas (in delta-space units, NOT c-space). At deep zoom,
    // sigma_small ~ view_y_span * 0.001; sigma_large ~ view_y_span * 0.1.
    float sigma_small;
    float sigma_large;
    float delta_radius;        // |delta| reject threshold (chain bound)

    // Glitch threshold. Standard value: 1e-3. When |Delta|^2 exceeds this,
    // perturbation linearisation has broken down — discard remainder of orbit.
    float glitch_threshold_sq;

    uint32_t seed;
};

void launch_pt_step(const PtLaunchParams& p);

// Convenience: how long did the last perturbation kernel take?
double last_pt_kernel_ms();

}  // namespace buddhabrot
