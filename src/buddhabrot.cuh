#pragma once
// Host-callable wrapper API for the Buddhabrot CUDA kernels.
// Implementation in buddhabrot.cu.

#include <cstdint>

struct ViewState;

namespace buddhabrot {

// Histogram is stored as uint32_t per channel (4 channels × 4 bytes = 16 bytes/pixel).
// uint atomicAdd is exact and fast on Ada/Blackwell; f32 atomics saturate at 2^24
// hits per pixel which a single peak pixel reaches in seconds at zoom.
struct LaunchParams {
    unsigned int* d_hist = nullptr;
    int    width = 0;
    int    height = 0;
    double center_re = -0.5;
    double center_im = 0.0;
    double scale = 1.5;            // half-height in complex units
    // Iteration caps per channel (TheCymaera defaults). Channel 0 (R) gets
    // the most permissive condition `i <= budget_r`, so it accumulates the
    // longest orbits' filament-tracing tail. Channel 2 (B) is most restrictive,
    // accumulating only the first ~10 visits of every orbit (gives the inner-
    // ring core glow).
    int    budget_r = 1000;
    int    budget_g = 100;
    int    budget_b = 10;
    bool   nebulabrot = true;      // unused (kept for ABI)
    int    orbits_per_thread = 16;
    int    threads_per_block = 256;
    int    blocks = 1024;
    uint32_t rng_seed = 0;
};

// Allocate / zero / free the histogram device buffer.
unsigned int* alloc_hist(int width, int height);
void          free_hist(unsigned int* d_hist);
void          zero_hist(unsigned int* d_hist, int width, int height);

// One uniform-sample launch.
void   launch_uniform(const LaunchParams& p);

// Metropolis-Hastings: maintain MH chains across calls.
struct MHChainState {
    float cx;
    float cy;
    float energy;
    uint32_t rng;
};
MHChainState* alloc_chains(int n);
void          free_chains(MHChainState* d_chains);
void          init_chains(MHChainState* d_chains, int n, uint32_t seed,
                          double center_re, double center_im, double scale,
                          int width, int height,
                          int budget_max);
void          launch_mh(const LaunchParams& p, MHChainState* d_chains, int n_chains);

// Find max value in each channel (parallel reduction). Returns into d_max3 as uint.
void          reduce_max(const unsigned int* d_hist, int width, int height, unsigned int* d_max3);

// Util
double last_kernel_ms();

}  // namespace buddhabrot
