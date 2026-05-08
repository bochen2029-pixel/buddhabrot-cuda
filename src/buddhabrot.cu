// Buddhabrot CUDA kernels — matches TheCymaera/buddhabrot reference algorithm.
//
// Key contract (per-orbit-STEP channel writes, NOT per-orbit):
//   For each escaping orbit, replay the orbit. At iteration step i (0..et-1):
//     if i <= max_iter_R, increment R channel at this pixel
//     if i <= max_iter_G, increment G channel
//     if i <= max_iter_B, increment B channel
// This makes:
//   R = histogram of pixel visits over the *first 1000* steps of all orbits
//   G = ditto over first 100 steps
//   B = ditto over first 10 steps
// The natural nebulabrot color emerges: hot core (visited by all stages) is white,
// long-orbit filaments are red-only, brief-traversal regions skew blue.
//
// Sample c uniformly in a DISK of radius 2.5 around the origin (not a rectangle),
// with sqrt-of-u radial distribution to get true area-uniform.
//
// Bailout |z|² > 16 (radius=4), not 256.

#include "buddhabrot.cuh"

#include <cuda_runtime.h>
#include <cstdio>

namespace {

// histogram layout: row-major, 4 u32 per pixel (R, G, B, _) — stride 4 so the
// buffer can be uploaded directly as a GL_RGBA32UI texture. The 4th slot per
// pixel is unused. Max-tracking slots live at the tail: `W*H*4 + {0,1,2}`.
//   index(x, y, ch) = (y * W + x) * 4 + ch          (ch in 0..2)
//   max_index(ch)   = W * H * 4 + ch                (ch in 0..2)

cudaEvent_t g_t0 = nullptr;
cudaEvent_t g_t1 = nullptr;
double      g_last_ms = 0.0;

inline void ensure_events() {
    if (!g_t0) cudaEventCreate(&g_t0);
    if (!g_t1) cudaEventCreate(&g_t1);
}

#define CK(call) do {                                                    \
    cudaError_t e = (call);                                              \
    if (e != cudaSuccess) {                                              \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",             \
                     #call, __FILE__, __LINE__, cudaGetErrorString(e));  \
    }                                                                    \
} while (0)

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

__device__ __forceinline__ float random_f32_unit_safe(uint32_t& s) {
    return u01(s);
}

// Two independent N(0, 1) Gaussians via Box-Muller.
__device__ __forceinline__ void gauss2(uint32_t& s, float& g0, float& g1) {
    float u1 = fmaxf(u01(s), 1e-7f);
    float u2 = u01(s);
    float r = sqrtf(-2.0f * logf(u1));
    float a = 6.2831853f * u2;
    g0 = r * cosf(a);
    g1 = r * sinf(a);
}

// Sample a point inside a disk centred on `center` with radius `radius`.
// `uniform_area` = true gives area-uniform (sqrt of radial u). Otherwise concentrated.
__device__ __forceinline__ float2 sample_disk(uint32_t& s, float cx, float cy, float radius, bool uniform_area) {
    float u1 = u01(s);
    float u2 = u01(s);
    if (uniform_area) u2 = sqrtf(u2);
    float theta = 6.28318530718f * u1;
    float r = radius * u2;
    return make_float2(cx + cosf(theta) * r, cy + sinf(theta) * r);
}

// Apply the view transform. Mirrors compute.wgsl `world_to_pixel`:
//   1. Subtract view_center.
//   2. Rotate by -rotation.
//   3. Normalise into [0, 1] using y-span and aspect ratio.
//   4. Scale to integer pixel.
__device__ __forceinline__ int2 world_to_pixel(
    float wx, float wy,
    float view_cx, float view_cy,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect_ratio,
    int W, int H
) {
    float ox = wx - view_cx;
    float oy = wy - view_cy;
    float rx = cos_neg_rot * ox - sin_neg_rot * oy;
    float ry = sin_neg_rot * ox + cos_neg_rot * oy;
    float half_w = view_y_span * 0.5f * view_aspect_ratio;
    float half_h = view_y_span * 0.5f;
    float nx = (rx + half_w) / (2.0f * half_w);
    float ny = (ry + half_h) / (2.0f * half_h);
    int px = (int)floorf(nx * (float)W);
    int py = (int)floorf(ny * (float)H);
    return make_int2(px, py);
}

__device__ __forceinline__ int count_iterations(
    float cx, float cy, int max_iterations, float escape_radius_sq
) {
    float zx = 0.0f, zy = 0.0f;
    int it = 0;
    while (it < max_iterations) {
        float zx2 = zx * zx;
        float zy2 = zy * zy;
        float new_zx = zx2 - zy2 + cx;
        zy = 2.0f * zx * zy + cy;
        zx = new_zx;
        it++;
        if (zx * zx + zy * zy > escape_radius_sq) break;
    }
    return it;
}

__device__ __forceinline__ void increment_pixel_channel(
    unsigned int* hist, int W, int H, int px, int py, int channel
) {
    if (px < 0 || py < 0 || px >= W || py >= H) return;
    int pixels = W * H;
    int index = (py * W + px) * 4 + channel;          // stride 4 for RGBA32UI
    unsigned int new_value = atomicAdd(&hist[index], 1u) + 1u;
    int max_index = pixels * 4 + channel;             // max-slots after the pixel array
    atomicMax(&hist[max_index], new_value);
}

__device__ __forceinline__ void accumulate_orbit(
    float cx, float cy, int iterations,
    int max_iter_r, int max_iter_g, int max_iter_b,
    unsigned int* hist, int W, int H,
    float view_cx, float view_cy,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect_ratio,
    float escape_radius_sq
) {
    float zx = 0.0f, zy = 0.0f;
    for (int i = 0; i < iterations; i++) {
        float zx2 = zx * zx;
        float zy2 = zy * zy;
        float new_zx = zx2 - zy2 + cx;
        zy = 2.0f * zx * zy + cy;
        zx = new_zx;
        // Don't bailout-check here — the orbit may overshoot the escape radius
        // briefly and still be on the visible image. We've already determined
        // it eventually escapes (via count_iterations); replay the path verbatim.
        int2 px = world_to_pixel(zx, zy, view_cx, view_cy, cos_neg_rot, sin_neg_rot,
                                 view_y_span, view_aspect_ratio, W, H);
        if (i <= max_iter_r) increment_pixel_channel(hist, W, H, px.x, px.y, 0);
        if (i <= max_iter_g) increment_pixel_channel(hist, W, H, px.x, px.y, 1);
        if (i <= max_iter_b) increment_pixel_channel(hist, W, H, px.x, px.y, 2);
    }
}

__global__ void k_sample(
    unsigned int* hist, int W, int H,
    int samples_per_thread, uint32_t seed,
    int max_iter_r, int max_iter_g, int max_iter_b,
    float sample_cx, float sample_cy, float sample_radius, int uniform_area_int,
    float view_cx, float view_cy,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect_ratio,
    float escape_radius_sq,
    int anti_int
) {
    uint32_t state = seed + (blockIdx.x * blockDim.x + threadIdx.x) * 747796405u + 1u;
    state = pcg_hash(state);
    if (state == 0u) state = 1u;

    int max_iter = max_iter_r;
    if (max_iter_g > max_iter) max_iter = max_iter_g;
    if (max_iter_b > max_iter) max_iter = max_iter_b;
    bool uniform_area = (uniform_area_int != 0);
    bool anti = (anti_int != 0);

    for (int s = 0; s < samples_per_thread; s++) {
        float2 c = sample_disk(state, sample_cx, sample_cy, sample_radius, uniform_area);
        int it = count_iterations(c.x, c.y, max_iter, escape_radius_sq);
        bool inside = (it >= max_iter);
        if (inside != anti) continue;
        accumulate_orbit(c.x, c.y, it, max_iter_r, max_iter_g, max_iter_b,
                         hist, W, H, view_cx, view_cy, cos_neg_rot, sin_neg_rot,
                         view_y_span, view_aspect_ratio, escape_radius_sq);
    }
}

// ---------- Metropolis-Hastings sampling (zoom-only) ----------
//
// At zoom > ~2× the uniform disk-sampling kernel above wastes most of its
// orbits — they iterate but never visit the visible viewport. MH biases the
// c-sampling toward c-values whose orbits *do* visit it. Each thread carries
// a chain (cx, cy, energy=hits-in-viewport) across kernel calls. Each step
// proposes a small mutation, accepts with prob = E_proposal / E_current, and
// always replays the proposed orbit's hits regardless of accept/reject (the
// orbit was traced anyway). 90 % small mutation + 10 % large redraw.

__device__ __forceinline__ int count_hits_in_viewport(
    float cx, float cy, int max_iter,
    int W, int H,
    float view_cx, float view_cy,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect_ratio,
    float escape_radius_sq,
    int* out_iter
) {
    float zx = 0.0f, zy = 0.0f;
    int hits = 0;
    int it = 0;
    while (it < max_iter) {
        float zx2 = zx * zx;
        float zy2 = zy * zy;
        float new_zx = zx2 - zy2 + cx;
        zy = 2.0f * zx * zy + cy;
        zx = new_zx;
        it++;
        // Same world-to-pixel as the histogram-write path.
        float ox = zx - view_cx;
        float oy = zy - view_cy;
        float rx = cos_neg_rot * ox - sin_neg_rot * oy;
        float ry = sin_neg_rot * ox + cos_neg_rot * oy;
        float half_w = view_y_span * 0.5f * view_aspect_ratio;
        float half_h = view_y_span * 0.5f;
        if (rx > -half_w && rx < half_w && ry > -half_h && ry < half_h) hits++;
        if (zx * zx + zy * zy > escape_radius_sq) {
            *out_iter = it;
            return hits;
        }
    }
    *out_iter = -1;   // didn't escape — interior
    return 0;
}

__global__ void k_mh_init(
    buddhabrot::MHChainState* chains, int N, uint32_t seed,
    int max_iter,
    float sample_cx, float sample_cy, float sample_radius,
    float view_cx, float view_cy,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect_ratio,
    float escape_radius_sq,
    int W, int H
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    uint32_t state = seed + tid * 747796405u + 1u;
    state = pcg_hash(state);
    if (state == 0u) state = 1u;

    // Search up to 256 random c-values; pick the one whose orbit hits the viewport
    // most. Even a single hit is enough seed for MH to bootstrap from.
    float best_cx = 0.0f, best_cy = 0.0f;
    int   best_hits = 0;
    for (int t = 0; t < 256; t++) {
        float2 c = sample_disk(state, sample_cx, sample_cy, sample_radius, true);
        int it = -1;
        int h = count_hits_in_viewport(c.x, c.y, max_iter, W, H,
                                       view_cx, view_cy, cos_neg_rot, sin_neg_rot,
                                       view_y_span, view_aspect_ratio, escape_radius_sq, &it);
        if (it < 0) continue;            // didn't escape — interior, skip
        if (h > best_hits) {
            best_cx = c.x;
            best_cy = c.y;
            best_hits = h;
            if (best_hits >= 4) break;   // good enough; MH will refine
        }
    }
    chains[tid].cx = best_cx;
    chains[tid].cy = best_cy;
    chains[tid].energy = (float)max(best_hits, 1);
    chains[tid].rng = state;
}

__global__ void k_mh_step(
    buddhabrot::MHChainState* chains, int N,
    unsigned int* hist, int W, int H,
    int steps_per_thread,
    int max_iter_r, int max_iter_g, int max_iter_b,
    float sample_cx, float sample_cy, float sample_radius,
    float sigma_small, float sigma_large,   // mutation sigmas (small primary, large for occasional kicks)
    float view_cx, float view_cy,
    float cos_neg_rot, float sin_neg_rot,
    float view_y_span, float view_aspect_ratio,
    float escape_radius_sq
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;
    buddhabrot::MHChainState st = chains[tid];
    uint32_t state = st.rng;
    int max_iter = max_iter_r;
    if (max_iter_g > max_iter) max_iter = max_iter_g;
    if (max_iter_b > max_iter) max_iter = max_iter_b;

    for (int s = 0; s < steps_per_thread; s++) {
        float u = random_f32_unit_safe(state);
        float prop_cx, prop_cy;
        if (u < 0.10f) {
            // 10 % large redraw — uniform disk re-sample.
            float2 c = sample_disk(state, sample_cx, sample_cy, sample_radius, true);
            prop_cx = c.x;
            prop_cy = c.y;
        } else if (u < 0.40f) {
            // 30 % medium kick — sigma_large Gaussian.
            float g0, g1;
            gauss2(state, g0, g1);
            prop_cx = st.cx + g0 * sigma_large;
            prop_cy = st.cy + g1 * sigma_large;
        } else {
            // 60 % small mutation — sigma_small Gaussian.
            float g0, g1;
            gauss2(state, g0, g1);
            prop_cx = st.cx + g0 * sigma_small;
            prop_cy = st.cy + g1 * sigma_small;
        }
        // Reject proposals outside the c-disk.
        float dx = prop_cx - sample_cx, dy = prop_cy - sample_cy;
        if (dx * dx + dy * dy > sample_radius * sample_radius) continue;

        int it = -1;
        int h = count_hits_in_viewport(prop_cx, prop_cy, max_iter, W, H,
                                       view_cx, view_cy, cos_neg_rot, sin_neg_rot,
                                       view_y_span, view_aspect_ratio, escape_radius_sq, &it);
        if (it < 0) continue;            // interior — no contribution
        if (h == 0) continue;            // misses viewport entirely — skip

        // Always accumulate the proposed orbit's hits.
        accumulate_orbit(prop_cx, prop_cy, it, max_iter_r, max_iter_g, max_iter_b,
                         hist, W, H, view_cx, view_cy, cos_neg_rot, sin_neg_rot,
                         view_y_span, view_aspect_ratio, escape_radius_sq);

        // Acceptance: ratio of energies (h vs current).
        float E_prop = (float)h;
        float alpha = E_prop / fmaxf(st.energy, 1e-6f);
        bool accept = (alpha >= 1.0f) || (random_f32_unit_safe(state) < alpha);
        if (accept) {
            st.cx = prop_cx;
            st.cy = prop_cy;
            st.energy = E_prop;
        }
    }
    st.rng = state;
    chains[tid] = st;
}

}  // namespace

namespace buddhabrot {

unsigned int* alloc_hist(int width, int height) {
    // 4 u32 per pixel + 3 u32 max-slots tail (one extra at end for alignment).
    size_t element_count = (size_t)width * height * 4 + 4;
    unsigned int* p = nullptr;
    CK(cudaMalloc(&p, sizeof(unsigned int) * element_count));
    CK(cudaMemset(p, 0, sizeof(unsigned int) * element_count));
    return p;
}

void free_hist(unsigned int* d_hist) {
    if (d_hist) cudaFree(d_hist);
}

void zero_hist(unsigned int* d_hist, int width, int height) {
    if (!d_hist) return;
    size_t element_count = (size_t)width * height * 4 + 4;
    cudaMemset(d_hist, 0, sizeof(unsigned int) * element_count);
}

void launch_uniform(const LaunchParams& p) {
    ensure_events();
    cudaEventRecord(g_t0);
    // Convert "scale" (vertical half-extent in real-axis units) → view_y_span.
    // Reference uses span (full height) = 4 by default. Our app's `scale` is
    // the half-extent so view_y_span = 2 * scale.
    const float view_y_span = (float)(2.0 * p.scale);
    const float aspect = (float)p.width / (float)p.height;
    // Buddha-canonical orientation: rotation = π/2.
    const float rot = 1.5707963267948966f;
    const float cos_nr = cosf(-rot);
    const float sin_nr = sinf(-rot);
    // Reference defaults: sample disk radius=2.5 centred at origin, uniform-area.
    const float sample_cx = 0.0f, sample_cy = 0.0f, sample_radius = 2.5f;
    const int   uniform_area = 1;
    const float bailout_radius_sq = 16.0f;
    const int   anti = 0;

    int total_threads = p.blocks * p.threads_per_block;
    int spt = p.orbits_per_thread > 0 ? p.orbits_per_thread : 1;
    k_sample<<<p.blocks, p.threads_per_block>>>(
        p.d_hist, p.width, p.height,
        spt, p.rng_seed,
        p.budget_r, p.budget_g, p.budget_b,
        sample_cx, sample_cy, sample_radius, uniform_area,
        (float)p.center_re, (float)p.center_im, cos_nr, sin_nr,
        view_y_span, aspect,
        bailout_radius_sq, anti
    );
    (void)total_threads;
    cudaEventRecord(g_t1);
    cudaEventSynchronize(g_t1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, g_t0, g_t1);
    g_last_ms = ms;
}

// MH sampling — gated on zoom in renderer. At zoom ≈ 1× this is unused; at
// zoom > 2× the renderer mixes uniform + MH; at zoom > 10× MH dominates.

MHChainState* alloc_chains(int n) {
    MHChainState* p = nullptr;
    CK(cudaMalloc(&p, sizeof(MHChainState) * (size_t)n));
    return p;
}
void free_chains(MHChainState* d_chains) { if (d_chains) cudaFree(d_chains); }

void init_chains(MHChainState* d_chains, int n, uint32_t seed,
                 double center_re, double center_im, double scale,
                 int width, int height,
                 int budget_max) {
    const float view_y_span = (float)(2.0 * scale);
    const float aspect = (float)width / (float)height;
    const float rot = 1.5707963267948966f;
    const float cos_nr = cosf(-rot), sin_nr = sinf(-rot);
    const int tpb = 256;
    const int blocks = (n + tpb - 1) / tpb;
    k_mh_init<<<blocks, tpb>>>(
        d_chains, n, seed, budget_max,
        0.0f, 0.0f, 2.5f,                        // sample disk
        (float)center_re, (float)center_im,
        cos_nr, sin_nr,
        view_y_span, aspect,
        16.0f,                                   // bailout |z|² > 16
        width, height
    );
    CK(cudaDeviceSynchronize());
}

void launch_mh(const LaunchParams& p, MHChainState* d_chains, int n_chains) {
    ensure_events();
    cudaEventRecord(g_t0);
    const float view_y_span = (float)(2.0 * p.scale);
    const float aspect = (float)p.width / (float)p.height;
    const float rot = 1.5707963267948966f;
    const float cos_nr = cosf(-rot), sin_nr = sinf(-rot);
    const float sample_radius = 2.5f;
    const float bailout_sq = 16.0f;

    // Mutation sigmas: sigma_small ~ a few pixels in c-space at current zoom;
    // sigma_large ~ figure-feature scale (one bulb diameter at default zoom).
    // Both scale with view_y_span so MH adapts to zoom level.
    const float sigma_small = fmaxf(view_y_span * 0.005f, 1e-7f);
    const float sigma_large = fminf(view_y_span * 0.20f, sample_radius * 0.5f);

    const int tpb = p.threads_per_block > 0 ? p.threads_per_block : 256;
    const int blocks = (n_chains + tpb - 1) / tpb;
    int spt = p.orbits_per_thread > 0 ? p.orbits_per_thread : 1;
    k_mh_step<<<blocks, tpb>>>(
        d_chains, n_chains,
        p.d_hist, p.width, p.height,
        spt,
        p.budget_r, p.budget_g, p.budget_b,
        0.0f, 0.0f, sample_radius,
        sigma_small, sigma_large,
        (float)p.center_re, (float)p.center_im,
        cos_nr, sin_nr,
        view_y_span, aspect,
        bailout_sq
    );
    cudaEventRecord(g_t1);
    cudaEventSynchronize(g_t1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, g_t0, g_t1);
    g_last_ms = ms;
}

void reduce_max(const unsigned int* d_hist, int width, int height, unsigned int* d_max3) {
    cudaMemcpy(d_max3, d_hist + (size_t)width * height * 4, sizeof(unsigned int) * 3,
               cudaMemcpyDeviceToDevice);
}

// ---------- CUDA-side tone-map (replaces the GLSL fragment shader) ----------

namespace {

__global__ void k_tonemap(
    const unsigned int* __restrict__ hist,
    float* __restrict__ out,
    int W, int H,
    float ref_r, float ref_g, float ref_b,
    float exposure, float gamma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = (y * W + x) * 4;
    float r = (float)hist[idx + 0] * exposure;
    float g = (float)hist[idx + 1] * exposure;
    float b = (float)hist[idx + 2] * exposure;
    float tr = fminf(fmaxf(r / ref_r, 0.0f), 1.0f);
    float tg = fminf(fmaxf(g / ref_g, 0.0f), 1.0f);
    float tb = fminf(fmaxf(b / ref_b, 0.0f), 1.0f);
    // Reference tone curve: 1 - (1 - t)^gamma.
    float cr = 1.0f - powf(1.0f - tr, gamma);
    float cg = 1.0f - powf(1.0f - tg, gamma);
    float cb = 1.0f - powf(1.0f - tb, gamma);
    int oi = idx;  // float4 output, same stride
    out[oi + 0] = cr;
    out[oi + 1] = cg;
    out[oi + 2] = cb;
    out[oi + 3] = 1.0f;
}

__global__ void k_float4_to_rgba8(
    const float* __restrict__ in,
    unsigned int* __restrict__ out,    // packed RGBA8 in u32-per-pixel
    int W, int H
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int i = y * W + x;
    int fi = i * 4;
    unsigned int r = (unsigned int)fminf(fmaxf(in[fi + 0] * 255.0f + 0.5f, 0.0f), 255.0f);
    unsigned int g = (unsigned int)fminf(fmaxf(in[fi + 1] * 255.0f + 0.5f, 0.0f), 255.0f);
    unsigned int b = (unsigned int)fminf(fmaxf(in[fi + 2] * 255.0f + 0.5f, 0.0f), 255.0f);
    unsigned int a = 255u;
    out[i] = r | (g << 8) | (b << 16) | (a << 24);
}

}  // namespace

void launch_tonemap_to_float4(const TonemapParams& p) {
    // Hybrid normalisation: blend per-channel max with shared (max of all three)
    // based on caller-supplied use_shared_max factor in [0, 1]:
    //   0 → pure per-channel (matches reference; natural emergent colour)
    //   1 → pure shared scalar (kills R-channel dominance at zoom)
    // The renderer picks a value as a function of zoom — small at zoom=1 to
    // preserve the blue-teal natural tint, large at deep zoom to stop R from
    // turning the image yellow-banana when MH chains find long orbits.
    float floor_v = p.norm_floor > 0.0f ? p.norm_floor : 1.0f;
    unsigned int gm = p.max_r;
    if (p.max_g > gm) gm = p.max_g;
    if (p.max_b > gm) gm = p.max_b;
    float gmv = fmaxf((float)gm, floor_v);
    float per_r = fmaxf((float)p.max_r, floor_v);
    float per_g = fmaxf((float)p.max_g, floor_v);
    float per_b = fmaxf((float)p.max_b, floor_v);
    float t = (float)p.use_shared_max;   // [0, 1] blend factor (caller sets it)
    if (t < 0.0f) t = 0.0f;
    if (t > 1.0f) t = 1.0f;
    float ref_r = per_r * (1.0f - t) + gmv * t;
    float ref_g = per_g * (1.0f - t) + gmv * t;
    float ref_b = per_b * (1.0f - t) + gmv * t;
    dim3 block(16, 16);
    dim3 grid((p.width + block.x - 1) / block.x, (p.height + block.y - 1) / block.y);
    k_tonemap<<<grid, block>>>(p.d_hist, p.d_out, p.width, p.height,
                                ref_r, ref_g, ref_b, p.exposure, p.gamma);
}

void launch_float4_to_rgba8(const float* d_in, unsigned int* d_out_rgba8,
                            int width, int height) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    k_float4_to_rgba8<<<grid, block>>>(d_in, d_out_rgba8, width, height);
}

double last_kernel_ms() { return g_last_ms; }

}  // namespace buddhabrot
