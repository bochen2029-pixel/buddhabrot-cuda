#pragma once
// Renderer (v4): owns the GL display pipeline and the CUDA kernel launches.
//
// Two-stream architecture:
//   stream_compute_  — accumulation batches, sized by autotune, free-running.
//   stream_display_  — EQ stats -> tone map -> (optional denoise) -> RGBA8
//                      pack -> PBO, every frame.
// The display chain reads the histogram while the compute stream is writing
// it; uint64 adds are individually atomic, so a frame just sees counts a few
// milliseconds "younger" in some pixels — invisible for an accumulation
// integral, and it buys complete decoupling: presentation never waits for
// sampling. The CPU never calls cudaDeviceSynchronize in the frame loop;
// batch timing comes from event queries one frame late.
//
// View changes do not flash black: the previous composite is kept as a
// texture and reprojected under the new view transform while the fresh
// histogram accumulates (crossfade ~0.35 s).

#include <cstdint>
#include <cuda_runtime.h>

#include "buddhabrot.cuh"
#include "guide.h"

class App;

// Provenance for raw tile dumps (GIGARENDER_PROPOSAL §7.1 v2).
struct RawTileInfo {
    int tile_col = 0, tile_row = 0, grid_cols = 1, grid_rows = 1;
    int full_w = 0, full_h = 0;
    double full_cx = 0.0, full_cy = 0.0, full_scale = 2.0;
    uint64_t seed64 = 42;
};

class Renderer {
public:
    bool init(int fb_w, int fb_h);
    void shutdown();
    void resize(int fb_w, int fb_h);
    void render_frame(App& app);

    // Headless fast path: accumulation only (synchronous, for steady
    // progress accounting), then one display pass at the end.
    void run_compute_only(App& app);
    void render_display_only(App& app);

    // Stats for the UI overlay.
    double   last_compute_ms() const { return last_compute_ms_; }
    double   last_present_ms() const { return last_present_ms_; }
    uint64_t total_orbits()  const { return total_orbits_; }
    uint64_t orbits_this_frame() const { return orbits_this_frame_; }
    uint64_t orbits_per_sec()    const { return orbits_per_sec_; }
    float    current_eq_strength() const { return last_eq_strength_; }
    bool     ds_active() const { return ds_active_; }
    float    alpha_view() const { return guide_.alpha_view(); }
    float    alpha_global() const { return guide_.alpha_global(); }
    float    mh_share() const { return mh_share_; }
    float    b_estimate() const { return b_estimate_; }

    // Settings.
    bool  denoise_enabled() const { return denoise_enabled_; }
    void  set_denoise_enabled(bool v) { denoise_enabled_ = v; }
    bool  guide_enabled() const { return guide_.enabled(); }
    void  set_guide_enabled(bool v) { guide_.set_enabled(v); }
    bool  eq_auto() const { return eq_auto_; }
    void  set_eq_auto(bool v) { eq_auto_ = v; }
    float eq_strength() const { return eq_strength_; }
    void  set_eq_strength(float v) { eq_strength_ = v; }
    float eq_clip() const { return eq_clip_; }
    void  set_eq_clip(float v) { eq_clip_ = v; }
    bool  use_perturbation() const { return use_perturbation_; }
    void  set_use_perturbation(bool v) { use_perturbation_ = v; }

    // Raw tile mode (GIGARENDER_PROPOSAL): track sum(w^2), pin the lambda
    // floor, force the miner off, refuse the overflow halver (L9/L14).
    void  set_raw_mode(bool v) { raw_mode_ = v; }
    bool  raw_mode() const { return raw_mode_; }
    void  set_guide_low(bool v) { guide_.set_guide_low(v); }
    void  set_min_uniform(float v) { guide_.set_min_uniform(v); }
    void  set_seed64(uint64_t s) { seed_state_ = s ^ 0x9E3779B97F4A7C15ull; }
    bool  dump_raw(const App& app, const char* path, const RawTileInfo& info);

    // Headless off-screen output target.
    bool create_output_fbo(int w, int h);
    void destroy_output_fbo();
    unsigned int output_fbo() const { return output_fbo_; }
    unsigned int output_tex() const { return output_tex_; }
    int output_w() const { return output_w_; }
    int output_h() const { return output_h_; }

private:
    // GL
    unsigned int program_ = 0;          // composite shader (live + reprojected prev)
    unsigned int vao_ = 0;
    unsigned int hist_tex_ = 0;         // live tone-mapped RGBA8
    unsigned int prev_tex_ = 0;         // snapshot of last composite (crossfade source)
    unsigned int composite_tex_ = 0;    // this frame's composite target
    unsigned int composite_fbo_ = 0;
    unsigned int hist_pbo_ = 0;
    void*        cuda_pbo_ = nullptr;

    // Off-screen output target (headless).
    unsigned int output_fbo_ = 0;
    unsigned int output_tex_ = 0;
    int output_w_ = 0;
    int output_h_ = 0;

    int hist_w_ = 0;
    int hist_h_ = 0;

    // CUDA streams + events.
    cudaStream_t stream_compute_ = nullptr;
    cudaStream_t stream_display_ = nullptr;
    static constexpr int kBatchSlots = 2;
    struct Batch {
        cudaEvent_t beg = nullptr, end = nullptr;
        long long   orbits = 0;
        bool        active = false;
    };
    Batch batches_[kBatchSlots];
    int batch_head_ = 0;   // next slot to launch into
    int batch_tail_ = 0;   // oldest in-flight slot

    // CUDA buffers.
    unsigned long long* d_hist_ = nullptr;
    float*        d_tonemap_  = nullptr;
    float*        d_denoised_ = nullptr;
    float*        d_bilat_tmp_ = nullptr;   // scratch for bilateral fallback ping-pong
    unsigned int* d_rgba8_    = nullptr;
    unsigned int* d_eq_bins_  = nullptr;   // 3 * kEqBins u32
    float*        d_eq_cdf_   = nullptr;   // 3 * kEqBins float (persistent)
    float*        d_eq_stats_ = nullptr;   // 8 floats

    buddhabrot::GuideMaps guide_;
    bool guide_ready_ = false;

    // Metropolis miner (deep zoom): chains, crossing ring, b-estimate stats.
    buddhabrot::MhChain* d_mh_chains_ = nullptr;
    double2*             d_ring_      = nullptr;
    unsigned int*        d_ring_meta_ = nullptr;
    unsigned long long*  d_mh_stats_  = nullptr;
    unsigned long long*  h_mh_stats_  = nullptr;   // pinned mirror, 2 entries
    float*               h_eq_stats_  = nullptr;   // pinned mirror, 8 floats
    cudaEvent_t mh_stats_done_   = nullptr;
    bool     mh_stats_pending_   = false;
    uint32_t mh_stats_epoch_     = 0;
    int      mh_stats_cooldown_  = 0;
    float    b_estimate_ = 0.0f;
    uint32_t view_epoch_ = 1;
    float    mh_share_   = 0.0f;

    // Settings.
    bool  denoise_enabled_ = false;   // interactive default off; headless turns it on
    bool  eq_auto_     = true;
    float eq_strength_ = 1.0f;        // manual value when !eq_auto_
    float eq_clip_     = 4.0f;
    bool  use_perturbation_ = false;  // parked: see BUILD_LOG 2026-06-10
    bool  raw_mode_ = false;
    // RNG stream state (splitmix64); mutable because batch-seed draws happen
    // inside const param-building.
    mutable uint64_t seed_state_ = 0x9E3779B97F4A7C15ull ^ 42ull;

    // Frame state.
    bool   eq_reset_pending_ = true;
    double prev_cx_ = 1e300, prev_cy_ = 1e300, prev_scale_ = 1e300;
    double displayed_cx_ = 0.0, displayed_cy_ = 0.0, displayed_scale_ = 2.0;
    bool   have_display_ = false;
    float  crossfade_ = 0.0f;
    bool   have_prev_ = false;
    double prev_view_cx_ = 0.0, prev_view_cy_ = 0.0, prev_view_scale_ = 2.0;
    double last_frame_time_ = 0.0;
    double last_view_change_time_ = -1e9;
    float  last_eq_strength_ = 0.0f;
    bool   ds_active_ = false;

    // Sampling autotune.
    uint64_t orbits_this_frame_ = 1ull << 20;
    uint64_t orbits_per_sec_    = 0;
    uint64_t total_orbits_      = 0;
    uint32_t frame_counter_     = 0;   // display-throttle parity (Phase 6b)

    double last_compute_ms_ = 0.0;
    double last_present_ms_ = 0.0;

    // GL uniforms.
    int u_live_ = -1, u_prev_ = -1, u_fade_ = -1, u_scale_ = -1, u_offset_ = -1;

    bool create_program();
    bool create_geometry();
    bool create_hist_resources(int w, int h);
    void destroy_hist_resources();

    void handle_view_change(const App& app);
    void pump_batches(App& app, double zoom, bool synchronous);
    void pump_mh_stats(double zoom);
    void run_display_chain(App& app, double zoom, bool fresh_stats);
    void upload_and_draw(App& app, bool composite_to_screen);
    buddhabrot::SampleParams make_sample_params(const App& app, double zoom) const;
};
