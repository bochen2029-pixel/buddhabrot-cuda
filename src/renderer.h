#pragma once
// Renderer: owns the GL display pipeline and the CUDA kernel launches.
// Compute writes to a CUDA-mapped float4 buffer that's also bound as an
// OpenGL R32F-quad texture for the tone-map fragment shader to sample.

#include <cstdint>

class App;

class Renderer {
public:
    bool init(int fb_w, int fb_h);
    void shutdown();
    void resize(int fb_w, int fb_h);
    void render_frame(App& app);

    // Headless fast path: run only the CUDA kernel (no PBO upload, no
    // reduce_max, no GL drawing). Lets a high-res offline render spend its
    // time on actual orbit sampling instead of per-frame display overhead.
    void run_compute_only(App& app);
    // Pair with run_compute_only — does the PBO copy + reduce_max + GL quad
    // draw using the current histogram. Call once at the end of the headless
    // accumulation loop.
    void render_display_only(App& app);

    // For UI overlay
    double last_compute_ms() const { return last_compute_ms_; }
    double last_present_ms() const { return last_present_ms_; }
    uint64_t total_orbits()  const { return total_orbits_; }
    uint64_t orbits_this_frame() const { return orbits_this_frame_; }
    uint64_t orbits_per_sec()    const { return orbits_per_sec_; }

    // Headless mode: render the tone-mapped output into an off-screen FBO of
    // the requested resolution rather than the default framebuffer (which on
    // Windows is capped at desktop size even for invisible windows). Caller
    // takes ownership of binding/unbinding via the public API.
    bool create_output_fbo(int w, int h);
    void destroy_output_fbo();
    unsigned int output_fbo() const { return output_fbo_; }
    unsigned int output_tex() const { return output_tex_; }
    int output_w() const { return output_w_; }
    int output_h() const { return output_h_; }

private:
    // GL
    unsigned int program_ = 0;
    unsigned int vao_ = 0;
    unsigned int hist_tex_ = 0;
    unsigned int hist_pbo_ = 0;
    void*        cuda_pbo_ = nullptr;

    // Off-screen output target (headless / arbitrary-resolution renders).
    unsigned int output_fbo_ = 0;
    unsigned int output_tex_ = 0;
    int output_w_ = 0;
    int output_h_ = 0;

    // Sizes
    int hist_w_ = 0;
    int hist_h_ = 0;

    // CUDA buffers
    void* d_hist_ = nullptr;        // RGBA32UI histogram (orbit-step accumulation)
    void* d_chains_ = nullptr;      // MH chain state
    int   chain_count_ = 0;

    // Perturbation-theoretic deep-zoom (Phase 1+2). Activates automatically
    // when zoom >= pt_zoom_threshold_; otherwise legacy uniform/MH path runs
    // unchanged. See src/perturbation.{cuh,cu} for the math + kernels.
    void*  d_pt_ref_orbit_  = nullptr;       // buddhabrot::RefOrbit*
    void*  d_pt_chains_     = nullptr;       // buddhabrot::PtChainState*
    int    pt_chain_count_  = 0;
    bool   pt_chains_inited_ = false;
    bool   use_perturbation_  = true;        // master toggle
    double pt_zoom_threshold_ = 100.0;       // engage above this zoom
    double last_pt_view_cx_    = 0.0;
    double last_pt_view_cy_    = 0.0;
    double last_pt_view_scale_ = 0.0;

    // CUDA tone-map + denoise pipeline buffers (replace the GLSL tone-map path).
    float*        d_tonemap_   = nullptr;  // float4 W*H — tone-mapped intensities in [0,1]
    float*        d_denoised_  = nullptr;  // float4 W*H — OptiX denoised result
    unsigned int* d_rgba8_     = nullptr;  // packed RGBA8, W*H u32 — uploaded to display tex
    unsigned int* d_max3_      = nullptr;  // 3 u32 — R/G/B max values from reduce_max
    bool          denoise_enabled_ = true;
    bool          shared_max_norm_ = true;

    // Sampling auto-tune
    uint64_t orbits_this_frame_ = 256 * 1024;
    uint64_t orbits_per_sec_    = 0;
    uint64_t total_orbits_      = 0;

    // Timing
    double last_compute_ms_ = 0.0;
    double last_present_ms_ = 0.0;
    float  last_max_[3] = { 1.f, 1.f, 1.f };

    public:
    const float* last_max() const { return last_max_; }
    bool denoise_enabled() const { return denoise_enabled_; }
    void set_denoise_enabled(bool v) { denoise_enabled_ = v; }
    bool shared_max_norm() const { return shared_max_norm_; }
    void set_shared_max_norm(bool v) { shared_max_norm_ = v; }
    bool use_perturbation() const { return use_perturbation_; }
    void set_use_perturbation(bool v) { use_perturbation_ = v; }
    double pt_zoom_threshold() const { return pt_zoom_threshold_; }
    void   set_pt_zoom_threshold(double v) { pt_zoom_threshold_ = v; }
    private:

    // Tone-mapping uniforms (uniform locations cached)
    int u_max_ = -1;
    int u_exposure_ = -1;
    int u_gamma_ = -1;
    int u_nebulabrot_ = -1;
    int u_norm_floor_ = -1;
    int u_color_balance_ = -1;

    // Internals
    bool create_program();
    bool create_geometry();
    bool create_hist_resources(int w, int h);
    void destroy_hist_resources();
    void launch_buddhabrot(App& app, void* hist_buffer);
};
