#include "renderer.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>

#include "app.h"
#include "buddhabrot.cuh"
#include "perturbation.cuh"
#if defined(BUDDHABROT_HAS_OPTIX)
#include "denoiser.cuh"
#endif

namespace {

const char* kVertSrc = R"GLSL(
#version 460 core
const vec2 verts[4] = vec2[](
    vec2(-1.0, -1.0), vec2( 1.0, -1.0),
    vec2(-1.0,  1.0), vec2( 1.0,  1.0));
out vec2 v_uv;
void main() {
    vec2 p = verts[gl_VertexID];
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
)GLSL";

const char* kFragSrc = R"GLSL(
#version 460 core
in vec2 v_uv;
uniform sampler2D u_image;       // RGBA8 already-tone-mapped (and optionally denoised) image
out vec4 fragColor;

void main() {
    fragColor = texture(u_image, v_uv);
}
)GLSL";

GLuint compile(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        GLsizei n = 0;
        glGetShaderInfoLog(sh, sizeof(log), &n, log);
        std::fprintf(stderr, "shader compile failed: %.*s\n", (int)n, log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

GLuint link(GLuint vs, GLuint fs) {
    GLuint p = glCreateProgram();
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        GLsizei n = 0;
        glGetProgramInfoLog(p, sizeof(log), &n, log);
        std::fprintf(stderr, "program link failed: %.*s\n", (int)n, log);
        glDeleteProgram(p);
        return 0;
    }
    glDetachShader(p, vs);
    glDetachShader(p, fs);
    return p;
}

}  // namespace

bool Renderer::create_program() {
    GLuint vs = compile(GL_VERTEX_SHADER, kVertSrc);
    if (!vs) return false;
    GLuint fs = compile(GL_FRAGMENT_SHADER, kFragSrc);
    if (!fs) { glDeleteShader(vs); return false; }
    program_ = link(vs, fs);
    glDeleteShader(vs);
    glDeleteShader(fs);
    if (!program_) return false;

    u_max_         = glGetUniformLocation(program_, "u_max");
    u_exposure_    = glGetUniformLocation(program_, "u_exposure");
    u_gamma_       = glGetUniformLocation(program_, "u_gamma");
    u_nebulabrot_  = glGetUniformLocation(program_, "u_palette");
    u_norm_floor_  = glGetUniformLocation(program_, "u_norm_floor");
    return true;
}

bool Renderer::create_geometry() {
    glGenVertexArrays(1, &vao_);
    return vao_ != 0;
}

bool Renderer::create_hist_resources(int w, int h) {
    hist_w_ = w;
    hist_h_ = h;

    // GL texture (RGBA32UI integer-valued — uintegers don't support linear filtering,
    // so we use GL_NEAREST). The tone-map shader does its own log/smoothstep curve
    // and 1080p+ pixel density makes the lack of bilinear inconsequential.
    glGenTextures(1, &hist_tex_);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    // Display texture is now plain RGBA8 — the CUDA tone-map + (optional)
    // OptiX denoise + float4→RGBA8 chain produces final pixels and we just
    // pass them through a trivial fragment shader.
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    // PBO sized for RGBA8 transfers (one byte per channel × 4 channels = 4 bytes/pixel).
    glGenBuffers(1, &hist_pbo_);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBufferData(GL_PIXEL_UNPACK_BUFFER,
                 (GLsizeiptr)w * h * 4,
                 nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    cudaGraphicsResource* res = nullptr;
    cudaError_t e = cudaGraphicsGLRegisterBuffer(&res, hist_pbo_,
                                                 cudaGraphicsRegisterFlagsWriteDiscard);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaGraphicsGLRegisterBuffer: %s\n", cudaGetErrorString(e));
        return false;
    }
    cuda_pbo_ = res;

    // Persistent histogram in CUDA memory.
    d_hist_ = static_cast<void*>(buddhabrot::alloc_hist(w, h));

    // CUDA tone-map / denoise pipeline buffers.
    cudaMalloc(reinterpret_cast<void**>(&d_tonemap_),  (size_t)w * h * sizeof(float) * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_denoised_), (size_t)w * h * sizeof(float) * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_rgba8_),    (size_t)w * h * sizeof(unsigned int));
    cudaMalloc(reinterpret_cast<void**>(&d_max3_),     sizeof(unsigned int) * 3);

#if defined(BUDDHABROT_HAS_OPTIX)
    if (denoise_enabled_) {
        if (!denoiser::init(w, h)) {
            std::fprintf(stderr, "[renderer] denoiser unavailable: %s — disabling\n",
                         denoiser::last_error());
            denoise_enabled_ = false;
        }
    }
#endif

    chain_count_ = 1 << 16;
    d_chains_ = buddhabrot::alloc_chains(chain_count_);

    // Perturbation-theoretic deep-zoom infrastructure.
    // Reference orbit capacity = 1 M iterations (~16 MB on GPU, fits L2 cache
    // on Ada/Hopper). 16K chains is a modest budget — each chain runs a long
    // Delta orbit per launch.
    d_pt_ref_orbit_   = buddhabrot::alloc_ref_orbit(1'000'000);
    pt_chain_count_   = 1 << 14;
    d_pt_chains_      = buddhabrot::alloc_pt_chains(pt_chain_count_);
    pt_chains_inited_ = false;

    return d_hist_ != nullptr;
}

void Renderer::destroy_hist_resources() {
    if (cuda_pbo_) {
        cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource*>(cuda_pbo_));
        cuda_pbo_ = nullptr;
    }
    if (hist_pbo_) {
        glDeleteBuffers(1, &hist_pbo_);
        hist_pbo_ = 0;
    }
    if (hist_tex_) {
        glDeleteTextures(1, &hist_tex_);
        hist_tex_ = 0;
    }
    if (d_hist_) {
        buddhabrot::free_hist(static_cast<unsigned int*>(d_hist_));
        d_hist_ = nullptr;
    }
    if (d_chains_) {
        buddhabrot::free_chains(static_cast<buddhabrot::MHChainState*>(d_chains_));
        d_chains_ = nullptr;
    }
    if (d_pt_ref_orbit_) {
        buddhabrot::free_ref_orbit(static_cast<buddhabrot::RefOrbit*>(d_pt_ref_orbit_));
        d_pt_ref_orbit_ = nullptr;
    }
    if (d_pt_chains_) {
        buddhabrot::free_pt_chains(static_cast<buddhabrot::PtChainState*>(d_pt_chains_));
        d_pt_chains_ = nullptr;
        pt_chains_inited_ = false;
    }
    if (d_tonemap_)  { cudaFree(d_tonemap_);  d_tonemap_ = nullptr; }
    if (d_denoised_) { cudaFree(d_denoised_); d_denoised_ = nullptr; }
    if (d_rgba8_)    { cudaFree(d_rgba8_);    d_rgba8_ = nullptr; }
    if (d_max3_)     { cudaFree(d_max3_);     d_max3_ = nullptr; }
}

bool Renderer::init(int fb_w, int fb_h) {
    if (!create_program()) return false;
    if (!create_geometry()) return false;
    if (!create_hist_resources(fb_w, fb_h)) return false;
    return true;
}

void Renderer::shutdown() {
    destroy_hist_resources();
    destroy_output_fbo();
    if (vao_) { glDeleteVertexArrays(1, &vao_); vao_ = 0; }
    if (program_) { glDeleteProgram(program_); program_ = 0; }
}

bool Renderer::create_output_fbo(int w, int h) {
    destroy_output_fbo();
    glGenTextures(1, &output_tex_);
    glBindTexture(GL_TEXTURE_2D, output_tex_);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, nullptr);

    glGenFramebuffers(1, &output_fbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, output_fbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, output_tex_, 0);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, 0);

    if (status != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "[renderer] output FBO incomplete (status=0x%x)\n", status);
        destroy_output_fbo();
        return false;
    }
    output_w_ = w;
    output_h_ = h;
    return true;
}

void Renderer::destroy_output_fbo() {
    if (output_fbo_) { glDeleteFramebuffers(1, &output_fbo_); output_fbo_ = 0; }
    if (output_tex_) { glDeleteTextures(1, &output_tex_); output_tex_ = 0; }
    output_w_ = 0;
    output_h_ = 0;
}

void Renderer::resize(int fb_w, int fb_h) {
    if (fb_w == hist_w_ && fb_h == hist_h_) return;
    destroy_hist_resources();
    create_hist_resources(fb_w, fb_h);
}

void Renderer::launch_buddhabrot(App& app, void* hist_buffer) {
    using namespace buddhabrot;
    auto& v = app.view();

    // If a view change just happened, zero the histogram and reseed MH chains.
    static double prev_cx = 0, prev_cy = 0, prev_scale = 0;
    static int    prev_palette = -1;
    static bool   chains_initialised = false;
    bool view_changed =
        prev_cx != v.center_re || prev_cy != v.center_im ||
        prev_scale != v.scale;
    // Palette is display-side only (fragment-shader uniform); the histogram
    // is the same data regardless of palette, so palette changes don't
    // invalidate. We still track prev_palette so the UI can show recent change.
    bool size_changed = false;  // resize already destroyed/recreated

    if (view_changed) {
        zero_hist(static_cast<unsigned int*>(hist_buffer), hist_w_, hist_h_);
        chains_initialised = false;
        pt_chains_inited_  = false;       // also re-seed perturbation chains
        total_orbits_ = 0;
    }

    LaunchParams p{};
    p.d_hist = static_cast<unsigned int*>(hist_buffer);
    p.width = hist_w_;
    p.height = hist_h_;
    p.center_re = v.center_re;
    p.center_im = v.center_im;
    p.scale = v.scale;
    // TheCymaera reference iteration caps. Override LaunchParams defaults
    // explicitly so any future stale default doesn't leak through again.
    p.budget_r = 1000;
    p.budget_g = 100;
    p.budget_b = 10;
    // Nebulabrot palette: R uses the highest iter cap (long, boundary-tracing
    // orbits — the figure's filaments), G mid, B short. At deep zoom we cut
    // R and G caps because (a) orbits with et>5000 contribute mostly to
    // pixels OUTSIDE the visible viewport (wasted iteration cost), and
    // (b) shorter caps mean we can run more orbits per frame, which is the
    // limiting resource at zoom.
    // (TheCymaera defaults handled at the top of this function — no zoom-banded override)
    p.nebulabrot = (v.palette == 0);
    p.threads_per_block = 256;
    p.blocks = 1024;
    p.orbits_per_thread = (int)(orbits_this_frame_ / (p.blocks * p.threads_per_block));
    if (p.orbits_per_thread < 1) p.orbits_per_thread = 1;

    static std::mt19937 rng{42};
    p.rng_seed = rng();

    if (!chains_initialised) {
        // Seed chains with the LARGEST budget so we accept long-orbit c-values
        // (the boundary tracers that produce the filigreed structure). Init
        // is a one-shot cost; the value of a good seed at deep zoom is huge.
        init_chains(static_cast<MHChainState*>(d_chains_), chain_count_,
                    p.rng_seed,
                    v.center_re, v.center_im, v.scale,
                    hist_w_, hist_h_,
                    p.budget_r);
        chains_initialised = true;
    }

    auto t_start = std::chrono::high_resolution_clock::now();

    // Zoom level: 1.0 = default view (viewYSpan=4 → scale=2).
    const double default_scale = 2.0;
    const double zoom = default_scale / std::max(1e-12, v.scale);

    // ===== Perturbation-theoretic deep-zoom (Phase 1+2) =====================
    // Activates above pt_zoom_threshold_ (default 100x). Reference orbit
    // computed on CPU in double; Delta iteration in float32 on GPU; chains
    // are MCMC in delta-space. Below threshold the legacy uniform/MH path
    // runs unchanged.
    const bool pt_active = use_perturbation_
                         && zoom >= pt_zoom_threshold_
                         && d_pt_ref_orbit_ != nullptr
                         && d_pt_chains_    != nullptr;

    if (pt_active) {
        auto* ref       = static_cast<buddhabrot::RefOrbit*>(d_pt_ref_orbit_);
        auto* pt_chains = static_cast<buddhabrot::PtChainState*>(d_pt_chains_);

        // Dynamic R/G/B caps scaled with sqrt(zoom). Heuristic per Gemini
        // DeepThink consensus: orbit dwell to resolve structure at zoom Z
        // is O(sqrt(Z)) for hyperbolic-cascade regions.
        const int  base_r = 1000, base_g = 100, base_b = 10;
        const double zsqrt = std::sqrt(zoom);
        int dyn_r = (int)(base_r * std::max(1.0, zsqrt * 0.05));
        int dyn_g = (int)(base_g * std::max(1.0, zsqrt * 0.05));
        int dyn_b = (int)(base_b * std::max(1.0, zsqrt * 0.05));
        if (dyn_r > ref->capacity) dyn_r = ref->capacity;
        if (dyn_g > ref->capacity) dyn_g = ref->capacity;
        if (dyn_b > ref->capacity) dyn_b = ref->capacity;

        // Rebuild reference orbit on significant view drift.
        const double dx_v = v.center_re - last_pt_view_cx_;
        const double dy_v = v.center_im - last_pt_view_cy_;
        const double scale_drift = std::abs(v.scale - last_pt_view_scale_)
                                 / std::max(v.scale, last_pt_view_scale_ + 1e-300);
        const bool   pan_drift   = (std::abs(dx_v) > v.scale * 0.5)
                                 || (std::abs(dy_v) > v.scale * 0.5);
        const bool   need_build  = (ref->n_iter == 0) || scale_drift > 0.05
                                 || pan_drift || view_changed;
        if (need_build) {
            buddhabrot::build_ref_orbit(
                ref,
                v.center_re, v.center_im,
                v.center_re, v.center_im,
                v.scale,
                dyn_r,
                16.0f);
            last_pt_view_cx_    = v.center_re;
            last_pt_view_cy_    = v.center_im;
            last_pt_view_scale_ = v.scale;
            pt_chains_inited_   = false;
        }

        const float delta_radius = (float)(v.scale * 8.0);
        if (!pt_chains_inited_ && ref->n_iter > 0) {
            buddhabrot::init_pt_chains(
                pt_chains, pt_chain_count_, ref,
                hist_w_, hist_h_,
                v.scale,
                delta_radius,
                p.rng_seed ^ 0xDECAFBADu,
                dyn_r);
            pt_chains_inited_ = true;
        }

        const float view_y_span = (float)(2.0 * v.scale);
        const float view_aspect = (float)hist_w_ / (float)hist_h_;
        const float rot         = 1.5707963267948966f;
        const float cos_nr      = cosf(-rot), sin_nr = sinf(-rot);
        const float sigma_small = (float)(v.scale * 0.005);
        const float sigma_large = (float)(v.scale * 0.10);

        buddhabrot::PtLaunchParams plp{};
        plp.d_hist             = static_cast<unsigned int*>(hist_buffer);
        plp.W                  = hist_w_;
        plp.H                  = hist_h_;
        plp.ref                = ref;
        plp.d_chains           = pt_chains;
        plp.n_chains           = pt_chain_count_;
        plp.orbits_per_thread  = std::max(1, (int)(orbits_this_frame_ / pt_chain_count_));
        plp.budget_r           = dyn_r;
        plp.budget_g           = dyn_g;
        plp.budget_b           = dyn_b;
        plp.view_y_span        = view_y_span;
        plp.view_aspect        = view_aspect;
        plp.cos_neg_rot        = cos_nr;
        plp.sin_neg_rot        = sin_nr;
        plp.sigma_small        = sigma_small;
        plp.sigma_large        = sigma_large;
        plp.delta_radius       = delta_radius;
        plp.glitch_threshold_sq = 1e-6f;
        plp.seed               = p.rng_seed;
        buddhabrot::launch_pt_step(plp);

        cudaDeviceSynchronize();
        auto t_end = std::chrono::high_resolution_clock::now();
        double ms_pt = std::chrono::duration<double, std::milli>(t_end - t_start).count();
        last_compute_ms_ = ms_pt;
        uint64_t did_pt = (uint64_t)plp.orbits_per_thread * (uint64_t)pt_chain_count_;
        total_orbits_  += did_pt;
        orbits_per_sec_ = ms_pt > 0.0 ? (uint64_t)(did_pt / (ms_pt / 1000.0)) : 0;
        const double target_ms_pt = 12.0;
        if (ms_pt > 0.0) {
            double sc = target_ms_pt / ms_pt;
            sc = std::clamp(sc, 0.5, 2.0);
            orbits_this_frame_ = (uint64_t)((double)did_pt * sc);
        }
        orbits_this_frame_ = std::clamp<uint64_t>(orbits_this_frame_, 1ULL << 16, 1ULL << 27);

        prev_cx = v.center_re;
        prev_cy = v.center_im;
        prev_scale = v.scale;
        prev_palette = v.palette;
        return;
    }
    // ===== End perturbation path ============================================

    // Legacy path: uniform-disk + MH mix. At zoom>2 the uniform-disk kernel
    // wastes most orbits on c-values that miss the viewport; mix in MH
    // proportionally. At zoom=1 keep pure uniform.
    const float  uniform_frac = (zoom <= 2.0) ? 1.0f
                              : (zoom <= 10.0) ? 0.50f
                              : (zoom <= 50.0) ? 0.20f
                              : 0.10f;

    LaunchParams up = p;
    up.orbits_per_thread = std::max(1, (int)(p.orbits_per_thread * uniform_frac));
    if (up.orbits_per_thread > 0 && uniform_frac > 0.0f) {
        launch_uniform(up);
    }

    if (uniform_frac < 1.0f) {
        LaunchParams mp = p;
        mp.threads_per_block = 256;
        mp.blocks = (chain_count_ + mp.threads_per_block - 1) / mp.threads_per_block;
        mp.orbits_per_thread = std::max(1, (int)(p.orbits_per_thread * (1.0f - uniform_frac)));
        launch_mh(mp, static_cast<MHChainState*>(d_chains_), chain_count_);
    }

    cudaDeviceSynchronize();
    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    last_compute_ms_ = ms;

    uint64_t did = (uint64_t)p.orbits_per_thread * (uint64_t)p.blocks * (uint64_t)p.threads_per_block;
    total_orbits_ += did;
    orbits_per_sec_ = ms > 0.0 ? (uint64_t)(did / (ms / 1000.0)) : 0;

    // Auto-tune the next frame's sample count to hold ~12 ms compute.
    const double target_ms = 12.0;
    if (ms > 0.0) {
        double scale = target_ms / ms;
        scale = std::clamp(scale, 0.5, 2.0);
        orbits_this_frame_ = (uint64_t)((double)did * scale);
    }
    orbits_this_frame_ = std::clamp<uint64_t>(orbits_this_frame_, 1ULL << 16, 1ULL << 27);

    prev_cx = v.center_re;
    prev_cy = v.center_im;
    prev_scale = v.scale;
    prev_palette = v.palette;
}

void Renderer::run_compute_only(App& app) {
    // CUDA-only: launch kernels into the persistent histogram. No PBO, no GL.
    if (app.view().paused) return;
    auto t_start = std::chrono::high_resolution_clock::now();
    launch_buddhabrot(app, d_hist_);
    cudaDeviceSynchronize();
    auto t_end = std::chrono::high_resolution_clock::now();
    last_compute_ms_ = std::chrono::duration<double, std::milli>(t_end - t_start).count();
}

void Renderer::render_display_only(App& app) {
    // CUDA tone-map → (optional OptiX denoise) → RGBA8 → PBO → texture → quad.
    auto t0 = std::chrono::high_resolution_clock::now();

    buddhabrot::reduce_max(static_cast<unsigned int*>(d_hist_), hist_w_, hist_h_, d_max3_);
    unsigned int h_max[3] = {1u, 1u, 1u};
    cudaMemcpy(h_max, d_max3_, sizeof(h_max), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 3; ++i) h_max[i] = std::max(h_max[i], 1u);
    last_max_[0] = (float)h_max[0];
    last_max_[1] = (float)h_max[1];
    last_max_[2] = (float)h_max[2];
    std::fprintf(stderr, "[display_only] R_max=%u G_max=%u B_max=%u\n",
                 h_max[0], h_max[1], h_max[2]);

    const double default_scale = 2.0;
    const double zoom = default_scale / std::max(1e-12, app.view().scale);
    const float zoom_exposure_scale = (zoom <= 1.5) ? 1.0f
                                                    : (float)(1.0 / std::pow(zoom, 0.65));
    const float effective_exposure = app.view().exposure * zoom_exposure_scale;

    buddhabrot::TonemapParams tp{};
    tp.d_hist = static_cast<unsigned int*>(d_hist_);
    tp.d_out  = d_tonemap_;
    tp.width  = hist_w_;
    tp.height = hist_h_;
    tp.max_r  = h_max[0];
    tp.max_g  = h_max[1];
    tp.max_b  = h_max[2];
    tp.exposure   = effective_exposure;
    tp.gamma      = app.view().gamma;
    tp.norm_floor = 15.0f;
    // Zoom-adaptive blend: at zoom≤2 use per-channel (preserves the natural
    // blue/teal background tint); ramp toward shared-max as zoom increases so
    // the R-dominance from MH-found long orbits doesn't yellow-banana the image.
    {
        float blend = (float)((zoom - 2.0) / 8.0);
        if (blend < 0.0f) blend = 0.0f;
        if (blend > 1.0f) blend = 1.0f;
        tp.use_shared_max = shared_max_norm_ ? blend : 0.0f;
    }
    buddhabrot::launch_tonemap_to_float4(tp);

    const float* display_floats = d_tonemap_;
#if defined(BUDDHABROT_HAS_OPTIX)
    if (denoise_enabled_ && denoiser::ready()) {
        if (denoiser::denoise(d_tonemap_, d_denoised_)) {
            display_floats = d_denoised_;
        }
    }
#endif

    buddhabrot::launch_float4_to_rgba8(display_floats, d_rgba8_, hist_w_, hist_h_);

    cudaGraphicsResource* res = static_cast<cudaGraphicsResource*>(cuda_pbo_);
    cudaGraphicsMapResources(1, &res, 0);
    void* dev_ptr = nullptr;
    size_t mapped_size = 0;
    cudaGraphicsResourceGetMappedPointer(&dev_ptr, &mapped_size, res);
    cudaMemcpy(dev_ptr, d_rgba8_, (size_t)hist_w_ * hist_h_ * 4, cudaMemcpyDeviceToDevice);
    cudaGraphicsUnmapResources(1, &res, 0);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hist_w_, hist_h_,
                    GL_RGBA, GL_UNSIGNED_BYTE, (void*)0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    if (output_fbo_) {
        glBindFramebuffer(GL_FRAMEBUFFER, output_fbo_);
        glViewport(0, 0, output_w_, output_h_);
    } else {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, hist_w_, hist_h_);
    }
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
    if (output_fbo_) glBindFramebuffer(GL_FRAMEBUFFER, 0);

    auto t1 = std::chrono::high_resolution_clock::now();
    last_present_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void Renderer::render_frame(App& app) {
    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. CUDA buddhabrot kernel updates d_hist_ in place.
    if (!app.view().paused) launch_buddhabrot(app, d_hist_);

    // 2. reduce_max → R/G/B max u32s for tone-map normalisation.
    buddhabrot::reduce_max(static_cast<unsigned int*>(d_hist_), hist_w_, hist_h_, d_max3_);
    unsigned int h_max[3] = {1u, 1u, 1u};
    cudaMemcpy(h_max, d_max3_, sizeof(h_max), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 3; ++i) h_max[i] = std::max(h_max[i], 1u);
    last_max_[0] = (float)h_max[0];
    last_max_[1] = (float)h_max[1];
    last_max_[2] = (float)h_max[2];

    // 3. CUDA tone-map: histogram → float4 with a SHARED max so colour ratios
    //    are preserved across zoom (kills the yellow-banana hue drift).
    const double default_scale = 2.0;
    const double zoom = default_scale / std::max(1e-12, app.view().scale);
    const float zoom_exposure_scale = (zoom <= 1.5) ? 1.0f
                                                    : (float)(1.0 / std::pow(zoom, 0.65));
    const float effective_exposure = app.view().exposure * zoom_exposure_scale;

    buddhabrot::TonemapParams tp{};
    tp.d_hist  = static_cast<unsigned int*>(d_hist_);
    tp.d_out   = d_tonemap_;
    tp.width   = hist_w_;
    tp.height  = hist_h_;
    tp.max_r   = h_max[0];
    tp.max_g   = h_max[1];
    tp.max_b   = h_max[2];
    tp.exposure   = effective_exposure;
    tp.gamma      = app.view().gamma;
    tp.norm_floor = 15.0f;
    // Zoom-adaptive blend: at zoom≤2 use per-channel (preserves the natural
    // blue/teal background tint); ramp toward shared-max as zoom increases so
    // the R-dominance from MH-found long orbits doesn't yellow-banana the image.
    {
        float blend = (float)((zoom - 2.0) / 8.0);
        if (blend < 0.0f) blend = 0.0f;
        if (blend > 1.0f) blend = 1.0f;
        tp.use_shared_max = shared_max_norm_ ? blend : 0.0f;
    }
    buddhabrot::launch_tonemap_to_float4(tp);

    // 4. (Optional) OptiX AI denoise: float4 → float4. If unavailable, just
    //    forward the tone-mapped buffer directly.
    const float* display_floats = d_tonemap_;
#if defined(BUDDHABROT_HAS_OPTIX)
    if (denoise_enabled_ && denoiser::ready()) {
        if (denoiser::denoise(d_tonemap_, d_denoised_)) {
            display_floats = d_denoised_;
        }
    }
#endif

    // 5. Encode float4 [0,1] → packed RGBA8 for upload.
    buddhabrot::launch_float4_to_rgba8(display_floats, d_rgba8_, hist_w_, hist_h_);

    // 6. Stream the RGBA8 buffer to the display texture via PBO.
    cudaGraphicsResource* res = static_cast<cudaGraphicsResource*>(cuda_pbo_);
    cudaGraphicsMapResources(1, &res, 0);
    void* dev_ptr = nullptr;
    size_t mapped_size = 0;
    cudaGraphicsResourceGetMappedPointer(&dev_ptr, &mapped_size, res);
    cudaMemcpy(dev_ptr, d_rgba8_, (size_t)hist_w_ * hist_h_ * 4, cudaMemcpyDeviceToDevice);
    cudaGraphicsUnmapResources(1, &res, 0);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hist_w_, hist_h_,
                    GL_RGBA, GL_UNSIGNED_BYTE, (void*)0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // 7. Draw fullscreen quad with passthrough shader.
    if (output_fbo_) {
        glBindFramebuffer(GL_FRAMEBUFFER, output_fbo_);
        glViewport(0, 0, output_w_, output_h_);
    } else {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glViewport(0, 0, hist_w_, hist_h_);
    }
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
    if (output_fbo_) glBindFramebuffer(GL_FRAMEBUFFER, 0);

    auto t1 = std::chrono::high_resolution_clock::now();
    last_present_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count() - last_compute_ms_;
}
