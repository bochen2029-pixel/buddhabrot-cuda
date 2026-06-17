#include "renderer.h"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "app.h"
#include "buddhabrot.cuh"
#if defined(BUDDHABROT_HAS_OPTIX)
#include "denoiser.cuh"
#endif

namespace {

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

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

// Composite: live tone-mapped image over the previous composite, reprojected
// under the new view transform (uv_old = 0.5 + (uv-0.5)*scale + offset).
// While a fresh histogram accumulates after a zoom/pan, the user sees the
// old image sliding/scaling into place instead of a black flash.
const char* kFragSrc = R"GLSL(
#version 460 core
in vec2 v_uv;
uniform sampler2D u_live;
uniform sampler2D u_prev;
uniform float u_fade;       // 0 = live only
uniform float u_scale;      // s_new / s_old
uniform vec2  u_offset;
out vec4 fragColor;

void main() {
    vec3 live = texture(u_live, v_uv).rgb;
    vec2 uvp = vec2(0.5) + (v_uv - vec2(0.5)) * u_scale + u_offset;
    float inside = step(0.0, uvp.x) * step(uvp.x, 1.0)
                 * step(0.0, uvp.y) * step(uvp.y, 1.0);
    vec3 prev = texture(u_prev, clamp(uvp, vec2(0.0), vec2(1.0))).rgb;
    float w = u_fade * inside;
    fragColor = vec4(mix(live, prev, w), 1.0);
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

GLuint make_rgba8_tex(int w, int h) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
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

    u_live_   = glGetUniformLocation(program_, "u_live");
    u_prev_   = glGetUniformLocation(program_, "u_prev");
    u_fade_   = glGetUniformLocation(program_, "u_fade");
    u_scale_  = glGetUniformLocation(program_, "u_scale");
    u_offset_ = glGetUniformLocation(program_, "u_offset");
    return true;
}

bool Renderer::create_geometry() {
    glGenVertexArrays(1, &vao_);
    return vao_ != 0;
}

bool Renderer::create_hist_resources(int w, int h) {
    hist_w_ = w;
    hist_h_ = h;

    hist_tex_      = make_rgba8_tex(w, h);
    prev_tex_      = make_rgba8_tex(w, h);
    composite_tex_ = make_rgba8_tex(w, h);

    glGenFramebuffers(1, &composite_fbo_);
    glBindFramebuffer(GL_FRAMEBUFFER, composite_fbo_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                           GL_TEXTURE_2D, composite_tex_, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "[renderer] composite FBO incomplete\n");
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        return false;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    glGenBuffers(1, &hist_pbo_);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, (GLsizeiptr)w * h * 4, nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    cudaGraphicsResource* res = nullptr;
    cudaError_t e = cudaGraphicsGLRegisterBuffer(&res, hist_pbo_,
                                                 cudaGraphicsRegisterFlagsWriteDiscard);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaGraphicsGLRegisterBuffer: %s\n", cudaGetErrorString(e));
        return false;
    }
    cuda_pbo_ = res;

    d_hist_ = buddhabrot::alloc_hist(w, h);

    cudaMalloc(reinterpret_cast<void**>(&d_tonemap_),  (size_t)w * h * sizeof(float) * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_denoised_), (size_t)w * h * sizeof(float) * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_bilat_tmp_),(size_t)w * h * sizeof(float) * 4);
    cudaMalloc(reinterpret_cast<void**>(&d_rgba8_),    (size_t)w * h * sizeof(unsigned int));
    cudaMalloc(reinterpret_cast<void**>(&d_eq_bins_),  3 * buddhabrot::kEqBins * sizeof(unsigned int));
    cudaMalloc(reinterpret_cast<void**>(&d_eq_cdf_),   3 * buddhabrot::kEqBins * sizeof(float));
    cudaMalloc(reinterpret_cast<void**>(&d_eq_stats_), 8 * sizeof(float));
    cudaMemset(d_eq_bins_, 0, 3 * buddhabrot::kEqBins * sizeof(unsigned int));
    cudaMemset(d_eq_cdf_,  0, 3 * buddhabrot::kEqBins * sizeof(float));
    {
        float init_stats[8] = { 1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f };
        cudaMemcpy(d_eq_stats_, init_stats, sizeof(init_stats), cudaMemcpyHostToDevice);
    }

#if defined(BUDDHABROT_HAS_OPTIX)
    // The denoiser context is created lazily on first use; init here only
    // sizes its buffers so toggling it at runtime is instant.
    if (!denoiser::init(w, h)) {
        std::fprintf(stderr, "[renderer] denoiser unavailable: %s\n", denoiser::last_error());
    }
#endif

    eq_reset_pending_ = true;
    have_display_ = false;
    have_prev_ = false;
    crossfade_ = 0.0f;
    prev_cx_ = prev_cy_ = prev_scale_ = 1e300;   // force view-change path once

    return d_hist_ != nullptr;
}

void Renderer::destroy_hist_resources() {
    if (cuda_pbo_) {
        cudaGraphicsUnregisterResource(static_cast<cudaGraphicsResource*>(cuda_pbo_));
        cuda_pbo_ = nullptr;
    }
    if (hist_pbo_)      { glDeleteBuffers(1, &hist_pbo_); hist_pbo_ = 0; }
    if (composite_fbo_) { glDeleteFramebuffers(1, &composite_fbo_); composite_fbo_ = 0; }
    if (hist_tex_)      { glDeleteTextures(1, &hist_tex_); hist_tex_ = 0; }
    if (prev_tex_)      { glDeleteTextures(1, &prev_tex_); prev_tex_ = 0; }
    if (composite_tex_) { glDeleteTextures(1, &composite_tex_); composite_tex_ = 0; }
    if (d_hist_)     { buddhabrot::free_hist(d_hist_); d_hist_ = nullptr; }
    if (d_tonemap_)  { cudaFree(d_tonemap_);  d_tonemap_ = nullptr; }
    if (d_denoised_) { cudaFree(d_denoised_); d_denoised_ = nullptr; }
    if (d_bilat_tmp_){ cudaFree(d_bilat_tmp_); d_bilat_tmp_ = nullptr; }
    if (d_rgba8_)    { cudaFree(d_rgba8_);    d_rgba8_ = nullptr; }
    if (d_eq_bins_)  { cudaFree(d_eq_bins_);  d_eq_bins_ = nullptr; }
    if (d_eq_cdf_)   { cudaFree(d_eq_cdf_);   d_eq_cdf_ = nullptr; }
    if (d_eq_stats_) { cudaFree(d_eq_stats_); d_eq_stats_ = nullptr; }
}

bool Renderer::init(int fb_w, int fb_h) {
    if (!create_program()) return false;
    if (!create_geometry()) return false;

    int prio_lo = 0, prio_hi = 0;
    cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
    cudaStreamCreateWithPriority(&stream_compute_, cudaStreamNonBlocking, prio_lo);
    cudaStreamCreateWithPriority(&stream_display_, cudaStreamNonBlocking, prio_hi);
    for (auto& b : batches_) {
        cudaEventCreate(&b.beg);
        cudaEventCreate(&b.end);
        b.active = false;
    }

    if (!create_hist_resources(fb_w, fb_h)) return false;

    guide_ready_ = guide_.init();
    if (!guide_ready_) guide_.set_enabled(false);

    d_mh_chains_ = buddhabrot::alloc_mh_chains();
    d_ring_      = buddhabrot::alloc_ring();
    d_ring_meta_ = buddhabrot::alloc_ring_meta();
    d_mh_stats_  = buddhabrot::alloc_mh_stats();
    cudaHostAlloc((void**)&h_mh_stats_, 2 * sizeof(unsigned long long),
                  cudaHostAllocDefault);
    cudaHostAlloc((void**)&h_eq_stats_, 8 * sizeof(float), cudaHostAllocDefault);
    if (h_eq_stats_) std::memset(h_eq_stats_, 0, 8 * sizeof(float));
    cudaEventCreateWithFlags(&mh_stats_done_, cudaEventDisableTiming);

    last_frame_time_ = now_seconds();
    return true;
}

void Renderer::shutdown() {
    cudaDeviceSynchronize();
    guide_.shutdown();
    buddhabrot::free_mh_chains(d_mh_chains_); d_mh_chains_ = nullptr;
    buddhabrot::free_ring(d_ring_);           d_ring_ = nullptr;
    buddhabrot::free_ring_meta(d_ring_meta_); d_ring_meta_ = nullptr;
    buddhabrot::free_mh_stats(d_mh_stats_);   d_mh_stats_ = nullptr;
    if (h_mh_stats_) { cudaFreeHost(h_mh_stats_); h_mh_stats_ = nullptr; }
    if (h_eq_stats_) { cudaFreeHost(h_eq_stats_); h_eq_stats_ = nullptr; }
    if (mh_stats_done_) { cudaEventDestroy(mh_stats_done_); mh_stats_done_ = nullptr; }
    destroy_hist_resources();
    destroy_output_fbo();
#if defined(BUDDHABROT_HAS_OPTIX)
    denoiser::shutdown();
#endif
    for (auto& b : batches_) {
        if (b.beg) { cudaEventDestroy(b.beg); b.beg = nullptr; }
        if (b.end) { cudaEventDestroy(b.end); b.end = nullptr; }
    }
    if (stream_compute_) { cudaStreamDestroy(stream_compute_); stream_compute_ = nullptr; }
    if (stream_display_) { cudaStreamDestroy(stream_display_); stream_display_ = nullptr; }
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
    cudaDeviceSynchronize();
    for (auto& b : batches_) b.active = false;
    batch_head_ = batch_tail_ = 0;
    destroy_hist_resources();
    create_hist_resources(fb_w, fb_h);
#if defined(BUDDHABROT_HAS_OPTIX)
    denoiser::resize(fb_w, fb_h);
#endif
}

buddhabrot::SampleParams Renderer::make_sample_params(const App& app, double zoom) const {
    const ViewState& v = app.view();
    buddhabrot::SampleParams sp{};
    sp.d_hist = d_hist_;
    sp.width = hist_w_;
    sp.height = hist_h_;
    sp.center_re = v.center_re;
    sp.center_im = v.center_im;
    sp.scale = v.scale;
    // Reference budgets at home zoom; scaled up with depth. The orbits that
    // cross a microscopic viewport are the long boundary-hugging ones — with
    // a fixed cap of 1000 they get misclassified as interior and discarded,
    // which is what starved deep zoom. sqrt scaling keeps cost sane.
    {
        const double m = std::clamp(std::sqrt(zoom / 100.0), 1.0, 32.0);
        sp.budget_r = (int)(1000.0 * m);
        sp.budget_g = (int)(100.0 * m);
        sp.budget_b = (int)(10.0 * m);
    }
    sp.total_samples = (long long)orbits_this_frame_;
    // splitmix64 over a persistent state: u64-grade decorrelation across the
    // fleet x launch x thread space (review R6); kernels fold in tid.
    {
        uint64_t z = (seed_state_ += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        sp.rng_seed = (uint32_t)((z ^ (z >> 31)) >> 16);
    }
    sp.track_w2 = raw_mode_;
    // Precision ladder: float32 orbits start mis-binning around 1e3..1e4 zoom
    // (z is O(1), pixels are ~1e-7 of it). df64 carries ~2^-47, good to ~1e11.
    sp.use_ds = v.scale < 1e-3;
    sp.stream = stream_compute_;
    if (guide_ready_ && guide_.enabled()) {
        sp.alpha_uniform   = guide_.alpha_uniform();
        sp.alpha_global    = guide_.alpha_global();
        sp.alpha_view      = guide_.alpha_view();
        sp.d_prob_global   = guide_.d_prob_global();
        sp.d_alias_global  = guide_.d_alias_global();
        sp.d_thresh_global = guide_.d_thresh_global();
        sp.d_prob_view     = guide_.d_prob_view();
        sp.d_alias_view    = guide_.d_alias_view();
        sp.d_thresh_view   = guide_.d_thresh_view();
        sp.d_cell_slot     = guide_.d_cell_slot();
        sp.d_prob_sub      = guide_.d_prob_sub();
        sp.d_alias_sub     = guide_.d_alias_sub();
        sp.d_thresh_sub    = guide_.d_thresh_sub();
        sp.d_sub_counts    = guide_.d_sub_counts();
        sp.d_imap_global   = guide_.d_imap_global();
        sp.d_imap_view     = guide_.d_imap_view();
        if (zoom > 1.5) {
            sp.d_ring      = d_ring_;
            sp.d_ring_meta = d_ring_meta_;
            sp.d_mh_stats  = d_mh_stats_;
        }
    }
    return sp;
}

void Renderer::pump_mh_stats(double zoom) {
    // Non-blocking b-estimate refresh: sum(strict_hits*w)/sum(w) from the
    // unbiased mixture stream, read back every ~15 frames.
    if (mh_stats_pending_) {
        if (cudaEventQuery(mh_stats_done_) == cudaSuccess) {
#if defined(BUDDHABROT_DEBUG_STATS)
            std::fprintf(stderr, "[mh-stats] hw=%llu w=%llu epoch=%u/%u\n",
                         (unsigned long long)h_mh_stats_[0],
                         (unsigned long long)h_mh_stats_[1],
                         mh_stats_epoch_, view_epoch_);
#endif
            // b window: needs a sane weight volume (~64k proposal-equivalents)
            // and at least a handful of crossings. EMA across windows; the
            // device accumulators are reset each window so b tracks the view.
            const double kS = (double)buddhabrot::kHistScale;
            if (mh_stats_epoch_ == view_epoch_ &&
                (double)h_mh_stats_[1] > kS * 65536.0 &&
                (double)h_mh_stats_[0] > kS * 8.0) {
                float b_window = (float)((double)h_mh_stats_[0] / (double)h_mh_stats_[1]);
                b_estimate_ = b_estimate_ > 0.0f
                            ? 0.7f * b_estimate_ + 0.3f * b_window
                            : b_window;
                cudaMemsetAsync(d_mh_stats_, 0, 2 * sizeof(unsigned long long),
                                stream_compute_);
            }
            // Overflow guard: rank-based EQ display is invariant under a
            // global halving, so this is visually a no-op — EXCEPT in raw
            // tile mode, where a silent rescale would desynchronise this
            // tile's fixed-point scale from the fleet's (L9). There we refuse
            // loudly instead; budgets are planned to keep ~2^30 of headroom.
            float mx = std::max(h_eq_stats_[0], std::max(h_eq_stats_[1], h_eq_stats_[2]));
            if (mx > 4.0e18f) {
                if (raw_mode_) {
                    std::fprintf(stderr,
                        "[renderer] FATAL: histogram nearing uint64 ceiling in raw "
                        "mode; halving is forbidden (L9). Reduce per-tile budget.\n");
                } else {
                    buddhabrot::halve_hist(d_hist_, hist_w_, hist_h_, stream_compute_);
                }
            }
            mh_stats_pending_ = false;
            mh_stats_cooldown_ = 15;
        }
        return;
    }
    if (zoom <= 1.5) return;
    if (mh_stats_cooldown_-- > 0) return;
    cudaMemcpyAsync(h_mh_stats_, d_mh_stats_, 2 * sizeof(unsigned long long),
                    cudaMemcpyDeviceToHost, stream_compute_);
    cudaMemcpyAsync(h_eq_stats_, d_eq_stats_, 8 * sizeof(float),
                    cudaMemcpyDeviceToHost, stream_compute_);
    cudaEventRecord(mh_stats_done_, stream_compute_);
    mh_stats_epoch_ = view_epoch_;
    mh_stats_pending_ = true;
}

void Renderer::handle_view_change(const App& app) {
    const ViewState& v = app.view();
    const bool view_changed =
        prev_cx_ != v.center_re || prev_cy_ != v.center_im || prev_scale_ != v.scale;
    if (!view_changed) return;

    if (have_display_) {
        // The composite texture holds exactly what the user saw last frame —
        // swap it into the "previous" slot and crossfade from it.
        std::swap(composite_tex_, prev_tex_);
        glBindFramebuffer(GL_FRAMEBUFFER, composite_fbo_);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                               GL_TEXTURE_2D, composite_tex_, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        prev_view_cx_ = displayed_cx_;
        prev_view_cy_ = displayed_cy_;
        prev_view_scale_ = displayed_scale_;
        crossfade_ = 1.0f;
        have_prev_ = true;
    }

    // Zero on the compute stream: ordered after any in-flight batch (stream
    // order), so a stale batch finishes into the old histogram and is then
    // wiped. The display stream may read a partially-zeroed histogram for one
    // frame — invisible, because the crossfade is at 1.0 exactly then.
    buddhabrot::zero_hist(d_hist_, hist_w_, hist_h_, stream_compute_);
    if (guide_ready_) guide_.on_view_change(stream_compute_);
    // Miner state is per-view: new epoch (chains respawn lazily), empty ring,
    // fresh b estimate.
    view_epoch_++;
    cudaMemsetAsync(d_ring_meta_, 0,
                    (buddhabrot::kRingStrata + 1) * sizeof(unsigned int),
                    stream_compute_);
    cudaMemsetAsync(d_mh_stats_, 0, 2 * sizeof(unsigned long long), stream_compute_);
    b_estimate_ = 0.0f;
    mh_share_ = 0.0f;
    total_orbits_ = 0;
    eq_reset_pending_ = true;
    last_view_change_time_ = now_seconds();

    prev_cx_ = v.center_re;
    prev_cy_ = v.center_im;
    prev_scale_ = v.scale;
}

void Renderer::pump_batches(App& app, double zoom, bool synchronous) {
    if (app.view().paused) return;

    auto account = [this](Batch& b, double target_ms) {
        float ms = 0.f;
        cudaEventElapsedTime(&ms, b.beg, b.end);
        if (ms > 0.0f) {
            last_compute_ms_ = ms;
            orbits_per_sec_ = (uint64_t)((double)b.orbits / (ms / 1000.0));
            double sc = std::clamp(target_ms / (double)ms, 0.5, 2.0);
            orbits_this_frame_ = (uint64_t)((double)b.orbits * sc);
            orbits_this_frame_ = std::clamp<uint64_t>(orbits_this_frame_, 1ull << 16, 1ull << 27);
        }
        total_orbits_ += b.orbits;
        b.active = false;
    };

    // One unit of work = a mixture batch plus (at depth, once the b estimate
    // is live) a Metropolis-miner batch taking share f of the orbit budget.
    auto launch_work = [&](Batch& b) {
        if (guide_ready_) guide_.update(stream_compute_, zoom);
        pump_mh_stats(zoom);
        buddhabrot::SampleParams sp = make_sample_params(app, zoom);
        // Raw tile mode forces the miner off: chain deposition is correlated
        // and heavy-tailed, which breaks the Finding-B severed-trace bound
        // (GIGARENDER_PROPOSAL §4.2 v2). Tiled murals need their own treatment.
        const bool mh_ready = b_estimate_ > 0.0f && zoom > 50.0
                           && guide_ready_ && guide_.enabled() && !raw_mode_;
        const double f = mh_ready
            ? std::clamp(0.2 + (zoom - 50.0) * (0.55 / 250.0), 0.2, 0.75)
            : 0.0;
        mh_share_ = (float)f;
        sp.mis_share = (float)f;
        sp.inv_b = (f > 0.0 && b_estimate_ > 0.0f) ? 1.0f / b_estimate_ : 0.0f;
        const long long total = sp.total_samples;
        sp.total_samples = (long long)((1.0 - f) * (double)total);
        cudaEventRecord(b.beg, stream_compute_);
        buddhabrot::launch_sample(sp);
        if (f > 0.0) {
            buddhabrot::MhParams mp{};
            mp.sampler = sp;
            mp.total_steps = total - sp.total_samples;
            mp.epoch = view_epoch_;
            mp.d_chains = d_mh_chains_;
            mp.d_ring = d_ring_;
            mp.d_ring_meta = d_ring_meta_;
            buddhabrot::launch_mh(mp);
        }
        cudaEventRecord(b.end, stream_compute_);
        b.orbits = total;
    };

    if (synchronous) {
        // Headless has no frame deadline — use fat batches so the per-batch
        // sync/launch overhead amortises. Matters most at guided zoom levels
        // where batches otherwise pin at the minimum size (long orbits) and
        // overhead approached half the wall time.
        Batch& b = batches_[0];
        launch_work(b);
        cudaStreamSynchronize(stream_compute_);
        account(b, 40.0);
        batch_head_ = batch_tail_ = 0;
        return;
    }

    // During an interaction burst, keep batches short so a view change wastes
    // at most a few ms of stale accumulation; otherwise aim for ~10 ms
    // batches (well under a 60 Hz frame, decent kernel size).
    const bool interacting = now_seconds() - last_view_change_time_ < 0.15;
    const double target_ms = interacting ? 4.0 : 10.0;

    // Retire finished batches (oldest first), feeding the autotune.
    while (batches_[batch_tail_].active &&
           cudaEventQuery(batches_[batch_tail_].end) == cudaSuccess) {
        account(batches_[batch_tail_], target_ms);
        batch_tail_ = (batch_tail_ + 1) % kBatchSlots;
    }

    // Keep the compute stream fed: with both slots queued (~2 batches deep)
    // the GPU never starves between frames.
    while (!batches_[batch_head_].active) {
        Batch& b = batches_[batch_head_];
        launch_work(b);
        b.active = true;
        batch_head_ = (batch_head_ + 1) % kBatchSlots;
    }
}

void Renderer::run_display_chain(App& app, double zoom, bool fresh_stats) {
    const ViewState& v = app.view();

    const float eq_eff = eq_auto_
        ? (float)std::clamp((zoom - 1.2) / 1.8, 0.0, 1.0)
        : std::clamp(eq_strength_, 0.0f, 1.0f);
    last_eq_strength_ = eq_eff;

    buddhabrot::EqParams ep{};
    ep.d_hist  = d_hist_;
    ep.width   = hist_w_;
    ep.height  = hist_h_;
    ep.d_bins  = d_eq_bins_;
    ep.d_cdf   = d_eq_cdf_;
    ep.d_stats = d_eq_stats_;
    ep.clip_limit = eq_clip_;
    ep.ema_alpha  = fresh_stats ? 1.0f : 0.25f;
    ep.reset      = eq_reset_pending_ || fresh_stats;
    ep.stream     = stream_display_;
    buddhabrot::launch_eq_build(ep);
    eq_reset_pending_ = false;

    // Legacy reference-path behaviour preserved under the EQ blend: zoom
    // exposure rolloff and the shared-max hybrid only matter as eq_eff -> 0.
    const float zoom_exposure = (zoom <= 1.5) ? 1.0f : (float)(1.0 / std::pow(zoom, 0.65));
    float shared_blend = (float)std::clamp((zoom - 2.0) / 8.0, 0.0, 1.0) * (1.0f - eq_eff);

    buddhabrot::TonemapParams tp{};
    tp.d_hist  = d_hist_;
    tp.d_out   = d_tonemap_;
    tp.width   = hist_w_;
    tp.height  = hist_h_;
    tp.d_cdf   = d_eq_cdf_;
    tp.d_stats = d_eq_stats_;
    tp.eq_strength = eq_eff;
    tp.exposure    = v.exposure * zoom_exposure;
    tp.gamma       = v.gamma;
    tp.norm_floor  = 15.0f;
    tp.shared_max_blend = shared_blend;
    tp.stream      = stream_display_;

    // Decide up front whether denoising will engage. If not, take the fused
    // tonemap->RGBA8 path (Phase 6a): one launch + no float4 intermediate
    // vs the two-pass tonemap->float4 then float4->rgba8. The denoise paths
    // need the float4 intermediate as their input, so they stay two-pass.
    const bool optix_will_run =
#if defined(BUDDHABROT_HAS_OPTIX)
        denoise_enabled_ && denoiser::ready();
#else
        false;
#endif
    const bool bilateral_will_run = denoise_enabled_ && !optix_will_run;

    if (!optix_will_run && !bilateral_will_run) {
        buddhabrot::launch_tonemap_to_rgba8(tp, d_rgba8_);
    } else {
        buddhabrot::launch_tonemap_to_float4(tp);

        const float* display_floats = d_tonemap_;
#if defined(BUDDHABROT_HAS_OPTIX)
        if (optix_will_run) {
            if (denoiser::denoise(d_tonemap_, d_denoised_, stream_display_)) {
                display_floats = d_denoised_;
            }
        }
#endif
        // Fallback: if the operator asked for denoising but OptiX is unavailable
        // (no SDK, old driver, or any runtime failure), apply the cheap bilateral
        // pass so the noise floor is still suppressed. Defense-in-depth — no
        // future render should be silently raw when the operator expects denoise.
        if (bilateral_will_run) {
            buddhabrot::launch_bilateral_denoise(d_tonemap_, d_denoised_, d_bilat_tmp_,
                                                 hist_w_, hist_h_, 0.08f,
                                                 stream_display_);
            display_floats = d_denoised_;
        }

        buddhabrot::launch_float4_to_rgba8(display_floats, d_rgba8_, hist_w_, hist_h_,
                                           stream_display_);
    }

    cudaGraphicsResource* res = static_cast<cudaGraphicsResource*>(cuda_pbo_);
    cudaGraphicsMapResources(1, &res, stream_display_);
    void* dev_ptr = nullptr;
    size_t mapped_size = 0;
    cudaGraphicsResourceGetMappedPointer(&dev_ptr, &mapped_size, res);
    cudaMemcpyAsync(dev_ptr, d_rgba8_, (size_t)hist_w_ * hist_h_ * 4,
                    cudaMemcpyDeviceToDevice, stream_display_);
    cudaGraphicsUnmapResources(1, &res, stream_display_);
}

void Renderer::upload_and_draw(App& app, bool composite_to_screen) {
    const ViewState& v = app.view();

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hist_w_, hist_h_,
                    GL_RGBA, GL_UNSIGNED_BYTE, (void*)0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // Reprojection transform: where the current view's UV lands in the
    // previous snapshot's UV space (uv_old = 0.5 + (uv-0.5)*k + offset).
    float k = 1.0f;
    float off_u = 0.0f, off_v = 0.0f;
    float fade = 0.0f;
    if (have_prev_ && crossfade_ > 0.0f && prev_view_scale_ > 0.0) {
        const double aspect = (double)hist_w_ / (double)hist_h_;
        k = (float)(v.scale / prev_view_scale_);
        off_u = (float)((v.center_im - prev_view_cy_) / (2.0 * prev_view_scale_ * aspect));
        off_v = (float)((prev_view_cx_ - v.center_re) / (2.0 * prev_view_scale_));
        fade = crossfade_;
    }

    const bool to_output = (output_fbo_ != 0) && !composite_to_screen;
    if (to_output) {
        glBindFramebuffer(GL_FRAMEBUFFER, output_fbo_);
        glViewport(0, 0, output_w_, output_h_);
    } else {
        glBindFramebuffer(GL_FRAMEBUFFER, composite_fbo_);
        glViewport(0, 0, hist_w_, hist_h_);
    }
    glClearColor(0.f, 0.f, 0.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(program_);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, prev_tex_ ? prev_tex_ : hist_tex_);
    glUniform1i(u_live_, 0);
    glUniform1i(u_prev_, 1);
    glUniform1f(u_fade_, to_output ? 0.0f : fade);
    glUniform1f(u_scale_, k);
    glUniform2f(u_offset_, off_u, off_v);
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    if (!to_output) {
        // Blit the composite to the backbuffer; the composite texture then
        // holds exactly what is on screen, ready to become the crossfade
        // source on the next view change.
        glBindFramebuffer(GL_READ_FRAMEBUFFER, composite_fbo_);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glBlitFramebuffer(0, 0, hist_w_, hist_h_, 0, 0, hist_w_, hist_h_,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        displayed_cx_ = v.center_re;
        displayed_cy_ = v.center_im;
        displayed_scale_ = v.scale;
        have_display_ = true;
    }
}

void Renderer::render_frame(App& app) {
    const double t0 = now_seconds();
    const double dt = std::min(t0 - last_frame_time_, 0.1);
    last_frame_time_ = t0;

    const double zoom = 2.0 / std::max(1e-30, app.view().scale);

    handle_view_change(app);
    pump_batches(app, zoom, /*synchronous=*/false);

    // Display-chain throttling (Phase 6b): during an interaction burst the
    // histogram is being invalidated anyway, so spend the frame budget on
    // compute and let the crossfade cover the gap. Run the display chain at
    // ~half rate during bursts; every frame when settled. Paused views skip
    // it entirely (the histogram isn't changing — the last composite holds).
    const bool interacting = now_seconds() - last_view_change_time_ < 0.15;
    const bool skip_display = app.view().paused || (interacting && (frame_counter_ & 1u));
    if (!skip_display) {
        run_display_chain(app, zoom, /*fresh_stats=*/false);
    }
    upload_and_draw(app, /*composite_to_screen=*/true);
    frame_counter_++;

    // Crossfade decay (~0.35 s time constant).
    if (crossfade_ > 0.0f) {
        crossfade_ *= (float)std::exp(-dt / 0.35);
        if (crossfade_ < 0.02f) { crossfade_ = 0.0f; have_prev_ = false; }
    }

    last_present_ms_ = (now_seconds() - t0) * 1000.0;
    ds_active_ = app.view().scale < 1e-3;
}

void Renderer::run_compute_only(App& app) {
    if (app.view().paused) return;
    const double zoom = 2.0 / std::max(1e-30, app.view().scale);
    handle_view_change(app);
    pump_batches(app, zoom, /*synchronous=*/true);
    ds_active_ = app.view().scale < 1e-3;
}

void Renderer::render_display_only(App& app) {
    const double zoom = 2.0 / std::max(1e-30, app.view().scale);
    run_display_chain(app, zoom, /*fresh_stats=*/true);
    cudaStreamSynchronize(stream_display_);
    upload_and_draw(app, /*composite_to_screen=*/false);
    glFinish();
}

// Raw tile dump: 256-byte header (GIGARENDER_PROPOSAL §7.1 v2) + the uint64
// histogram streamed device->host in chunks. The permanent negative.
bool Renderer::dump_raw(const App& app, const char* path, const RawTileInfo& info) {
    cudaDeviceSynchronize();
    const ViewState& v = app.view();
    const double zoom = 2.0 / std::max(1e-30, v.scale);

    unsigned char header[256];
    std::memset(header, 0, sizeof(header));
    auto put = [&](size_t off, const void* p, size_t n) {
        std::memcpy(header + off, p, n);
    };
    auto put_u32 = [&](size_t off, uint32_t x) { put(off, &x, 4); };
    auto put_u64 = [&](size_t off, uint64_t x) { put(off, &x, 8); };
    auto put_f64 = [&](size_t off, double x)   { put(off, &x, 8); };

    put(0, "BBROT64\0", 8);
    put_u32(8, 1u);                       // version
    put_u32(12, 256u);                    // header_bytes
    put_u32(16, (uint32_t)hist_w_);
    put_u32(20, (uint32_t)hist_h_);
    put_u32(24, (uint32_t)info.tile_col);
    put_u32(28, (uint32_t)info.tile_row);
    put_u32(32, (uint32_t)info.grid_cols);
    put_u32(36, (uint32_t)info.grid_rows);
    put_u32(40, (uint32_t)(info.full_w > 0 ? info.full_w : hist_w_));
    put_u32(44, (uint32_t)(info.full_h > 0 ? info.full_h : hist_h_));
    put_f64(48, v.center_re);
    put_f64(56, v.center_im);
    put_f64(64, v.scale);
    put_f64(72, info.full_cx);
    put_f64(80, info.full_cy);
    put_f64(88, info.full_scale);
    put_u64(96, total_orbits_);
    put_u64(104, (uint64_t)buddhabrot::kHistScale);
    put_u64(112, (uint64_t)buddhabrot::kW2Scale);
    put_u64(120, info.seed64);
    put_u32(128, 0u);                     // halve_exponent: MUST be 0 (L9)
    {
        float lam = guide_.min_uniform();
        put(132, &lam, 4);
    }
    // offset 136..167: mixture snapshot sha256 — zero until the freeze
    // machinery ships (P1); a zero hash means "adaptive mixture, single
    // process, not fleet-safe" and the merge tool warns on it.
    {
        const double m = std::clamp(std::sqrt(zoom / 100.0), 1.0, 32.0);
        put_u32(168, (uint32_t)(1000.0 * m));
        put_u32(172, (uint32_t)(100.0 * m));
        put_u32(176, (uint32_t)(10.0 * m));
    }
    {
        uint32_t flags = 0;
        if (guide_ready_ && guide_.enabled()) flags |= 1u;   // bit0 guided
        // bit1 miner: forced off in raw mode; bit2 deficit: not yet shipped
        put_u32(180, flags);
    }

    FILE* f = std::fopen(path, "wb");
    if (!f) {
        std::fprintf(stderr, "[raw] cannot open %s\n", path);
        return false;
    }
    if (std::fwrite(header, 1, 256, f) != 256) { std::fclose(f); return false; }

    const size_t total_u64 = (size_t)hist_w_ * hist_h_ * 4;
    const size_t chunk_u64 = (size_t)8 * 1024 * 1024;        // 64 MB chunks
    std::vector<unsigned long long> buf(std::min(chunk_u64, total_u64));
    size_t done = 0;
    bool ok = true;
    while (done < total_u64) {
        size_t n = std::min(chunk_u64, total_u64 - done);
        cudaError_t e = cudaMemcpy(buf.data(), d_hist_ + done,
                                   n * sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "[raw] D2H failed: %s\n", cudaGetErrorString(e));
            ok = false;
            break;
        }
        if (std::fwrite(buf.data(), sizeof(unsigned long long), n, f) != n) {
            std::fprintf(stderr, "[raw] short write to %s\n", path);
            ok = false;
            break;
        }
        done += n;
    }
    std::fclose(f);
    if (ok) {
        std::fprintf(stderr, "[raw] wrote %s (%dx%d, %.2f GB, %llu proposals)\n",
                     path, hist_w_, hist_h_,
                     (double)(total_u64 * 8 + 256) / 1e9,
                     (unsigned long long)total_orbits_);
    }
    return ok;
}
