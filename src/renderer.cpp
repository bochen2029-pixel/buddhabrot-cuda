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
uniform usampler2D u_hist;
uniform uvec3 u_max;
uniform float u_exposure;       // unused with this tone-map; kept for ABI
uniform float u_gamma;          // tone-map gamma (default 4.0 — TheCymaera reference)
uniform int   u_palette;        // unused (kept for ABI)
out vec4 fragColor;

// TheCymaera-style per-channel tone-map. exposure boosts t before gamma so
// the user can compensate for extreme max-to-typical ratios (which happen at
// high orbit counts where hot pixels saturate the per-channel max).
const float NORMALIZATION_FLOOR = 15.0;

void main() {
    uvec4 raw_u = texture(u_hist, v_uv);
    vec3  raw   = vec3(raw_u.rgb);
    vec3 m = max(vec3(u_max), vec3(NORMALIZATION_FLOOR));
    vec3 t = clamp((raw / m) * u_exposure, vec3(0.0), vec3(1.0));
    vec3 toned = vec3(1.0) - pow(vec3(1.0) - t, vec3(u_gamma));
    fragColor = vec4(toned, 1.0);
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
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32UI, w, h, 0,
                 GL_RGBA_INTEGER, GL_UNSIGNED_INT, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);

    // GL pixel-unpack buffer for CUDA↔GL transfers.
    glGenBuffers(1, &hist_pbo_);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBufferData(GL_PIXEL_UNPACK_BUFFER,
                 (GLsizeiptr)w * h * 4 * sizeof(unsigned int),
                 nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // Register the PBO with CUDA. We'll map per-frame for write-discard semantics.
    cudaGraphicsResource* res = nullptr;
    cudaError_t e = cudaGraphicsGLRegisterBuffer(&res, hist_pbo_,
                                                 cudaGraphicsRegisterFlagsNone);
    if (e != cudaSuccess) {
        std::fprintf(stderr, "cudaGraphicsGLRegisterBuffer: %s\n", cudaGetErrorString(e));
        return false;
    }
    cuda_pbo_ = res;

    // Allocate the persistent histogram in device memory (the PBO is the bridge for display).
    d_hist_ = static_cast<void*>(buddhabrot::alloc_hist(w, h));

    // Allocate MH chains.
    chain_count_ = 1 << 16;  // 65 536 chains
    d_chains_ = buddhabrot::alloc_chains(chain_count_);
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

    // Zoom level: 1.0 = default view (viewYSpan=4 → scale=2). At zoom>2 the
    // uniform-disk kernel wastes most orbits on c-values that miss the viewport;
    // mix in MH proportionally. At zoom=1 keep pure uniform — that's what
    // matches the reference and looks great.
    const double default_scale = 2.0;
    const double zoom = default_scale / std::max(1e-12, v.scale);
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
    // PBO copy + tex upload + reduce-max + tone-map quad. Mirrors the second
    // half of render_frame() but doesn't run any kernel.
    auto t0 = std::chrono::high_resolution_clock::now();

    cudaGraphicsResource* res = static_cast<cudaGraphicsResource*>(cuda_pbo_);
    cudaGraphicsMapResources(1, &res, 0);
    void* dev_ptr = nullptr;
    size_t mapped_size = 0;
    cudaGraphicsResourceGetMappedPointer(&dev_ptr, &mapped_size, res);
    cudaMemcpy(dev_ptr, d_hist_,
               (size_t)hist_w_ * hist_h_ * 4 * sizeof(unsigned int),
               cudaMemcpyDeviceToDevice);
    cudaGraphicsUnmapResources(1, &res, 0);

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hist_w_, hist_h_,
                    GL_RGBA_INTEGER, GL_UNSIGNED_INT, (void*)0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    static unsigned int* d_max = nullptr;
    if (!d_max) cudaMalloc(&d_max, sizeof(unsigned int) * 3);
    buddhabrot::reduce_max(static_cast<unsigned int*>(d_hist_), hist_w_, hist_h_, d_max);
    unsigned int h_max[3] = {1u, 1u, 1u};
    cudaMemcpy(h_max, d_max, sizeof(h_max), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 3; ++i) h_max[i] = std::max(h_max[i], 1u);
    last_max_[0] = (float)h_max[0];
    last_max_[1] = (float)h_max[1];
    last_max_[2] = (float)h_max[2];
    std::fprintf(stderr, "[display_only] R_max=%u G_max=%u B_max=%u\n",
                 h_max[0], h_max[1], h_max[2]);

    // Debug: dump a few pixel values from the histogram.
    {
        const int sample_pixels[] = {
            (hist_h_/2) * hist_w_ + (hist_w_/2),   // image centre
            (hist_h_/4) * hist_w_ + (hist_w_/2),   // upper-middle
            (hist_h_/2) * hist_w_ + (hist_w_/4),   // left-middle
            10 * hist_w_ + 10,                     // top-left corner
        };
        for (int s = 0; s < 4; ++s) {
            unsigned int vals[4] = {0,0,0,0};
            cudaMemcpy(vals, ((unsigned int*)d_hist_) + sample_pixels[s] * 4,
                       sizeof(vals), cudaMemcpyDeviceToHost);
            std::fprintf(stderr, "  pixel[%d] R=%u G=%u B=%u A=%u\n",
                         sample_pixels[s], vals[0], vals[1], vals[2], vals[3]);
        }
    }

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
    // Zoom-aware auto-exposure: MH at zoom delivers many more hits per pixel
    // than uniform sampling at zoom=1, so the exposure that looks right at
    // zoom=1 over-saturates at deep zoom. Scale exposure ∝ 1/sqrt(zoom)
    // beyond zoom=2× so perceived brightness stays roughly stable.
    {
        const double default_scale = 2.0;
        const double zoom = default_scale / std::max(1e-12, app.view().scale);
        // 1 / zoom^0.65 — empirically the curve that holds zoom=10/30/100
        // perceived brightness near the zoom=1 baseline.
        const float  zoom_exposure_scale = (zoom <= 1.5) ? 1.0f
                                          : (float)(1.0 / std::pow(zoom, 0.65));
        const float  effective_exposure = app.view().exposure * zoom_exposure_scale;

        if (u_max_ >= 0)        glUniform3ui(u_max_, h_max[0], h_max[1], h_max[2]);
        if (u_exposure_ >= 0)   glUniform1f(u_exposure_, effective_exposure);
        if (u_gamma_ >= 0)      glUniform1f(u_gamma_, app.view().gamma);
        if (u_nebulabrot_ >= 0) glUniform1i(u_nebulabrot_, app.view().palette);
        if (u_norm_floor_ >= 0) glUniform1f(u_norm_floor_, 15.0f);
    }

    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
    if (output_fbo_) glBindFramebuffer(GL_FRAMEBUFFER, 0);

    auto t1 = std::chrono::high_resolution_clock::now();
    last_present_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void Renderer::render_frame(App& app) {
    auto t0 = std::chrono::high_resolution_clock::now();

    // 1. Map the PBO to CUDA → kernel writes histogram → unmap.
    cudaGraphicsResource* res = static_cast<cudaGraphicsResource*>(cuda_pbo_);

    if (!app.view().paused) {
        cudaGraphicsMapResources(1, &res, 0);
        void* dev_ptr = nullptr;
        size_t mapped_size = 0;
        cudaGraphicsResourceGetMappedPointer(&dev_ptr, &mapped_size, res);
        // Strategy: kernel writes into d_hist_ (persists across frames), then we
        // copy d_hist_ → mapped PBO for upload to the display texture.
        launch_buddhabrot(app, d_hist_);
        cudaMemcpy(dev_ptr, d_hist_,
                   (size_t)hist_w_ * hist_h_ * 4 * sizeof(unsigned int),
                   cudaMemcpyDeviceToDevice);
        cudaGraphicsUnmapResources(1, &res, 0);
    } else {
        cudaGraphicsMapResources(1, &res, 0);
        void* dev_ptr = nullptr;
        size_t mapped_size = 0;
        cudaGraphicsResourceGetMappedPointer(&dev_ptr, &mapped_size, res);
        cudaMemcpy(dev_ptr, d_hist_,
                   (size_t)hist_w_ * hist_h_ * 4 * sizeof(unsigned int),
                   cudaMemcpyDeviceToDevice);
        cudaGraphicsUnmapResources(1, &res, 0);
    }

    // 2. Upload PBO → integer texture.
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, hist_pbo_);
    glBindTexture(GL_TEXTURE_2D, hist_tex_);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hist_w_, hist_h_,
                    GL_RGBA_INTEGER, GL_UNSIGNED_INT, (void*)0);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    // 3. Reduce-max for tone mapping. uint values; uniform takes uvec3.
    static unsigned int* d_max = nullptr;
    if (!d_max) cudaMalloc(&d_max, sizeof(unsigned int) * 3);
    buddhabrot::reduce_max(static_cast<unsigned int*>(d_hist_), hist_w_, hist_h_, d_max);
    unsigned int h_max[3] = {1u, 1u, 1u};
    cudaMemcpy(h_max, d_max, sizeof(h_max), cudaMemcpyDeviceToHost);
    for (int i = 0; i < 3; ++i) h_max[i] = std::max(h_max[i], 1u);
    last_max_[0] = (float)h_max[0];
    last_max_[1] = (float)h_max[1];
    last_max_[2] = (float)h_max[2];
    if ((app.frame_index() & 63) == 0) {
        std::fprintf(stderr, "[max f=%llu] R=%u G=%u B=%u orbits=%lluM\n",
                     (unsigned long long)app.frame_index(),
                     h_max[0], h_max[1], h_max[2],
                     (unsigned long long)(total_orbits_ / 1'000'000));
    }


    // 4. Draw fullscreen quad with tone-map shader.
    // Bind output FBO if one is configured (headless mode); otherwise default backbuffer.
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
    // Zoom-aware auto-exposure: MH at zoom delivers many more hits per pixel
    // than uniform sampling at zoom=1, so the exposure that looks right at
    // zoom=1 over-saturates at deep zoom. Scale exposure ∝ 1/sqrt(zoom)
    // beyond zoom=2× so perceived brightness stays roughly stable.
    {
        const double default_scale = 2.0;
        const double zoom = default_scale / std::max(1e-12, app.view().scale);
        // 1 / zoom^0.65 — empirically the curve that holds zoom=10/30/100
        // perceived brightness near the zoom=1 baseline.
        const float  zoom_exposure_scale = (zoom <= 1.5) ? 1.0f
                                          : (float)(1.0 / std::pow(zoom, 0.65));
        const float  effective_exposure = app.view().exposure * zoom_exposure_scale;

        if (u_max_ >= 0)        glUniform3ui(u_max_, h_max[0], h_max[1], h_max[2]);
        if (u_exposure_ >= 0)   glUniform1f(u_exposure_, effective_exposure);
        if (u_gamma_ >= 0)      glUniform1f(u_gamma_, app.view().gamma);
        if (u_nebulabrot_ >= 0) glUniform1i(u_nebulabrot_, app.view().palette);
        if (u_norm_floor_ >= 0) glUniform1f(u_norm_floor_, 15.0f);
    }

    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glBindVertexArray(0);
    if (output_fbo_) glBindFramebuffer(GL_FRAMEBUFFER, 0);

    auto t1 = std::chrono::high_resolution_clock::now();
    last_present_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count() - last_compute_ms_;
}
