// OptiX AI denoiser wrapper. NVIDIA OptiX 7+ uses runtime dispatch through a
// function table; we don't link against optix.lib directly — we load the
// driver at startup via optixInit() (provided by optix_stubs.h).

#include "denoiser.cuh"

#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_denoiser_tiling.h>

#include <cstdio>
#include <cstring>
#include <string>

namespace {

OptixDeviceContext g_ctx       = nullptr;
OptixDenoiser      g_denoiser  = nullptr;
CUstream           g_stream    = 0;

CUdeviceptr        g_state     = 0;
CUdeviceptr        g_scratch   = 0;
size_t             g_state_size   = 0;
size_t             g_scratch_size = 0;

int                g_w = 0, g_h = 0;
bool               g_ready = false;
std::string        g_last_err;

void log_cb(unsigned int level, const char* tag, const char* msg, void*) {
    if (level <= 2) {
        std::fprintf(stderr, "[optix %u %s] %s\n", level, tag ? tag : "?", msg ? msg : "");
        if (level <= 2) g_last_err = std::string(tag ? tag : "?") + ": " + (msg ? msg : "");
    }
}

#define ORET(call, msg) do {                                            \
    OptixResult _r = (call);                                            \
    if (_r != OPTIX_SUCCESS) {                                          \
        char buf[256];                                                  \
        std::snprintf(buf, sizeof(buf), "%s (OptixResult %d)", msg, (int)_r); \
        g_last_err = buf;                                               \
        std::fprintf(stderr, "[denoiser] %s\n", buf);                   \
        return false;                                                   \
    }                                                                   \
} while (0)

#define CRET(call, msg) do {                                            \
    cudaError_t _e = (call);                                            \
    if (_e != cudaSuccess) {                                            \
        char buf[256];                                                  \
        std::snprintf(buf, sizeof(buf), "%s: %s", msg, cudaGetErrorString(_e)); \
        g_last_err = buf;                                               \
        std::fprintf(stderr, "[denoiser] %s\n", buf);                   \
        return false;                                                   \
    }                                                                   \
} while (0)

bool create_denoiser_for_size(int w, int h) {
    if (!g_ctx) return false;

    if (g_denoiser) {
        optixDenoiserDestroy(g_denoiser);
        g_denoiser = nullptr;
    }
    if (g_state)   { cudaFree(reinterpret_cast<void*>(g_state));   g_state   = 0; }
    if (g_scratch) { cudaFree(reinterpret_cast<void*>(g_scratch)); g_scratch = 0; }

    OptixDenoiserOptions options = {};
    options.guideAlbedo  = 0;
    options.guideNormal  = 0;
    options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;

    ORET(optixDenoiserCreate(g_ctx, OPTIX_DENOISER_MODEL_KIND_HDR, &options, &g_denoiser),
         "optixDenoiserCreate failed");

    OptixDenoiserSizes sizes;
    ORET(optixDenoiserComputeMemoryResources(g_denoiser, w, h, &sizes),
         "optixDenoiserComputeMemoryResources failed");

    g_state_size   = sizes.stateSizeInBytes;
    g_scratch_size = sizes.withoutOverlapScratchSizeInBytes;
    CRET(cudaMalloc(reinterpret_cast<void**>(&g_state),   g_state_size),   "alloc state");
    CRET(cudaMalloc(reinterpret_cast<void**>(&g_scratch), g_scratch_size), "alloc scratch");

    ORET(optixDenoiserSetup(g_denoiser, g_stream, w, h,
                            g_state, g_state_size,
                            g_scratch, g_scratch_size),
         "optixDenoiserSetup failed");

    g_w = w;
    g_h = h;
    g_ready = true;
    return true;
}

}  // namespace

namespace denoiser {

bool init(int width, int height) {
    if (g_ready && width == g_w && height == g_h) return true;

    if (!g_ctx) {
        ORET(optixInit(), "optixInit failed (NVIDIA driver too old or OptiX missing)");
        OptixDeviceContextOptions opts = {};
        opts.logCallbackFunction = &log_cb;
        opts.logCallbackLevel    = 4;
        ORET(optixDeviceContextCreate(0 /* current CUDA context */, &opts, &g_ctx),
             "optixDeviceContextCreate failed");
    }
    g_stream = 0;  // default CUDA stream

    return create_denoiser_for_size(width, height);
}

void resize(int width, int height) {
    if (!g_ready) { init(width, height); return; }
    if (width == g_w && height == g_h) return;
    create_denoiser_for_size(width, height);
}

bool denoise(const void* d_input, void* d_output, cudaStream_t stream) {
    if (!g_ready) return false;

    OptixImage2D in = {};
    in.data              = (CUdeviceptr)d_input;
    in.width             = g_w;
    in.height            = g_h;
    in.pixelStrideInBytes = sizeof(float) * 4;
    in.rowStrideInBytes  = sizeof(float) * 4 * g_w;
    in.format            = OPTIX_PIXEL_FORMAT_FLOAT4;

    OptixImage2D out = in;
    out.data = (CUdeviceptr)d_output;

    OptixDenoiserLayer layer = {};
    layer.input  = in;
    layer.output = out;

    OptixDenoiserGuideLayer guide = {};

    OptixDenoiserParams params = {};
    params.temporalModeUsePreviousLayers = 0;
    params.blendFactor   = 0.0f;
    params.hdrIntensity  = 0;
    params.hdrAverageColor = 0;

    // Async on the caller's stream — the old per-frame cudaDeviceSynchronize
    // here serialised the whole pipeline (and on the legacy default stream it
    // stalled every other stream too). Stream ordering is all that's needed:
    // the RGBA8 pack that consumes the output is enqueued on the same stream.
    ORET(optixDenoiserInvoke(g_denoiser, (CUstream)stream, &params,
                             g_state, g_state_size,
                             &guide,
                             &layer, 1u,
                             0u, 0u,                     // input offset x/y
                             g_scratch, g_scratch_size),
         "optixDenoiserInvoke failed");
    return true;
}

void shutdown() {
    if (g_state)   { cudaFree(reinterpret_cast<void*>(g_state));   g_state   = 0; }
    if (g_scratch) { cudaFree(reinterpret_cast<void*>(g_scratch)); g_scratch = 0; }
    if (g_denoiser) { optixDenoiserDestroy(g_denoiser); g_denoiser = nullptr; }
    if (g_ctx)      { optixDeviceContextDestroy(g_ctx); g_ctx = nullptr; }
    g_ready = false;
}

bool ready() { return g_ready; }
const char* last_error() { return g_last_err.c_str(); }

}  // namespace denoiser
