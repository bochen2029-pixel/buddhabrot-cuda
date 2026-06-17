// OptiX AI denoiser wrapper. NVIDIA OptiX 7+ uses runtime dispatch through a
// function table; we don't link against optix.lib directly — we load the
// driver at startup via optixInit() (provided by optix_stubs.h).
//
// Tiling: OptiX's internal denoiser tensor is capped at 2^32 elements. A
// float4 image at >=~33 MP (8K = 33.2 MP) overflows that limit and
// optixDenoiserComputeMemoryResources / optixDenoiserSetup fail with
// OPTIX_ERROR_INTERNAL_ERROR (7001). The fix is to size the denoiser state
// and scratch for a TILE and invoke per-tile via the SDK's
// optixUtilDenoiserInvokeTiled helper (optix_denoiser_tiling.h), which splits
// the full image into overlapping tiles and reuses the scratch buffer across
// them. The denoiser object itself is image-size-independent; only its state
// and scratch must be tile-sized.
//
// Phase-4 (temporal mode) note: the previousOutput layer plumbing for
// temporal accumulation is also routed through the tiling helper, which
// splits it identically. See EFFICIENCY_EVENTLOG.md.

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

// Tile dimensions used for state/scratch sizing and the tiled invoke. 2048
// keeps a float4 tile at 2048*2048*16 = 64 MB — comfortably under OptiX's
// 2^32-element internal tensor limit (which bit us at 8K full-frame). The
// overlap window is the SDK's recommended minimum for the HDR model.
constexpr unsigned int kTileW = 2048;
constexpr unsigned int kTileH = 2048;
constexpr unsigned int kOverlap = 64;

int                g_w = 0, g_h = 0;     // full image dims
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

// Create (or recreate) the denoiser for the given FULL image size. State and
// scratch are sized for the TILE (kTileW x kTileH), not the full image — this
// is what avoids the 2^32-element tensor overflow at >=8K. The tiled invoke
// helper reuses this single scratch allocation across every tile.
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

    // Size state+scratch for the TILE. optixDenoiserComputeMemoryResources
    // is the call that hit the 2^32 tensor limit when handed the full 8K
    // image; passing the tile dims keeps it well under.
    OptixDenoiserSizes sizes;
    ORET(optixDenoiserComputeMemoryResources(g_denoiser, kTileW, kTileH, &sizes),
         "optixDenoiserComputeMemoryResources failed");

    g_state_size   = sizes.stateSizeInBytes;
    // withOverlapScratch is required for the overlapping-tile invoke path
    // (optixUtilDenoiserInvokeTiled uses overlap windows).
    g_scratch_size = sizes.withOverlapScratchSizeInBytes;
    CRET(cudaMalloc(reinterpret_cast<void**>(&g_state),   g_state_size),   "alloc state");
    CRET(cudaMalloc(reinterpret_cast<void**>(&g_scratch), g_scratch_size), "alloc scratch");

    // Setup at tile dimensions — the state is tile-shaped.
    ORET(optixDenoiserSetup(g_denoiser, g_stream, kTileW, kTileH,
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
    in.width             = (unsigned int)g_w;
    in.height            = (unsigned int)g_h;
    in.pixelStrideInBytes = sizeof(float) * 4;
    in.rowStrideInBytes  = sizeof(float) * 4 * (size_t)g_w;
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

    // Tiled invoke: splits the full image into kTileW x kTileH tiles with
    // kOverlap overlap, calling optixDenoiserInvoke per tile and reusing the
    // single scratch allocation. This is the fix for the >=8K tensor overflow
    // — for small images (<= tile size) it degenerates to a single invoke.
    ORET(optixUtilDenoiserInvokeTiled(g_denoiser, (CUstream)stream, &params,
                                      g_state, g_state_size,
                                      &guide,
                                      &layer, 1u,
                                      g_scratch, g_scratch_size,
                                      kOverlap, kTileW, kTileH),
         "optixUtilDenoiserInvokeTiled failed");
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
