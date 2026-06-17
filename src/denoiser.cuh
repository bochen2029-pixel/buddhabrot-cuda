#pragma once
// OptiX AI denoiser wrapper. HDR (FLOAT4) input/output, no albedo/normal/flow
// guides. Tiled invocation: the full image is split into 2048^2 overlapping
// tiles and denoised one tile at a time reusing a single scratch buffer.
// This is what makes the denoiser work at >=8K (33 MP) — OptiX's internal
// tensor is capped at 2^32 elements, which the previous single-shot invoke
// overflowed, silently disabling the denoiser on every large render. For
// images <= tile size the tiled path degenerates to a single invoke.
//
// Lifecycle: init() once, denoise() per frame, shutdown() at exit.

#include <cstdint>
#include <cuda_runtime.h>

namespace denoiser {

// Initialise OptiX, create denoiser for the given image dimensions.
// Returns false on failure (no OptiX driver, GPU lacks tensor cores, etc.).
bool init(int width, int height);

// Denoise an HDR float4 RGBA image. Both input and output point at device-
// side cudaMalloc buffers of `width*height*sizeof(float4)` bytes. Fully
// async on `stream` — callers relying on completion must sync the stream.
// `width`/`height` must equal what was passed to init() (or call resize()).
bool denoise(const void* d_input_float4, void* d_output_float4, cudaStream_t stream);

void resize(int width, int height);

void shutdown();

bool ready();
const char* last_error();

}  // namespace denoiser
