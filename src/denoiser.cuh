#pragma once
// OptiX AI denoiser wrapper. Single-frame, HDR (FLOAT4) input/output, no
// albedo/normal/flow guides, no temporal carry-over, no tiling. The minimum
// viable wrapper for "feed me a noisy float4 image, return a denoised one".
//
// Lifecycle: init() once, denoise() per frame, shutdown() at exit.

#include <cstdint>

namespace denoiser {

// Initialise OptiX, create denoiser for the given image dimensions.
// Returns false on failure (no OptiX driver, GPU lacks tensor cores, etc.).
bool init(int width, int height);

// Denoise an HDR float4 RGBA image in place. Both input and output point at
// device-side cudaMalloc buffers of `width*height*sizeof(float4)` bytes.
// `width`/`height` must equal what was passed to init() (or call resize()).
bool denoise(const void* d_input_float4, void* d_output_float4);

void resize(int width, int height);

void shutdown();

bool ready();
const char* last_error();

}  // namespace denoiser
