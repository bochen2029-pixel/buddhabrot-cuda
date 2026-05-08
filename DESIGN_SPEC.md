# Buddhabrot CUDA — Design Specification

**Project:** Real-time Buddhabrot fractal renderer for Windows + RTX 40/50-series GPUs.
**Target hardware:** RTX 4070 Ti SUPER baseline; works on any compute_89+ Ada/Blackwell.
**Repository target:** `C:\Buddhabrot_CUDA\`

---

## Foreword

The Buddhabrot is the *inverse* of the Mandelbrot. Where the Mandelbrot colours each pixel by the escape time of `z = z² + c` starting at `z₀ = 0` for that pixel's `c`, the Buddhabrot accumulates a histogram across all pixels visited by the orbit of every escaping `c`. The result is a ghostly figure-of-the-Buddha that emerges from probability density.

This artifact renders the Buddhabrot in real time on the GPU, with mouse-wheel zoom and drag-pan, accumulating samples continuously. The sharper the image, the longer the user has watched. This is the artifact's defining property: **the flywheel** — samples integrate forever, image converges asymptotically, never finishes.

The companion to this discipline is unbounded zoom: the user can drill into any region and the renderer adapts, within precision limits, without bogging down.

---

## Part 1: Goals and Non-Goals

### 1.1 Goals (Phase 1)

1. **Real-time interactive Buddhabrot** at 1080p+ on an RTX 4070 Ti SUPER, ≥ 60 fps display, with sample accumulation that fills the histogram visibly within 1–10 s of holding still.
2. **Smooth mouse-wheel zoom** anchored to cursor position, with histogram invalidation handled gracefully (the previous histogram crossfades or rebuilds quickly under Metropolis-Hastings importance sampling).
3. **Drag-pan** at any zoom.
4. **CUDA-only compute path**, no Vulkan, no DX12, no WebGPU.
5. **Native Windows app** — single `.exe` (with required runtime DLLs in same folder), no browser layer, no Tauri.
6. **C++ + CUDA** primary stack; CMake build system; MSVC toolchain.
7. **Performance ceiling targeting ≥ 30 M orbits/sec** on the baseline GPU at uniform sampling, ≥ 100 M effective via Metropolis-Hastings at zoom.
8. **Nebulabrot RGB**: three histograms at three escape budgets (e.g., 50 / 500 / 5000) → R, G, B channels.
9. **ImGui overlay**: live stats (fps, samples/sec, current zoom, escape budgets, pause/resume).

### 1.2 Non-Goals (Phase 1)

- Cross-platform (macOS/Linux). Windows-only.
- Non-CUDA compute paths.
- Arbitrary-precision deep zoom (> 10⁶× zoom). Defer to Phase 2 with perturbation theory if pursued.
- Recording / replay / animation export.
- Multi-GPU.
- AI denoising (OIDN/OptiX) — defer to Phase 2 if early-frame noise is unacceptable; baseline brute-force convergence is fast enough on this hardware.
- Sound, networking, persistence.

---

## Part 2: Architecture

### 2.1 Stack

```
Window + input:   GLFW 3.4
GL loader:        GLAD (generated, single-header)
Display:          OpenGL 4.6 core profile
GPU compute:      CUDA 13.1, compute_89 (Ada) + compute_90 (Blackwell)
Host language:    C++20 (MSVC 14.43+)
Build:            CMake 3.27+ (bundled with VS2022)
UI overlay:       Dear ImGui (docking branch, GLFW + OpenGL3 backend)
Math:             Native float (32-bit) for ≤ 10⁶× zoom; double for ≤ 10¹⁴× (Phase 2 if pursued)
```

CUDA-OpenGL interop: the histogram lives in a CUDA-allocated buffer that is also bound as an OpenGL texture via `cudaGraphicsGLRegisterImage`. The compute kernel writes into the buffer; the display fragment shader samples the texture. Zero-copy round-trip.

### 2.2 Pipeline (per-frame)

```
1. POLL INPUT
   - Mouse wheel  → adjust zoom level around cursor
   - Mouse drag   → pan center
   - Keys         → reset, pause, toggle nebulabrot, etc.
   - On view change: invalidate / rebuild histogram (with crossfade).

2. COMPUTE (CUDA)
   Two-pass Buddhabrot kernel:
     Pass A — escape test
       For each c in the per-frame sample budget:
         iterate z = z² + c with budget B_max, max 10K iterations
         record (escape_iter, did_visit_viewport_ever)
         discard non-escapers and non-visitors
     Pass B — replay & write hits
       For each surviving c:
         re-iterate, this time atomicAdd into the RGB histogram
         R channel uses budget B_R = 50
         G channel uses budget B_G = 500
         B channel uses budget B_B = 5000
   Plus Metropolis-Hastings sample generation:
     Each thread maintains a c-chain
     Mutate by perturbation, accept by viewport-hit ratio (Galloway 2007)

3. DISPLAY (OpenGL)
   Fullscreen-quad fragment shader:
     - sample histogram texture (R,G,B floats)
     - normalize: divide by per-channel running max (or use log-pow tone-map)
     - apply colormap: log(1 + density) * gamma
     - write to backbuffer

4. UI (ImGui)
   - fps, samples/sec, current view, controls overlay

5. SWAP
```

### 2.3 Key data structures

- **Histogram**: `float4` per pixel, `width × height` array in CUDA global memory. Channels: R, G, B, sample count for normalisation.
- **MH state**: `float2 c_current; float energy_current;` per thread (small, sits in registers/L1).
- **Sample queue** (optional Phase 1+): a ring buffer of c values for two-pass split. Phase 1 may run both passes in the same kernel launch with per-thread orbits; queue split is a Phase 1.5 optimisation if needed.

### 2.4 Tone mapping

Buddhabrot density spans many orders of magnitude. Standard approach:

```glsl
vec3 raw = texture(histogram, uv).rgb;
vec3 norm = raw / max_per_channel;          // [0, 1]
vec3 toned = pow(log(1.0 + norm * exposure) / log(1.0 + exposure), vec3(gamma));
fragColor = vec4(toned, 1.0);
```

`max_per_channel` is updated each frame from a parallel reduction over the histogram (or rolling estimate).

---

## Part 3: Algorithm Details

### 3.1 Core Buddhabrot iteration (per c)

```c
inline __device__ int orbit_escape_time(float cx, float cy, int budget) {
    float zx = 0.f, zy = 0.f;
    for (int i = 0; i < budget; ++i) {
        float zx2 = zx*zx, zy2 = zy*zy;
        if (zx2 + zy2 > 4.0f) return i;     // escaped
        float zx_new = zx2 - zy2 + cx;
        zy = 2.f * zx * zy + cy;
        zx = zx_new;
    }
    return -1;  // bounded (interior)
}
```

For Buddhabrot, only escapers contribute. After determining escape, replay and record.

### 3.2 Cardioid + period-2 bulb early-out

```c
inline __device__ bool in_main_cardioid_or_bulb(float cx, float cy) {
    float xm = cx - 0.25f;
    float q  = xm*xm + cy*cy;
    if (q * (q + xm) <= 0.25f * cy*cy) return true;     // main cardioid
    float xp1 = cx + 1.0f;
    if (xp1*xp1 + cy*cy <= 0.0625f) return true;        // period-2 bulb
    return false;
}
```

These trivially-bounded points contribute nothing; skipping them saves substantial work (~30 % of uniform samples land in these regions).

### 3.3 Metropolis-Hastings sampling (Galloway 2007)

For zoom-friendly importance sampling.

```text
state per thread: c_current, hits_current
  c_current  = some seeded boundary point
  hits_current = count of orbit hits inside current viewport

per step:
  c_proposal = c_current + small_normal_perturbation()    // small or large mutation
  hits_proposal = compute_orbit_hits_in_viewport(c_proposal)
  α = hits_proposal / max(1, hits_current)                 // acceptance ratio
  if random() < α:
      c_current = c_proposal
      hits_current = hits_proposal
  // either way, accumulate the orbit's hits in the histogram (the orbit was traced anyway)
```

Pure MH undersamples some structure; the standard fix is **mutation mixing** — most steps small (~ε zoom_radius), a fraction large (uniform redraw). 90/10 small/large is the textbook ratio (Veach & Guibas, then Galloway).

Result: at zoom 10⁴×, MH delivers usable images in seconds, where uniform sampling would require ~10⁴× more time.

### 3.4 Sample budget control

Per-frame autotune: target 12–14 ms compute time, leaving ~2–4 ms for present + ImGui. Adjust orbits-per-frame each frame based on measured GPU time:

```text
if frame_compute_ms < 10: orbits *= 1.2
if frame_compute_ms > 14: orbits *= 0.85
clamp orbits to [50K, 50M]
```

### 3.5 View invalidation policy

On zoom or pan past a threshold:
1. Save current histogram → `prev_histogram`.
2. Clear `live_histogram`.
3. Reset MH chains (they were optimising for the old viewport).
4. For ~1 s after change, present `lerp(prev_resampled, live, t)` so the user doesn't see a black frame.
5. After 1 s, present `live` only.

`prev_resampled` requires sampling the old histogram with the new viewport's transform — equivalent to a 2-D bilinear texture lookup, cheap.

---

## Part 4: Project Layout

```
C:\Buddhabrot_CUDA\
├── CLAUDE.md                  # operating contract for autonomous build sessions
├── DESIGN_SPEC.md             # this file
├── README.md                  # user-facing controls + run instructions
├── CMakeLists.txt             # build configuration
├── BUILD_LOG.md               # appended each build session
├── src/
│   ├── main.cpp               # GLFW window + main loop + input
│   ├── app.h / app.cpp        # app state (view, settings)
│   ├── renderer.h / .cpp      # CUDA/GL interop, kernel launches, GL setup
│   ├── buddhabrot.cu          # CUDA kernels (escape, hit, MH)
│   ├── buddhabrot.cuh         # kernel declarations + host-callable wrappers
│   ├── ui.h / ui.cpp          # ImGui overlay
│   └── shaders/
│       ├── fullscreen.vert    # pass-through vertex shader
│       └── tonemap.frag       # log/gamma tone-map fragment shader
├── third_party/               # FetchContent-managed via CMake
│   ├── glfw/
│   ├── glad/
│   └── imgui/
└── build/                     # CMake build dir (ignored)
```

---

## Part 5: Controls

- **Mouse wheel**: zoom in / out, anchored to cursor position (smooth multiplicative).
- **Left-click drag**: pan the view.
- **R**: reset view to default (Mandelbrot bounds).
- **P**: pause / resume sampling.
- **Space**: toggle nebulabrot RGB ↔ single-channel high-quality.
- **F**: toggle ImGui overlay.
- **Esc**: quit.

---

## Part 6: Performance Targets

| Metric | Target | Stretch |
|---|---|---|
| Display fps at 1080p | ≥ 60 | 144 |
| Orbits/sec, uniform sampling | ≥ 30 M | 100 M |
| Effective orbits/sec at 10³× zoom (MH) | ≥ 30 M | 100 M |
| Time to "good-looking" image at zoom 1× | ≤ 5 s | 1 s |
| Time to "good-looking" at zoom 10⁴× | ≤ 30 s | 10 s |
| Working memory (histograms + MH state) | ≤ 200 MB | — |
| Boot to first render | ≤ 2 s | 0.5 s |

Real-time means: input latency ≤ 16 ms, frame rate decoupled from sample rate (frame always presents on time, sample budget is what flexes).

---

## Part 7: Build & Ship

```bat
:: Configure (one-time, run from a Developer Command Prompt for VS 2022)
cmake -S . -B build -G "Ninja" -DCMAKE_BUILD_TYPE=Release

:: Build
cmake --build build --config Release

:: Run
.\build\buddhabrot.exe
```

Output: `build/buddhabrot.exe` — single-file launchable. Required system DLLs (`glfw3.dll` if shared) shipped alongside or statically linked. CUDA runtime `cudart64_*.dll` either statically linked (`-cudart=static`) or shipped from the CUDA toolkit's `bin/` directory.

Distribution: a folder containing `buddhabrot.exe` + any required DLLs + `README.md`. Optional NSIS installer wrapper.

---

## Part 8: Phase 2+ Extensions (out of Phase 1 scope)

- **Deep zoom via perturbation theory** (Brodrik / Heiland-Allen). Reference orbit at high precision, neighbour orbits as f64 deltas. Allows zoom to 10⁵⁰+ with f64 deltas around an arbitrary-precision reference.
- **OIDN denoising** for early-frame noise.
- **DLSS / temporal upscaling** for 4K render at 1080p compute.
- **Anti-Buddhabrot** mode (interior orbits).
- **Multibrot** generalisation `z = z^k + c`.
- **Recording** of zoom paths to MP4.
- **Custom colormaps** loaded from disk.
- **Multi-GPU** if the user has a 4090 + 5090 sandwich.

---

## Closing

The Buddhabrot is fundamentally a measurement: density of orbits visiting each pixel. The renderer is fundamentally a sampler: more samples, sharper image. The flywheel is intrinsic. The user's job is to point and watch; the renderer's job is to integrate.

Build it. Run it. Watch it sharpen.

---

**Author of intent:** Bo Chen, Arlington, Texas.
**Substrate:** Native Windows + RTX 40-series, single operator, locally deployed, network-free at runtime.
