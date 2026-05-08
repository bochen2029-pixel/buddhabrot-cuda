# Buddhabrot CUDA

Real-time interactive Buddhabrot fractal renderer for Windows + NVIDIA RTX 40/50-series GPUs. Native C++/CUDA, no browser, no Vulkan.

The Buddhabrot is the *inverse* of the Mandelbrot: rather than colouring each pixel by escape time, it accumulates a histogram across all pixels visited by the orbits of escaping c-values. The figure-of-Buddha emerges from probability density.

The algorithm is a CUDA port of the WebGPU implementation at [TheCymaera/buddhabrot](https://github.com/TheCymaera/buddhabrot) ([live demo](https://heledron.com/misc/buddhabrot/)) — same view geometry, same per-step channel writes, same `1 − (1−t)^γ` tone-map, same disk-of-radius-2.5 c-sampling. Faster, because: native CUDA + RTX 40/50-class GPU + no browser overhead.

**v3 additions** (over the reference): Metropolis-Hastings importance sampling kicks in above zoom 2× to keep deep zoom usable; an NVIDIA OptiX 9.1 HDR denoiser cleans up MH noise in real time; the GLSL tone-map shader is replaced with a CUDA `k_tonemap` kernel that hybridises per-channel-max and shared-max normalization to keep hue stable across zoom levels.

---

## Run

`dist/buddhabrot.exe` is **fully self-contained** — only Windows OS DLLs and an NVIDIA driver required. No CUDA Toolkit, no VS Redistributable, no extra files.

### Interactive

```
buddhabrot.exe                        # opens a 1920×1080 window
buddhabrot.exe --center 0,0 --scale 2.0
```

### Headless render-to-PNG

```
buddhabrot.exe --output buddha.png \
               --width 7680 --height 7680 \
               --frames 30000 \
               --exposure 5.0
```

The `--output` flag triggers headless mode: no window opens, the renderer accumulates `--frames` kernel passes, then writes a PNG and exits.

## Controls (interactive)

| Input | Action |
|---|---|
| **Mouse wheel** | Zoom (cursor-anchored) |
| **Left-drag** | Pan |
| **R** | Reset view |
| **P** | Pause sampling |
| **Space** | Cycle palette (currently single mode) |
| **F** | Toggle ImGui overlay |
| **Esc** | Quit |
| **exposure / gamma sliders** | Live tone-map tuning |

## CLI flags

| Flag | Default | Notes |
|---|---|---|
| `--width W` | 1920 | image width in pixels |
| `--height H` | 1080 | image height in pixels |
| `--frames N` | infinite (interactive) / 5000 (headless) | kernel-pass accumulation count |
| `--center CX,CY` | 0,0 | viewport centre in (re, im) before 90° rotation |
| `--scale S` | 2.0 | half of viewYSpan; default 2.0 ⇒ viewYSpan=4 (matches reference) |
| `--exposure F` | 1.0 | multiplier on raw before normalising; ≥ 5 brightens high-res renders |
| `--gamma F` | 4.0 | exponent in `1 − (1−t)^γ`; reference uses 4 |
| `--output PATH.png` | (interactive) | switches to headless render-to-PNG |

### Notes on `--exposure`

The tone-map is `c = 1 − (1−clamp(raw·exposure / max, 0, 1))^γ`. The reference uses `exposure ≈ 1`. At low resolutions or high frame counts that converges nicely. At high resolution with a fixed frame budget the histogram is sparser per pixel, so the typical pixel/max ratio is smaller — bumping exposure to 3–10 brightens the figure into the visible range. Find it by trial.

### Notes on view geometry

The renderer uses the canonical Buddhabrot orientation: rotation = π/2 (CCW), so the **period-2 bulb sits at the top** (the Buddha's head), the cardioid sits below it (body), antenna trails downward. `--center` and mouse coordinates are in (re, im) before rotation — this matches what users expect.

## Performance

On RTX 4070 Ti SUPER, Windows 11:

| Resolution | Frames | Time | Output |
|---|---|---|---|
| 1080×1300 (portrait) | 6000 | ~70 s | converges to clean image |
| 4096×4096 | 12000 | ~135 s | high quality |
| 7680×7680 (8K square) | 30000 | ~310 s | showcase quality, exposure≈5 to brighten |
| 1920×1080 (interactive) | continuous | 60 fps | smooth real-time |

## Dist contents

- `buddhabrot.exe` (~1.5 MB) — the binary
- `buddha_8k.png` (~140 MB) — 8K square reference render
- `showcase_4k.png` (~26 MB) — 4K square at default exposure
- `showcase_1080p.png` (~1.7 MB) — 1080p portrait

## Build from source

Requires Visual Studio 2022 (Community is fine), and an NVIDIA driver that supports your GPU's compute capability.

| GPU family | SM target | CUDA Toolkit needed |
|---|---|---|
| RTX 40-series (Ada Lovelace) | sm_89 | 12.x or 13.x |
| RTX 50-series (Blackwell consumer: 5090/5080/5070) | sm_120 | 12.9+ (13.x recommended) |
| Hopper datacenter (H100/H200) | sm_90 | 12.x or 13.x |

The shipped `dist/buddhabrot.exe` is fat-binary built with all three SMs embedded — it picks the right one at launch. PTX is also embedded for forward-compatibility (future GPU archs will JIT from PTX with a small first-launch delay).

```
cd C:\Buddhabrot_CUDA
tools\build.bat
.\build\buddhabrot.exe
```

CMake + Ninja are bundled with VS2022. First configure pulls GLFW 3.4, GLAD v2, Dear ImGui 1.91, and stb via FetchContent.

## Architecture

```
GLFW window  →  OpenGL 4.6 context (or invisible context for headless)
                      │
                      ↓
CUDA kernel  →  uint32 RGBA32UI histogram in device memory
                      │
                      ↓ map PBO → glTexSubImage2D → texture
                      ↓
Fragment shader: tone-map (1 - (1-t)^γ)  →  default framebuffer (interactive)
                                          OR
                                          →  off-screen FBO (headless)
                                                  │
                                                  ↓ glReadPixels
                                                  ↓
                                                stb_image_write → PNG
```

CUDA kernel:
- Sample c uniformly in disk(centre=(0,0), radius=2.5) at zoom≤2; switch to Metropolis-Hastings chain mutation at zoom>2.
- Iterate z = z² + c with bailout |z|² > 16, max iter = 1000.
- If escaped: replay orbit, at each step i increment R if i ≤ 1000, G if i ≤ 100, B if i ≤ 10.
- Atomic-add to uint32 histogram. Atomic-max maintained in tail of buffer.

The per-step channel-write logic is the conceptual core of the natural-color emergence: long orbits fill R, brief orbits fill all three. Yellow/orange highlights, teal-grey shadows.

### v3 post-process pipeline

```
hist (RGBA32UI)
  → reduce_max
  → k_tonemap         (hybrid per-channel/shared-max, zoom-adaptive)
  → OptiX HDR denoise (single-frame, no albedo/normal guides)
  → k_float4_to_rgba8 (pack to display tex format)
  → GL PBO → glTexSubImage2D → display quad
```

OptiX integration is via function-table dispatch (`optixInit()` from `optix_stubs.h`) — no `.lib` link, the loader pulls `nvoptix.dll` from the NVIDIA driver at runtime. CMake auto-detects the OptiX SDK at `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0/include`; if absent, denoising is compiled out and the renderer falls back to direct passthrough.

## Position in canon

Sibling to the [Region Visualizer](../Region_Visualizer/). Both are operator-sovereign, locally-deployed, MIT-licensed. Region Visualizer is cross-platform Tauri; Buddhabrot CUDA is Windows + NVIDIA-pinned because the goal here is peak GPU leverage, not portability.
