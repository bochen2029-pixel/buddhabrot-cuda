# Buddhabrot CUDA

Real-time interactive Buddhabrot fractal renderer for Windows + NVIDIA RTX 40/50-series GPUs. Native C++/CUDA, no browser, no Vulkan.

The Buddhabrot is the *inverse* of the Mandelbrot: rather than colouring each pixel by escape time, it accumulates a histogram across all pixels visited by the orbits of escaping c-values. The figure-of-Buddha emerges from probability density.

The algorithm is a CUDA port of the WebGPU implementation at [TheCymaera/buddhabrot](https://github.com/TheCymaera/buddhabrot) ([live demo](https://heledron.com/misc/buddhabrot/)) — same view geometry, same per-step channel writes, same `1 − (1−t)^γ` tone-map, same disk-of-radius-2.5 c-sampling. Faster, because: native CUDA + RTX 40/50-class GPU + no browser overhead.

**v4** (current) rebuilds sampling and display around three ideas:

1. **Guided importance sampling, exactly weighted.** c-values are drawn from a defensive mixture — uniform disk + a global boundary map + a view-hit map with a sub-cell refinement layer — via alias tables rebuilt continuously on a worker thread. Every deposit is weighted by the inverse mixture density, so the histogram stays an unbiased estimate of the reference measure no matter how aggressive the guiding (this is what fixed the v2/v3 sepia drift at zoom). Above zoom 50× a Metropolis "miner" walks 131k chains around discovered viewport-crossing orbits with log-uniform mutation radii, MIS-balanced (Veach) against the mixture stream.
2. **Adaptive contrast.** Display normalisation is per-channel histogram equalisation over log₂ bins (Ward Larson-style clip; clip=1 is pure log-density display), temporally smoothed, blended in by zoom — the canonical zoom-1 look is preserved exactly, and a 30× view that was near-black in v3 now uses the full tonal range in seconds.
3. **A frame loop that never blocks.** Two prioritised CUDA streams: presentation never waits on accumulation (143 fps vsync-locked where v3 ran 41), and view changes crossfade from a reprojection of the previous image instead of flashing black. Orbit throughput roughly doubled (755M orbits/s at 1080p zoom 1) via Brent periodicity bailout and removal of a global atomicMax from the deposit path.

Deep zoom: float32 orbits to ~2×10³, double-single (df64) past that, usable to ~10¹¹ zoom. The v3 OptiX HDR denoiser remains available (default on for headless stills, off interactively).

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
| **Mouse wheel** | Zoom (cursor-anchored, crossfades from the previous view) |
| **Left-drag** | Pan |
| **R** | Reset view |
| **P** | Pause sampling |
| **F** | Toggle ImGui overlay |
| **Esc** | Quit |
| **auto contrast** | Zoom-adaptive histogram equalisation (uncheck for a manual `equalise` slider) |
| **contrast** | EQ clip limit: 1 = log-density display, higher = stronger equalisation |
| **guided sampling** | Toggle the importance maps + Metropolis miner |
| **AI denoise** | OptiX HDR denoiser (costs ~1–2 ms/frame) |
| **exposure / gamma** | Reference-curve tuning (gamma also shapes the EQ output) |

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
| `--eq F` | auto | adaptive-contrast strength 0..1; default ramps 0→1 over zoom 1.2→3 |
| `--clip F` | 4.0 | EQ clip limit; 1 = pure log-density display |
| `--denoise 0\|1` | 0 interactive / 1 headless | OptiX HDR denoiser |
| `--no-guide` | off | disable guided sampling (pure uniform reference behaviour) |
| `--bench N` | off | interactive: auto-quit after N frames, print fps stats |

Headless renders at scale < 0.05 run a staged zoom-in warmup first (powers of 4 down to the target), exercising the view-map inheritance that bootstraps deep views.

### Notes on `--exposure`

The tone-map is `c = 1 − (1−clamp(raw·exposure / max, 0, 1))^γ`. The reference uses `exposure ≈ 1`. At low resolutions or high frame counts that converges nicely. At high resolution with a fixed frame budget the histogram is sparser per pixel, so the typical pixel/max ratio is smaller — bumping exposure to 3–10 brightens the figure into the visible range. Find it by trial.

### Notes on view geometry

The renderer uses the canonical Buddhabrot orientation: rotation = π/2 (CCW), so the **period-2 bulb sits at the top** (the Buddha's head), the cardioid sits below it (body), antenna trails downward. `--center` and mouse coordinates are in (re, im) before rotation — this matches what users expect.

## Performance

On RTX 4070 Ti SUPER, Windows 11:

| Scenario | Result |
|---|---|
| 1920×1080 interactive, zoom 1 | 143 fps (vsync-locked at 144 Hz), ~755M orbits/s |
| zoom ~40× | full-contrast structure within seconds of holding still |
| zoom ~500× | crowned mini-brots + nebular detail in tens of seconds |
| zoom 10³–10⁴× | converges over minutes (crossing discovery is the bound); the flywheel keeps integrating |
| 8K headless | as v3; use `--exposure`/`--eq` to taste |

## Dist contents

- `buddhabrot_v4_guided.exe` — current binary (guided sampling + adaptive contrast)
- `buddhabrot_v1_reference.exe` / `_v2_mh.exe` / `_v3_optix.exe` — version archive
- `buddha_4k_wallpaper.png` — 4K showcase render
- `v4_control_1x.png`, `v4_test_42x.png`, `v4_test_500x.png` — v4 verification renders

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

CUDA sampling (v4, `src/buddhabrot.cu` + `src/guide.cpp`):
- Draw c from a defensive mixture: uniform disk(0, r=2.5) ⊕ global boundary map ⊕ view-hit map (1024² cells, 32² sub-maps on the 128 hottest cells), alias tables rebuilt ~3×/s on a worker thread. Below zoom 1.5 the mixture is pure uniform — reference behaviour.
- Iterate z = z² + c, bailout |z|² > 16, Brent periodicity bailout for interiors; budgets 1000/100/10 scaled by √(zoom/100). df64 orbits below scale 1e-3; pixel projection always double, rotation an exact axis swap.
- If escaped: replay; at step i deposit into R if i ≤ budget_r, G/B likewise — weighted by kHistScale·p_u(c)/p_mix(c) (stochastic rounding, uint64 histogram). Unbiased under any guiding.
- Above zoom 50: Metropolis miner chains walk around discovered crossings (log-uniform radii over 8 decades), both streams' deposits MIS-weighted by the balance heuristic.

The per-step channel-write logic is the conceptual core of the natural-color emergence: long orbits fill R, brief orbits fill all three. Yellow/orange highlights, teal-grey shadows.

### v4 display pipeline

```
hist (uint64 RGBA)
  → k_eq_accum/finalize  (per-channel log2 histogram → clipped, smoothed CDF + stats)
  → k_tonemap            (blend: reference curve ↔ histogram equalisation, by zoom)
  → OptiX HDR denoise    (optional)
  → k_float4_to_rgba8    → GL PBO → composite shader (live ⊕ reprojected previous view)
```

Two CUDA streams: accumulation free-runs on a low-priority stream; the display chain runs per-frame on a high-priority stream and never waits for sampling. No device-wide syncs anywhere in the frame loop.

OptiX integration is via function-table dispatch (`optixInit()` from `optix_stubs.h`) — no `.lib` link, the loader pulls `nvoptix.dll` from the NVIDIA driver at runtime. CMake auto-detects the OptiX SDK at `C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0/include`; if absent, denoising is compiled out and the renderer falls back to direct passthrough.

## Position in canon

Sibling to the [Region Visualizer](../Region_Visualizer/). Both are operator-sovereign, locally-deployed, MIT-licensed. Region Visualizer is cross-platform Tauri; Buddhabrot CUDA is Windows + NVIDIA-pinned because the goal here is peak GPU leverage, not portability.
