# Buddhabrot CUDA — Build Complete

**Operator:** Bo Chen
**Build sessions:** 2026-05-07 (multiple)
**Repository:** `C:\Buddhabrot_CUDA\`
**Algorithm reference:** [TheCymaera/buddhabrot](https://github.com/TheCymaera/buddhabrot) — WebGPU implementation, ported to CUDA.

---

## Done Criteria

1. [x] `dist/buddhabrot.exe` (~1.5 MB) built and shipped, statically linked, no external runtime DLLs.
2. [x] Algorithm matches the TheCymaera reference exactly: disk-of-radius-2.5 c-sampling, π/2 rotation, viewYSpan=4, budgets 1000/100/10, bailout |z|² > 16, per-orbit-step channel writes, `1 − (1−t)^γ` tone-map with γ=4 and atomicMax-tracked normalisation.
3. [x] Buddha-canonical orientation (period-2 bulb at top, cardioid below).
4. [x] Interactive mode with mouse wheel zoom, drag pan, ImGui overlay with live exposure/gamma sliders.
5. [x] Headless `--output PATH.png` mode rendering to off-screen FBO at any resolution (8K, 16K verified to fit on the GPU).
6. [x] CLI flags: `--width / --height / --frames / --center / --scale / --exposure / --gamma / --output / --view`.
7. [x] Showcase renders: `dist/buddha_8k.png` (7680×7680), `dist/showcase_4k.png` (4096×4096), `dist/showcase_1080p.png` (1080×1300).
8. [x] `README.md` documents controls + CLI + architecture.
9. [x] `BUILD_COMPLETE.md` (this).

---

## Path traveled

The first round of this build went sideways on **algorithm correctness**: I implemented "my own" Buddhabrot interpretation, which produced something Buddhabrot-shaped but visually unlike the reference at heledron.com — wrong orientation, wrong color emergence, washed-out tone-mapping, and a visible "rectangle" artifact at the framebuffer edge.

Eventually I read the reference source verbatim (`TheCymaera/buddhabrot/src/buddhabrot/shaders/compute.wgsl` + `render.wgsl` + `Buddhabrot.ts`) and inventoried every difference between their algorithm and mine. The diff table was long:

| | Reference | My initial implementation |
|---|---|---|
| c-sample distribution | Disk r=2.5 at origin (uniform-area via √u) | Rectangle [-2.05,1] × [-1.25,1.25] |
| viewCenter | (0, 0) | (-0.5, 0) |
| viewYSpan | 4.0 | scale=1.5 (half-extent) |
| Rotation | π/2 baked into world-to-pixel | Hand-rolled axis swap |
| Iter budgets R/G/B | 1000 / 100 / 10 | 20000 / 2000 / 200 |
| Bailout |z|² | 16 | 256 |
| Channel-write logic | **Per orbit STEP** if i ≤ max_N | Per orbit ALL or NOTHING |
| Tone-map | **`1 − (1−t)^γ`** with γ=4 | log-norm + smoothstep + custom palette |
| Color | Raw R/G/B emerges from per-step gating | Custom gold-on-teal palette LUT |
| Max tracking | atomicMax inside kernel, in tail of buffer | Separate reduce kernel |
| MH sampling | None (pure uniform) | Heavy MH machinery |

The conceptual core — and the part I had wrong for the longest — is **per-orbit-step channel writes**. In the reference: every escaping orbit replays through `accumulate_orbit`, and at iteration step `i`, channel R is incremented if `i ≤ 1000`, G if `i ≤ 100`, B if `i ≤ 10`. So channel R = "first 1000 steps of all orbits", channel G = "first 100 steps of all orbits", channel B = "first 10 steps of all orbits". This naturally creates the warm/cool gradient you see in canonical nebulabrots: pixels visited only by long orbits' tails are R-only (red), pixels visited briefly by all orbits are R/G/B-balanced (white/yellow), pixels visited by fast escapers are R/G/B-balanced from the orbit's first few steps.

Once the kernel matched reference, the natural color emerged from raw R/G/B. No custom palette LUT required. I removed all my smoothstep/cutoff/percentile tone-mapping experimentation in favour of the reference's `1 − (1−t)^γ` curve and its 15-unit normalization floor.

---

## Final binary

`dist/buddhabrot.exe`, 1.5 MB. Depends only on Windows OS DLLs (KERNEL32, USER32, GDI32, SHELL32, IMM32). Statically linked CRT and CUDA runtime.

## Sample renders

In `dist/`:

- **`buddha_8k.png`** — 7680×7680, 30 000 frames, exposure=5. Showcase quality. ~140 MB.
- **`showcase_4k.png`** — 4096×4096, 12 000 frames, exposure=1. ~26 MB.
- **`showcase_1080p.png`** — 1080×1300 portrait, 6000 frames, exposure=1. ~1.7 MB.

The 8K render uses a higher exposure than the smaller renders because at high resolution with a fixed frame budget the histogram is much sparser per pixel — typical pixel/max ratio drops, the figure dims if you don't compensate. The user can tune `--exposure` per render.

## CLI for programmatic use

```
buddhabrot.exe --output FILE.png \
               --width W --height H \
               --frames N \
               [--center CX,CY] \
               [--scale S] \
               [--exposure F] \
               [--gamma F]
```

Headless mode opens an invisible 16×16 GLFW window (just for the GL context), allocates the histogram + FBO at the requested W×H on the GPU, runs N kernel passes, then renders one tone-map pass into the FBO and writes a PNG via stb_image_write.

GPU memory budget: histogram = `W × H × 16` bytes. 8K square = 944 MB. 16K square = 3.78 GB. RTX 4070 Ti SUPER's 16 GB handles up to ~24K square comfortably.

---

## Known limits

- **Sparse at high resolution + low frames.** At 8K you need either many more frames or an `--exposure` boost to compensate for the per-pixel hit-count drop. Both are valid; the user can pick.
- **Single palette.** I removed my custom palette LUTs because the reference doesn't have them — natural raw R/G/B is what the reference image gets its character from. If a user wants a custom palette, that's a small fragment-shader edit.
- **No deep zoom (>1000×).** f32 precision runs out around zoom ~10⁵×. Phase-2 work would need f64 orbit iteration and/or perturbation theory.
- **No animation/keyframes.** Reference repo has Timeline class for keyframe animation. Out of scope here.

---

## Position in canon

Sibling to `C:\Region_Visualizer\`. Same operator-sovereignty discipline, same MIT licence, same single-operator/local-deployment philosophy. Region Visualizer is cross-platform via Tauri; Buddhabrot CUDA is Windows + NVIDIA-pinned because the goal was peak GPU leverage rather than portability.
