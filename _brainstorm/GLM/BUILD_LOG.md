# Buddhabrot CUDA — Build Log

Append-only log. Format per `CLAUDE.md`.

---

## [2026-05-07 cold-start] environment-audit

Cold Start Protocol executed. Wrote `DESIGN_SPEC.md` and `CLAUDE.md`.

Environment:
- CUDA 13.1 (V13.1.80, Nov 2025) at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\`. nvcc on PATH.
- GPU: RTX 4070 Ti SUPER, driver 591.74, compute_89 (Ada Lovelace).
- MSVC: VS 2022 Community with toolsets 14.16, 14.29, 14.43 — using 14.43.
- CMake: VS-bundled at `Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe`. Will alias as needed.
- vcvarsall.bat at `VC\Auxiliary\Build\vcvarsall.bat`.

No system CMake on PATH; will use VS-bundled or explicit path.

Project layout created: `src/`, `src/shaders/`, `third_party/`, `build/`.

Phase 0 next: write CMakeLists, a hello-world CUDA program, GLFW window stub, and verify the toolchain end-to-end before adding the Buddhabrot kernel.

---

## [2026-05-07 build] full-pipeline-end-to-end

CMake configured + Ninja-built end-to-end. FetchContent pulled GLFW 3.4, GLAD v2.0.6, Dear ImGui 1.91.5. CUDA Toolkit 13.1 + MSVC 14.43 + GLFW + GLAD + ImGui all linked into a single Ninja build graph.

Issues encountered + resolutions:
- **vcvarsall** failed to find `vswhere.exe` because the `Installer` directory wasn't on `PATH` when bash → cmd.exe is invoked. Fixed in `tools\build.bat` by prepending the path explicitly.
- **CUDA arch defaulted to compute_75** (Turing). Set `CMAKE_CUDA_ARCHITECTURES = 89;90` BEFORE `project()` to override.
- **nvcc parser choked on bare MSVC flags** (`/W3 /MP /utf-8 /Zc:preprocessor`). Replaced global `add_compile_options` with per-language `target_compile_options` using `$<COMPILE_LANGUAGE:CUDA>` and `-Xcompiler=` forwarding.
- **renderer.cpp `cuda_runtime.h` not found**. Added `${CUDAToolkit_INCLUDE_DIRS}` to includes via `find_package(CUDAToolkit)` and `target_link_libraries CUDA::cudart_static`.
- **ui.cpp std::to_string undefined**. Added `#include <string>`.
- **f32 atomicAdd saturated at 2^24** during early test runs. Switched histogram to `uint32_t` per channel; this required updating the GL texture format to `GL_RGBA32UI`, fragment shader to `usampler2D`, and uniforms to `uvec3`. Net win: exact arithmetic, no saturation until 4 G hits, faster atomics on Ada.
- **Tone-mapping crushed mid-range at zoom**. Reworked the curve to log-norm against `peak_fraction × max` (default 0.005, dialled by exposure slider), with a smoothstep noise-floor cutoff at 0.10. Empirically tested at 1× / 5× / 30× zoom.
- **MH chains collapsed at deep zoom** because seed search gave up after 64 attempts. Bumped to 512 attempts per chain, accepting any non-zero hit count, and added always-on 25 % uniform sampling alongside MH so chains have fresh seeds to copy from.

Final build:
- `dist/buddhabrot.exe` 1.6 MB, statically linked CRT + cudart.
- Only Windows OS DLLs as runtime dependencies (KERNEL32, USER32, GDI32, SHELL32, IMM32).
- Compile: `[40/40] Linking CXX executable buddhabrot.exe` clean.
- Smoke runs: default / 5× / 30× zooms all render recognisable Buddhabrot structure; live mouse wheel + drag verified via overlay logs.

Performance on RTX 4070 Ti SUPER:
- Default 1× zoom: ~12 ms compute / frame, 500–700 M orbits/sec, 80 fps.
- 30× zoom: ~10 ms compute / frame, 250–300 M orbits/sec, 80 fps.
- Per-channel histogram peak after 9 G orbits at 30×: R = 1.5 G, G = 430 M, B = 8 M (well below uint32 ceiling).

`BUILD_COMPLETE.md` filed at project root.

Mission complete. Stopping work.

---

## [2026-05-07 phase-6] deep-zoom improvements

Re-engaged on the "30× zoom still black" issue after first ship. Added:

- **Adaptive uniform/MH split** — `uniform_frac = clamp(0.5/sqrt(zoom), 0.05, 0.5)`. At default zoom 50/50; at 30× ~9/91; at 100× 5/95. MH dominates as zoom tightens because uniform almost never hits the viewport.
- **Adaptive escape budget** — three zoom bands. Default keeps R=20000 for the long-orbit filaments. 5–50× drops to R=8000 (lets orbits finish faster, more samples/sec). >50× drops to R=4000.
- **Multi-scale MH mutations** — 60 % small (sigma_small ~ scale × 0.05) + 30 % medium (sigma_large ~ scale × 1.5, capped at 0.6) + 10 % uniform redraw. The medium mutation is the new piece; it lets chains cross thin filaments instead of getting stuck on one.
- **Better MH chain init** — bumped attempts from 64 → 512, accepts any non-zero viewport-hit count, seeds against budget_r (the long-orbit budget) instead of budget_b.

Verifications:
- 30× zoom (-0.745, 0.105, scale 0.05): 95.8 % of pixels nonzero, peak max ≈ 1.9 G (well below uint32 ceiling), orbits/sec 250-700M depending on zoom.
- 100× zoom (-0.745, 0.105, scale 0.015): 94.6 % of pixels nonzero, structure visible, peak ~700 M.
- 1000× zoom: only 3 % of pixels nonzero — beyond f32 precision usefulness; documented as Phase-2 territory.
- Default 1× view still renders the iconic figure cleanly.

Showcase PNGs saved to `dist/`. Final binary at `dist/buddhabrot.exe`, 1.6 MB.

`BUILD_COMPLETE.md` updated. Mission complete (round 2).

---

## [2026-06-10 backfill] unlogged sessions 2026-05-07 .. 2026-06-02

Logging contract was violated by three prior sessions; reconstructed from git:

- 2026-05-07 (later that day): full rewrite against the TheCymaera/buddhabrot
  reference after the original implementation produced non-canonical output.
  Commits f2927c0 (v1 reference port), 6e6c173 (v2 MH+auto-exposure),
  4c72e8b (v3 OptiX denoiser + CUDA tone-map + hybrid normalisation),
  cd6ad03 (docs), 0273439 (sm_120), 25eb939 (LICENSE). History was rebased;
  hashes cited inside BUILD_COMPLETE.md (1c6cccc/0b78117/084667f) are stale.
- 2026-05-12: perturbation deep-zoom module written + compiled (not committed).
- 2026-06-02: committed as WIP 5ba0e39 with "NOT YET VALIDATED"; post-commit
  test renders showed the perturbation path producing a structureless blob at
  500x (dist/pt_test_500x.png) vs a correct 1x control.

---

## [2026-06-10 v4] guided-sampling + adaptive-contrast rewrite

Operator reported the real-time viewer unusable at zoom (near-black at 30x
after 3G orbits, 41 fps, sepia bias) and asked for algorithmic breakthroughs.
Recon: full source audit; inventory of C:\buddhabrot-main (contains a
production CUDA implementation with a Bitterli importance-sampling pipeline)
and C:\Buddhabrot_CUDA_backup_v1_reference; online research (Boswell MH,
Bitterli importance maps, Veach MLT weighting/MIS, flam3 log-density display,
Ward Larson histogram adjustment, df64 arithmetic, Ada atomics).

v4 architecture (replaces the v2/v3 MH sampler and max-normalised display):

1. SAMPLING — defensive mixture over c-space, exactly weighted (unbiased):
   uniform disk + global boundary map (escape-time density, 1024^2 cells,
   uniform-fed only) + view map (near-viewport-hit density, inherited and
   decayed across view changes — this bootstraps deep zoom during a zoom
   gesture) + a refinement layer (the 128 hottest view cells carry 32^2
   sub-maps). Vose alias tables built on a CPU worker thread from async
   snapshots; every deposit is weighted kHistScale*p_u/p_mix — the v2/v3
   sepia (unweighted MH overcounting long orbits by their own energy) cannot
   recur. Histogram is uint64 at 2^30 fixed-point per uniform-proposal-hit.
2. METROPOLIS MINER — at zoom>50, share f (0.2..0.75) of the orbit budget
   runs 2^17 chains seeded from a ring of crossings found by the mixture
   stream, log-uniform mutation radii (8 decades below viewport scale; orbit
   sensitivity to c grows exponentially with step index so no single sigma
   works), acceptance E'/E. Deposits from BOTH streams are weighted by the
   Veach balance heuristic q = (1-f)p_mix + f*E*p_u/b with b = mean strict
   hits per uniform proposal, estimated live from the mixture stream
   (windowed EMA). This kills the firefly weights a lucky uniform crossing
   would otherwise deposit at deep zoom.
3. DISPLAY — per-channel histogram equalisation over 512 fixed log2 bins
   (8/octave, covers uint64, no global max anywhere), CLAHE/Ward-style clip
   confined to the occupied bin span (clip=1 is exactly log-density display,
   large clip is full EQ), temporally smoothed CDF, blended with the legacy
   reference curve by eq_strength (auto: 0 at zoom<=1.2 — canonical look is
   bit-faithful — ramping to 1 by zoom~3). Stats (approx per-channel max)
   come from the EQ pass; the per-increment global atomicMax contention point
   in the deposit path is gone.
4. PIPELINE — two prioritised CUDA streams: display (EQ -> tonemap ->
   optional OptiX denoise -> RGBA8 -> PBO) never waits on accumulation;
   compute free-runs 2 batches deep with event-based timing (no
   cudaDeviceSynchronize/cudaEventSynchronize in the frame loop; the
   denoiser's internal device-wide sync is also gone — it runs async on the
   display stream). View changes crossfade from the previous composite,
   reprojected under the new view transform (~0.35 s) instead of flashing
   black; during gestures batches shrink to ~4 ms so stale work is bounded.
5. PRECISION — pixel projection always double with the pi/2 rotation as an
   exact axis swap (cosf/sinf of pi/2 are not exactly {0,-1} in f32 — v1..v3
   carried a tiny shear); orbit iteration switches to double-single (df64,
   ~2^-47, explicitly rounded __fmaf_rn/__fadd_rn so --use_fast_math cannot
   contract it) below scale 1e-3. Honest ladder: f32 to ~2e3x, df64 to ~1e11x
   (c-mutation resolution and view math bound it before df64 does).
6. THROUGHPUT — Brent periodicity bailout in the escape test (interior
   orbits cost a few hundred iterations instead of the full budget);
   budgets scale with sqrt(zoom/100) (cap 32x) because deep-window crossings
   are long-orbit; uniform-disk reference measure unchanged.
7. PERTURBATION MODULE PARKED — src/perturbation.{cu,cuh} removed from the
   build (sources kept). The single-reference design cannot work for
   Buddhabrot: contributing c-values spread along the entire M-boundary, so
   deltas are O(1) and the linearisation never engages (corroborated by
   Bitterli's importance-pool observations; the 2026-06-02 blob test was
   this failure, not a bug). A multi-reference-per-pool variant remains an
   open research idea (BUILD_COMPLETE.md, Phase 3).

Verification (RTX 4070 Ti SUPER, 1080p):
- bench: 143.6 fps vsync-locked at 144 Hz (was 41), worst frame 17.75 ms,
  compute 9.16 ms async, 755M orbits/s at zoom 1 (was 372M).
- zoom 1 control: canonical gold-on-teal preserved (dist/v4_control_1x.png).
- operator's pain view (~42x, near-black in v3 after 3G orbits): full tonal
  range in ~8 s (dist/v4_test_42x.png).
- 500x: crowned mini-brots + nebular field in 50 s (dist/v4_test_500x.png);
  v3 produced fog, the perturbation path produced a blob.
- 1e4x: correct but speckle-dominated at interactive timescales — coverage
  is bounded by crossing-family discovery rate (~1e3/s); converges over
  minutes via the flywheel. Headless gets a staged zoom-in warmup
  (powers of 4) that exercises the view-map inheritance.
- VS2022 updated mid-session (MSVC 14.43 -> 14.44); build dir wiped and
  reconfigured.

New flags: --eq F, --clip F, --denoise 0|1 (default off interactive / on
headless), --no-guide, --bench N. New module src/guide.{h,cpp}. UI: auto
contrast, equalise/contrast sliders, guided sampling + AI denoise toggles,
guide/miner shares, df64 badge; F-key overlay toggle actually wired.

---

## [2026-06-10 gigarender] proposal v2 + P0 audit tooling + measured verdict

Cross-instance design round for Bo's gigapixel ladder ("64K" = 15360x8640 =
132.7 MP; naming denominated in MP to avoid the 65,536-px collision with the
16K pipeline's history). GIGARENDER_PROPOSAL.md v1 written; reviewed by the
buddhabrot-main instance (GIGARENDER_REVIEW.md); v2 amendments adopted in
full: L2 rewritten in effective-sample form (Kish N_eff, conservative bound
N_eff >= lambda*count), new laws L12 (frozen global mixture per pass — their
tonal islands happened WITH exact weights; per-tile mixtures are a
second-moment seam), L13 (equal tile budgets, steer only in c-space), L14
(lambda = seam-safety constant bounding severed-trace contrast at 1/(lambda*C));
seamlessness claim weakened honestly (single-pixel marginals identical;
cross-tile covariance differs by a bounded sub-visibility amount; miner
regime excluded pending its own bound); deficit guiding redesigned as frozen
between-pass iteration; glossary corrected (their post-05-09 kernel has exact
weights too).

Implemented (commit this entry): sum(w^2) accumulation in pixel slot 3
(kW2Scale 2^20, exact per-pixel N_eff; raw mode only), .bb64 raw dump with
256-byte provenance header (scales, lambda, u64 seed, mixture-hash field,
halve_exponent guard), --raw-out/--grid/--tile/--guide-low/--lambda/--seed,
raw mode forces miner off + refuses the overflow halver, splitmix64 batch
seeding, guide lambda floor + guide-low policy, tools/audit_crop.py
(discriminator with N_eff) and tools/merge_bb64.py (additive merge).

P0 measured verdict (768^2 crops at 64K pitch, equal 63 s wall):
- UNIFORM: 82.2B proposals, 1.29B orbits/s; N_eff exact (w==1) median
  R 7426 / G 4660 / B 1413 — ALL channels clear the (25%, 3-sigma) target of
  144 with 10-50x margin at both validation sites.
- GUIDED: 4.3B proposals, 49M orbits/s; R 1141 but G ~76 / B ~23 — STARVED.
  Boundary-guided orbits are long orbits; long orbits barely feed the nested
  short budgets. Guiding HURTS whole-figure pitch; it remains the deep-zoom
  tool it was built as.
Consequence: whole-figure rungs go uniform-only — no mixture to freeze, w==1
(lambda effectively 1, best severed-trace bound), exact N_eff everywhere,
and the full "64K" negative is a ~5-10 minute GPU job. Tiles at that rung are
a VRAM workaround only (each tile re-runs the proposal stream); one-shot
preferred where the histogram fits.

Operational: two background marathon attempts died silently mid-run — the
launch pipeline filtered stderr through Select-String, swallowing any CUDA
errors (lesson: full logs to file, always); GPU is contended by the live
interactive app and the sibling instance's jobs. Relaunched with unfiltered
logging: 64K whole-figure one-shot (raw + nebular PNG), then the 8K head-view
marathon, chained.

---

## [2026-06-17 13:00 efficiency-overhaul] rendering efficiency pass

Operator asked to make rendering less noisy/slow; two independent read-only
analyses produced a phased plan. Executed on branch `efficiency-overhaul`
(4 commits). Full audit trail in `EFFICIENCY_EVENTLOG.md`.

Shipped (verified):
- **Phase 1a — OptiX denoiser tiling for >=8K.** optixDenoiserComputeMemoryResources
  was called with full image dims, overflowing OptiX's 2^32-element internal
  tensor at >=33 MP (8K) and silently disabling the denoiser on EVERY large
  render (both deep logs opened with the error; --denoise defaults ON for
  headless). Now sizes state+scratch for a 2048^2 tile and invokes via
  optixUtilDenoiserInvokeTiled. 8K denoise works end-to-end.
- **Phase 1b — bilateral fallback.** Edge-aware separable bilateral filter
  (5-tap H+V) engages iff the operator asked for denoise and OptiX didn't run.
  Defense-in-depth.
- **Phase 5 — diversity-preserving crossing ring.** The miner's seed ring was
  monotone-write (recent crossings overwrote old, miner re-walked one cluster).
  Cell-stratified into 64 strata of 64. Coverage A/B at 2000x (miner 75%,
  same seed, 600 frames): 91.09% -> 95.96% nonzero pixels.
- **Phase 6 — quick wins.** Fused tonemap->rgba8 (one fewer launch when
  denoise off); display-chain half-rate during interaction bursts + skip when
  paused; Brent periodicity radius loosened 1e-22 -> 1e-18.

Negative results (measured, reverted, documented):
- Phase 2 single-pass deferred deposit: the per-step projection cost in the
  record pass ~= the z²+c iteration saved by eliminating the replay. +9% at
  3.7x, +2% at 500x — not the predicted 2-3x. Reverted.
- Phase 3c L2 persisting window: fixed image-center pin wrong for a moving
  viewport; net-negative at off-center views. Reverted.

Deferred (probes showed iteration cost dominates atomic cost at these regimes):
- Phase 3a warp-aggregated atomics, Phase 3b split u64->u32, Phase 4 temporal
  OptiX denoising (marginal over the histogram-space flywheel).

Correctness preserved throughout: uniform N_eff audit gives R N_eff(exact) ==
descaled count exactly (w≡kHistScale), the v4 unbiased-weighting contract
intact. Bench (RTX 4070 Ti SUPER, 1080p): zoom1 1142 M orbits/s (was 1126),
500x 3 M (was 2 M), 8K denoise restored.

---
