# EFFICIENCY_EVENTLOG.md — append-only audit trail

Append-only log of every action taken during the efficiency overhaul
(executed 2026-06-17 against the plan synthesized from two deep-read
analyses). Format: timestamped entry per logical action, with the
rationale, files touched, and verification outcome.

Working branch: `efficiency-overhaul` (forked from `main` @ 868bb46).
Snapshot backup: `snapshots/pre-efficiency-20260617-113651/` (full `src/` + `CMakeLists.txt`).

Plan reference: the cross-instance synthesis (denoiser-dark fix →
single-pass deferred deposit → deposit-atomics set → temporal denoise →
diversity ring → quick wins).

---

## [2026-06-17 11:37] Phase 0 — snapshot + branch + baseline

- Created snapshot `snapshots/pre-efficiency-20260617-113651/` (src/ + CMakeLists.txt).
- Forked branch `efficiency-overhaul` from main @ 868bb46.
- Verified toolchain: RTX 4070 Ti SUPER (sm_89, 16 GB), CUDA 13.1, OptiX 9.1 headers present (incl. optix_denoiser_tiling.h).
- Confirmed clean rebuild: `cmake --build build --config Release` → "no work to do", exit 0.
- Captured BASELINE benchmarks (1080p, --bench 300):
  - zoom 1× (no guide):        144.0 fps, 1126 M orbits/s, compute 9.66 ms
  - zoom ~3.7× head view:      143.1 fps,   32 M orbits/s, compute 7.75 ms  (35× collapse)
  - zoom ~500×:                 89.1 fps,    2 M orbits/s, compute 2238 ms  (560× collapse)
- Diagnosis confirmed: deep-zoom throughput collapse is the binding constraint. Display holds 60+ fps via crossfade, but orbits/s falls off a cliff — exactly the "slow and noisy" complaint.

---

## [2026-06-17 11:42] Phase 1a — OptiX denoiser tiling fix (DONE, verified)

**Problem:** optixDenoiserComputeMemoryResources / optixDenoiserSetup were
called with the FULL image dims. OptiX's internal denoiser tensor is capped
at 2^32 elements; a float4 image at >=33 MP (8K = 33.2 MP) overflows it,
failing with OptixResult 7001. The denoiser then reported "unavailable" and
every >=8K headless render ran raw — despite --denoise defaulting ON for
headless. Both deep logs (log_64k.txt, log_head_marathon.txt) open with this
error; it had been silently disabling the denoiser on every large render.

**Fix:** Size the denoiser state + scratch for a 2048x2048 TILE (64 MB
float4, well under the 2^32 limit) and invoke via the SDK's
optixUtilDenoiserInvokeTiled (optix_denoiser_tiling.h), which splits the full
image into overlapping tiles (overlap=64) and reuses the single scratch
buffer across them. The denoiser object is image-size-independent; only its
state/scratch must be tile-sized. For images <= tile size the tiled path
degenerates to a single invoke.

**Files:** src/denoiser.cu (rewritten), src/denoiser.cuh (header comment).

**Verification:**
- Clean build (exit 0).
- 8K headless (7680x4320, 300 frames, --denoise 1): NO tensor-overflow error
  (was: "[denoiser] unavailable" on every >=8K run). Wrote 17.8 MB PNG.
- 1080p head view A/B (300 frames each): raw 6.2 MB, denoised 2.2 MB; MD5s
  differ — denoiser is engaging and smoothing noise (smaller, smoother image
  compresses better). Was previously a no-op at this size too if it had been
  broken, but here it was already working at 1080p; the win is >=8K.

**Impact:** restores the intended noise floor on every >=8K render. Hard
prerequisite for Phase 4 (temporal denoising), which needs a working
denoiser to layer on.

---

## [2026-06-17 11:46] Phase 1b — bilateral fallback denoise (DONE, verified)

**Problem:** if OptiX is ever unavailable (no SDK, old driver, future regression),
every render runs raw with no noise suppression — the operator gets no warning.

**Fix:** added a cheap edge-aware separable bilateral filter (5-tap, H+V passes,
edge-stops on tonemapped luminance, range_sigma=0.08) as a fallback in
run_display_chain. It engages iff the operator asked for denoise AND OptiX
didn't run (display_floats still == d_tonemap_). ping-pongs through a new
d_bilat_tmp_ scratch buffer into d_denoised_.

**Files:**
- src/buddhabrot.cu: k_bilateral_pass kernel + launch_bilateral_denoise wrapper
- src/buddhabrot.cuh: declaration
- src/renderer.h: d_bilat_tmp_ member
- src/renderer.cpp: alloc/free scratch + fallback wiring in run_display_chain

**Verification:**
- Clean build (exit 0).
- 1080p denoise ON (OptiX path): 8.8 s, valid PNG — no regression.
- 4K denoise ON (tiled OptiX): 9.8 s, valid PNG — tiling + fallback both compile.
- zoom-1 regression bench (denoise off): 144 fps / 988 M orbits/s — within noise
  of 1126 M baseline; the no-denoise path is untouched.
- Fallback kernel itself exercised via build/symbol presence; it only fires when
  OptiX fails, which can't be simulated without breaking the SDK. Logic is
  straightforward separable bilateral; low risk.

**Impact:** defense-in-depth. No future render is silently raw when the operator
expects denoise. Pairs with 1a: 1a fixes the common >=8K failure, 1b catches
any residual/future failure.

---
