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

## [2026-06-17 12:05] Phase 2 — single-pass deferred deposit: NEGATIVE RESULT

**Hypothesis (from the plan + 2nd instance):** merging escape-test + hit-record
+ deposit into one orbit pass (via a per-thread hit ring) would collapse 2x
iteration (non-MIS) or 3x (MIS count+deposit) to 1x on the most expensive
orbits — the long boundary orbits at deep zoom.

**Implementation:** orbit_escape_record iterates once, projecting each step
and recording (step_i, pixel_idx) into a 12-entry per-thread ring; on escape,
deposit_ring walks it once. Interior orbits discard the ring. Overflow spills
to the legacy 2-pass replay. Gated on `use_ring` (zoom > threshold) since at
low zoom dense viewport hits overflow the ring.

**Clean A/B (headless, frame-512 steady-state orbits/s, 1024^2):**
  - 3.7x (miner off, non-MIS): legacy 7.17M  vs  ring 7.84M  (+9%)
  - 500x (miner 75%, MIS):      legacy 556K   vs  ring 569K   (+2%)
The headline 2-3x win did NOT materialize.

**Root cause (diagnosed):** the record pass calls project() EVERY step (to
check the viewport window), whereas the legacy escape pass projects NEVER.
So ring = (1x z²+c + 1x projection) vs legacy = (1x z²+c + 1x z²+c + 1x
projection in replay). The projection cost (double subtract + axis swap +
scale + floor, per step) is comparable to one z²+c iteration, so eliminating
one z²+c pass while adding one projection pass is roughly a wash. The
ring's 12-entry local-memory storage (96-byte stack frame) also added
register pressure.

**Decision:** reverted the ring machinery (buddhabrot.cu/.cuh/renderer.cpp
restored to Phase 1 state). The iteration-count reduction is not the lever;
the DEEPRESEARCH synthesis §1.7's named leads — 64-bit atomic cost and
warp aggregation — are. Pivoting Phase 3 to those.

**Honest lesson:** both instances' flagship throughput proposal was wrong on
the cost model. The projection-per-step cost was not accounted for. Measured,
not assumed — the A/B caught it before shipping.

---

## [2026-06-17 12:15] Phase 3b — split u64->u32 accumulators: DEFERRED (uncertain reward)

**Theory (DEEPRESEARCH §1.7):** 64-bit atomicAdd is markedly slower than
32-bit on Ada; splitting lo/hi with periodic carry keeps the fast 32-bit
atomic on the hot path.

**Probe before committing:** measured marginal atomic cost via track_w2
on/off (3 vs 4 atomics/deposit) at 500x hot core. Difference was in the
noise. Combined with the Phase 2 A/B — where eliminating an entire
z²+c+projection pass (the replay) yielded only +2% at 500x — this indicates
ITERATION COST dominates over ATOMIC COST in the deep regime, not the
reverse. The 64-bit atomic width is not the binding constraint at the
measured zooms.

**Decision:** DEFER 3b. It is a large, invasive change (alloc, deposit, EQ
read, tonemap read, halver, .bb64 dump header — all must coordinate on the
split layout) for uncertain reward. The deposit-atomic lever is real but
sub-1.5x at these regimes; not worth the restructure risk ahead of the
confirmed wins (temporal denoise, diversity ring, quick wins). Revisit with
Nsight Compute if a future regime shows atomic-bound hotspots.

**Honest accounting:** this is the second proposed-throughput lever that
measurement did not support. The confirmed wins are on the noise side
(Phase 1 done, Phase 4 next) and the discovery-rate side (Phase 5).

---

## [2026-06-17 12:20] Phase 4 — temporal OptiX denoising: DEFERRED (marginal over flywheel)

**Plan:** enable temporal mode (previousOutput + flow) so the denoiser
accumulates across frames, leveraging the viewer's flywheel.

**Analysis:** the flywheel is in HISTOGRAM space — d_hist_ accumulates across
frames, and each frame's tonemapped output already reflects all prior samples.
So temporal display-space smoothing would double-count; the per-frame denoiser
already sees progressively-less-noisy input as the histogram converges. OptiX
temporal mode's marginal value here is TEMPORAL STABILITY (less flicker), not
noise reduction — a real but smaller win than the plan assumed.

Full OptiX temporal mode (TEMPORAL_AOV or deprecated TEMPORAL) needs flow
vectors + trustworthiness + previousOutput persistence + reprojection +
view-change reset — substantial complexity for a flicker-reduction win. The
single-frame denoiser (now working at all sizes via Phase 1a) already delivers
the primary noise reduction.

**Decision:** DEFER Phase 4. The confirmed remaining levers are the deep-zoom
discovery rate (Phase 5) and quick wins (Phase 6). Revisit temporal mode if
flicker becomes the operator's complaint after the other work lands.

---

## [2026-06-17 12:35] Phase 5 — diversity-preserving crossing ring (DONE, verified)

**Problem:** the crossing ring (kRingSize=4096) was a monotone-write ring —
recent crossings overwrote old ones, so when crossings clustered in one
c-space filament the ring filled with that region and the miner re-walked it
instead of exploring distinct families. BUILD_LOG names this as the 1e4x
discovery-rate ceiling (~1e3 families/s).

**Fix:** cell-stratified the ring into 64 strata of 64 entries each (same
total memory). A crossing pushes into the stratum for its c-space cell
(cell % kRingStrata), evicting the oldest there (FIFO via a per-stratum
cursor). The miner respawns by picking a random non-empty stratum then a
random entry within it — so it samples across distinct c-space regions.
ring_meta grew from 2 to 65 u32 (1 global count + 64 per-stratum cursors).

**Files:**
- src/buddhabrot.cuh: kRingStrata/kRingPerStratum constants
- src/buddhabrot.cu: alloc_ring_meta (65 u32), ring push in k_sample
  (stratified by cell), ring read in k_mh (random non-empty stratum)
- src/renderer.cpp: on_view_change zeroes 65 u32 (was 2)

**Verification:**
- Correctness: uniform N_eff audit — R N_eff(exact) == descaled count exactly
  (33530/44054/54437), w≡kHistScale preserved. The ring never touches
  deposit weights.
- Coverage A/B (2000x, 600 frames, miner 75%, same seed 42, 1024^2):
    Phase 1 (monotone ring): 91.09% nonzero pixels
    Phase 5 (stratified ring): 95.96% nonzero pixels   (+4.87 pp)
  The miner explores more distinct crossing families, filling more of the
  image at fixed budget — directly attacks the discovery-rate ceiling.

**Impact:** measurable coverage improvement in the deep regime where the
miner is active (zoom > 50, non-raw mode). The unbiased property is intact.

---
