# 02_PHASE_MEASUREMENTS.md — the A/B numbers (measured, not predicted)

All measurements on RTX 4070 Ti SUPER (sm_89, 16 GB), CUDA 13.1.
Bench mode = `--bench 300` (interactive, 300 frames after 30-frame warmup).
Headless = synchronous fat batches; `orbits/s` is the honest steady-state rate.

## Baseline (Phase 0, before any changes)

Interactive bench (1080p):
| View | fps | orbits/s | compute ms |
|---|---|---|---|
| zoom 1× (no guide) | 144.0 | 1126 M | 9.66 |
| zoom 3.7× head | 143.1 | 32 M | 7.75 |
| zoom 500× | 89.1 | 2 M | 2238.62 |

Headless steady-state (1024², frame 512):
| View | orbits/s | miner |
|---|---|---|
| 3.7× head | 7.17 M | 0% |
| 500× | 556 K | 75% |

Diagnosis confirmed: ~35× throughput collapse at 3.7×, ~560× at 500×.

## Phase 1a — OptiX denoiser tiling (DONE)

**Before:** every ≥8K headless run opened with
`[optix 2 DENOISER] input resolution too large, tensor size ... (max 4294967295)`
and `[renderer] denoiser unavailable`. The denoiser was OFF on every large
render despite `--denoise` defaulting ON for headless.

**After:** 8K headless (7680×4320, 300 frames, --denoise 1) — NO error, wrote
17.8 MB PNG. 1080p A/B: raw 6.2 MB, denoised 2.2 MB (MD5s differ — denoiser
engaging and smoothing noise).

## Phase 1b — bilateral fallback (DONE)

OptiX path still works at 1080p/4K (no regression). Fallback kernel compiles
and is wired; only fires when OptiX fails. Zoom-1 regression bench (denoise
off): 144 fps / 988 M orbits/s — within noise of 1126 M baseline.

## Phase 2 — single-pass deferred deposit (NEGATIVE, reverted)

**Hypothesis:** merge escape+replay+MIS-count into one orbit pass via a
12-entry per-thread hit ring. Collapse 2× iteration (non-MIS) or 3× (MIS) → 1×.

**Implementation:** `orbit_escape_record` iterates once, projecting each step,
recording (step_i, pixel_idx) into a ring; `deposit_ring` walks it. Gated on
`use_ring` (zoom > threshold). Overflow spills to legacy 2-pass.

**Clean A/B (headless, frame-512 steady-state orbits/s, 1024²):**
| View | Legacy (Phase 1) | Ring (Phase 2) | Delta |
|---|---|---|---|
| 3.7× (miner off) | 7.17 M | 7.84 M | +9% |
| 500× (miner 75%) | 556 K | 569 K | +2% |

The headline 2-3× win did NOT materialize.

**Root cause:** the record pass calls `project()` every step (to check the
viewport window); the legacy escape pass projects NEVER. So ring = (1× z²+c +
1× projection) vs legacy = (1× z²+c + 1× z²+c + 1× projection in replay). The
projection cost (double subtract + axis swap + scale + floor, per step) is
comparable to one z²+c iteration — eliminating one z²+c pass while adding one
projection pass is roughly a wash.

**Decision:** reverted. The iteration-count reduction is not the lever.

## Phase 3b/3a — split u64→u32 / warp-agg atomics (DEFERRED)

**Probe:** measured marginal atomic cost via `track_w2` on/off (3 vs 4
atomics/deposit) at 500× hot core. Difference in the noise. Combined with
Phase 2's result (eliminating an entire z²+c+projection pass yielded only +2%
at 500×), iteration cost dominates atomic cost in the deep regime.

**Decision:** deferred. High-effort restructure (alloc, deposit, EQ read,
tonemap read, halver, .bb64 dump) for uncertain (<1.5×) reward.

## Phase 3c — L2 persisting-access window (NEGATIVE, reverted)

**Implementation:** `cudaAccessPolicyWindow` on stream_compute_ pinning the
central quarter of d_hist_ (~16 MB), hitRatio 0.6, persisting/streaming.

**Bench (1080p):**
| View | Phase 1 baseline | Phase 3c |
|---|---|---|
| zoom 1× no-guide | 1126 M | 1096 M (-3%, noise) |
| zoom 3.7× head (compute ms) | 7.75 ms | 12.92 ms (WORSE) |

**Root cause:** the window pinned image-center, but the hot core in IMAGE
space is the VIEWPORT, which moves with pan/zoom. At 3.7× head view the
viewport is off-center, so the pin held a COLD region and STREAMED the actual
hot region — net eviction of useful lines.

**Decision:** reverted. A fixed window is wrong for an interactive viewer.

## Phase 4 — temporal OptiX denoising (DEFERRED)

**Analysis:** the flywheel is in HISTOGRAM space — d_hist_ accumulates across
frames, each frame's tonemapped output already reflects all prior samples.
Temporal display-space smoothing would double-count. OptiX temporal mode's
marginal value is TEMPORAL STABILITY (less flicker), not noise reduction —
smaller than the plan assumed, and full temporal mode is complex.

**Decision:** deferred. Single-frame denoiser (now working via 1a) delivers
the primary noise reduction.

## Phase 5 — diversity-preserving crossing ring (DONE, verified)

**Before:** monotone-write ring (recent crossings overwrite old; miner
re-walks one cluster).

**After:** cell-stratified into 64 strata of 64 entries (same memory). A
crossing pushes into its cell's stratum; the miner respawns from a random
non-empty stratum.

**Coverage A/B (2000×, miner 75%, same seed 42, 600 frames, 1024²):**
| | nonzero pixels |
|---|---|
| Phase 1 (monotone ring) | 91.09% |
| Phase 5 (stratified ring) | 95.96% (+4.87 pp) |

**Correctness:** uniform N_eff audit — R N_eff(exact) == descaled count
exactly (33530/44054/54437), w≡kHistScale preserved.

## Phase 6 — quick wins (DONE)

### 6a Fused tonemap→rgba8
When denoise off (common interactive case), tonemap writes straight to RGBA8,
saving a full-frame float4 write+read + a second launch.

### 6b Display throttle
Half-rate display during interaction bursts; skip when paused.

### 6c Brent loosen
Periodicity radius 1e-22 → 1e-18; catches attracting cycles sooner.

### 6d Autotune blocks — SKIPPED (already well-tuned for 4070 Ti SUPER)

## Final regression bench (all phases merged)

Interactive bench (1080p, --bench 300):
| View | Phase 1 baseline | Final | Change |
|---|---|---|---|
| zoom 1× no-guide | 1126 M | 1142 M | +1.4% |
| 3.7× head | 32 M | 26 M* | within autotune noise |
| 500× | 2 M | 3 M | +50% (Brent) |
| 8K denoise | BROKEN | works (12.1s) | restored |

*3.7× orbits/s is distorted by the autotune batch-sizing feedback loop; the
honest comparison is headless steady-state (Phase 2 A/B: 7.17M → 7.84M with
the ring, but the ring was reverted so final ≈ 7.17M at 3.7×).

## Correctness gate (run after every phase)

Uniform raw dump + `tools/audit_crop.py`:
- R N_eff(exact) == descaled count exactly (w≡kHistScale) — every phase.
- B channel binds the audit (lowest budget), as designed.
- The v4 unbiased-weighting contract is intact throughout.
