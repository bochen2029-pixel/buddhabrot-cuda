# 01_PLAN_SYNTHESIS.md — the cross-instance plan that was executed

**Date:** 2026-06-17. Produced by the GLM instance from two independent
read-only analyses of the Buddhabrot CUDA renderer, reconciled into a single
executable plan.

## How this plan was built

The operator asked two instances to independently read the codebase and
propose a rendering-efficiency plan (read-only). Both produced phased plans.
This document is the synthesis: where they agreed, where they disagreed, and
the adjudicated plan that was actually executed.

## Cross-instance reconciliation

### Agreed (high confidence, both instances)
- **Single-pass deferred deposit** (collapse escape→replay→MIS-count into one
  orbit pass + a short ring walk). Both flagged the same code
  (`buddhabrot.cu:232-293, 493-515, 610-631`).
- **Split u64→u32 lo/hi accumulators, warp-aggregated atomics, L2 hot-core
  pinning** (DEEPRESEARCH §1.7).

### The second instance caught three things the GLM instance missed
1. **Temporal OptiX denoising** (`temporalModeUsePreviousLayers=0`,
   `denoiser.cu:146`) — wastes the flywheel. Strong interactive-noise lever.
2. **Diversity-preserving crossing ring** — the monotone-write ring
   (`buddhabrot.cu:522-524`) lets the miner re-walk one family; cell-stratifying
   it attacks the ~1e3/s discovery-rate ceiling that BUILD_LOG names as the
   1e4× speckle cause.
3. **Quick wins:** fuse `k_tonemap`+`k_float4_to_rgba8`, incremental EQ,
   display-chain throttling during gestures.

### The GLM instance caught one thing the second instance missed — load-bearing
- **The OptiX denoiser is silently broken at ≥8K.** Both deep logs open with
  `denoiser unavailable` (OptiX tensor limit 2³², `denoiser.cu:80-84`), yet
  `main.cpp:282` defaults denoise **ON** for headless. Every 8K/16K still has
  been rendered raw. `optix_denoiser_tiling.h` is already `#include`d but never
  called. **This means the second instance's temporal-denoise proposal is a
  no-op until the tiling fix lands** — the fix is a prerequisite, not a peer.

## The adjudicated plan (what was set out to do)

### Phase 0 — Profile & gate (no code)
Nsight/bench baseline at the 3.7× head view and 1e4× view.

### Phase 1 — Restore the noise floor (the denoiser)
- **1a.** Tiling fix for OptiX at ≥8K via `optixUtilDenoiserInvokeTiled`.
- **1b.** Bilateral fallback in the display chain.

### Phase 2 — Headline throughput: single-pass deferred deposit
Collapse 2-3× iteration → 1× on the most expensive orbits.

### Phase 3 — Deposit-path atomics
- 3a. Warp-aggregated atomics.
- 3b. Split u64→u32 lo/hi.
- 3c. L2 persisting-access window.

### Phase 4 — Interactive noise: temporal denoising (gated on 1a)

### Phase 5 — Deep-zoom discovery rate: diversity ring

### Phase 6 — Quick wins
Fuse tonemap, incremental EQ, throttle, Brent, autotune.

### Phase 7 — Park (design docs only)
Multi-reference perturbation, per-pixel variance-guided sampling.

## What actually happened (spoiler for the reader of the plan)

The plan was executed, but **measurement overrode prediction** at several
points. See `EFFICIENCY_EVENTLOG.md` and `02_PHASE_MEASUREMENTS.md` for the
ground truth. Two predicted wins (Phase 2, Phase 3c) were negative results;
three phases (3a, 3b, 4) were deferred after probes showed the predicted lever
wasn't the binding constraint. The confirmed wins were on the noise side
(Phase 1) and the coverage side (Phase 5) — not the throughput side the plan
led with.
