# 03_FINAL_REPORT.md — one-page summary

## What shipped (merged to main, pushed to origin)

| Phase | Status | Outcome |
|-------|--------|---------|
| 1a OptiX tiling | DONE | Denoiser restored at ≥8K (was silently off on every large render) |
| 1b Bilateral fallback | DONE | Defense-in-depth: no future render silently raw |
| 2 Single-pass deposit | NEGATIVE | Reverted — projection-per-step cost ≈ saved iteration |
| 3a Warp-agg atomics | DEFERRED | Iteration dominates atomic (measured) |
| 3b Split u64→u32 | DEFERRED | Same — high effort, uncertain reward |
| 3c L2 persisting window | NEGATIVE | Reverted — fixed window wrong for moving viewport |
| 4 Temporal denoise | DEFERRED | Marginal over the histogram-space flywheel |
| 5 Diversity ring | DONE | +4.87pp deep-zoom coverage (91.09% → 95.96%) |
| 6a Fused tonemap | DONE | +1.4% zoom1 throughput, one fewer launch |
| 6b Display throttle | DONE | Compute prioritized during interaction |
| 6c Brent loosen | DONE | +50% at 500× (interior-orbit cost halved) |
| 6d Autotune blocks | SKIPPED | Already well-tuned for 4070 Ti SUPER |

## The headline finding

The "slow and noisy" complaint was substantially:
1. **The OptiX denoiser being silently broken at ≥8K** (Phase 1a) — a
   tensor-overflow bug disabled denoising on every large render, with no
   warning to the operator. This is the biggest single fix.
2. **The deep-zoom discovery-rate ceiling** (Phase 5) — the miner re-walked
   one crossing cluster instead of exploring distinct families.

It was NOT the iteration-count or atomic-width costs that both analyses led
with — those were measured and found not to be the binding constraint.

## Honest accounting

Two predicted throughput wins (Phase 2 single-pass deposit, Phase 3c L2
window) were negative results, caught by A/B measurement before shipping.
Two (Phase 3a/3b atomics) were deferred after probes showed iteration cost
dominates atomic cost at the measured regimes. The discipline of measuring
before shipping prevented two reverts from becoming regressions.

## Correctness

The v4 unbiased-weighting contract (w≡kHistScale, exact IS weights, MIS
balance heuristic) was verified intact after every change via the N_eff audit
(R N_eff exact == descaled count). No bias was introduced.

## Files changed (net, on main)

- `src/denoiser.cu` — rewritten for tiling (Phase 1a)
- `src/denoiser.cuh` — header comment updated
- `src/buddhabrot.cu` — bilateral kernel, fused tonemap, diversity ring,
  Brent loosen, ring-meta layout
- `src/buddhabrot.cuh` — new constants/decls
- `src/renderer.cpp` — bilateral fallback wiring, fused-path branch, display
  throttle, ring-meta zero sizing
- `src/renderer.h` — d_bilat_tmp_, frame_counter_ members
- `BUILD_LOG.md`, `EFFICIENCY_EVENTLOG.md`, `DEEPRESEARCH_SYNTHESIS.md` — docs

## Branch

`efficiency-overhaul` (4 commits) merged to `main` via fast-forward + a merge
commit reconciling origin's `buddhabrot_8k_blue.jpg` upload. Pushed to
origin/main (`71a3cd0..f837985`).
