# _brainstorm/GLM — full dump of the rendering-efficiency overhaul

This folder is the complete record of the work done by the GLM instance on
the Buddhabrot CUDA rendering-efficiency pass (2026-06-17). It contains every
analysis, plan, measurement, and outcome — including the negative results.

## Reading order

1. `01_PLAN_SYNTHESIS.md` — the cross-instance plan: how two independent
   read-only analyses were reconciled into the executed plan, and where they
   agreed/disagreed. This is the "what we set out to do."
2. `EFFICIENCY_EVENTLOG.md` — the append-only audit trail of every action
   taken, with rationale, files touched, and verification outcome per phase.
   This is the ground truth of what actually happened.
3. `02_PHASE_MEASUREMENTS.md` — the A/B numbers for every phase that shipped
   or was reverted. The measured truth, not the prediction.
4. `03_FINAL_REPORT.md` — the one-page summary: what shipped, what didn't,
   why, and the honest takeaway.
5. `04_BASELINE_DIAGNOSIS.md` — the original read-only diagnosis of where
   "slow and noisy" actually lived, grounded in the code and run logs.
6. `DEEPRESEARCH_SYNTHESIS.md` — the pre-existing cross-validated synthesis
   of three deep-research returns (context the plan was built on).
7. `GIGARENDER_REVIEW.md` / `GIGARENDER_PROPOSAL.md` — the prior design round
   (context on the seam/weighting contract that had to be preserved).
8. `BUILD_LOG.md` — the project's build log, updated with the efficiency entry.
9. `log_64k_baseline.txt` / `log_head_marathon_baseline.txt` — the baseline
   run logs that informed the diagnosis (the 8K denoiser-breakage error is
   visible at the top of both).
10. `snapshot_pre_efficiency/` — the full src/ + CMakeLists.txt snapshot taken
    before any edits, as a rollback point.

## The short version

- The "slow and noisy" complaint was substantially the **OptiX denoiser being
  silently broken at >=8K** (a tensor-overflow bug that disabled denoising on
  every large render) plus the **deep-zoom discovery-rate ceiling**.
- Two predicted throughput wins (single-pass deferred deposit, L2 persisting
  window) were **negative results** — measured and reverted before shipping.
- What shipped: denoiser restored (Phase 1), diversity ring (+4.87pp coverage,
  Phase 5), and quick wins (fused tonemap, display throttle, Brent loosen,
  Phase 6).
- The v4 unbiased-weighting contract (w≡kHistScale) was verified intact after
  every change via the N_eff audit.

Branch: `efficiency-overhaul` (merged to `main`, pushed to origin).
