# 04_BASELINE_DIAGNOSIS.md — where "slow and noisy" actually lived

**The original read-only diagnosis, grounded in the code and run logs.** This
is what the GLM instance found before any edits, and what the plan was built
from. Retained verbatim because it explains *why* each phase was attempted.

## 1. The deep/slow regime is ~100× slower than uniform — and it's not the miner

From the logs:
- **64K whole-figure** (`log_64k.txt`): ~870–960M orbits/s, miner=0%. Fast.
- **8K head marathon** (`log_head_marathon.txt`, scale 0.5446 ≈ 3.7× zoom):
  ~5–11M orbits/s, miner=0%, b=7.48e-01.

A ~100× throughput collapse at a mere 3.7× zoom. Two causes:

**(a) Every orbit is iterated 2× (or 3×) because of the escape-then-replay
split.** `orbit_escape` computes every z_n but throws them away.
`orbit_replay_deposit` recomputes the entire orbit to project + atomicAdd.
For a 5000-step boundary orbit that's 10,000 iterations, half redundant. When
MIS is active, crossing orbits pay two replays (count + deposit) = 3×.

**(b) Guiding concentrates on long-orbit cells.** The view map targets the
boundary/head region, whose orbits are exactly the long ones. BUILD_LOG and
GIGARENDER_REVIEW both measure guided throughput at "5–10 M/s — two orders
down."

The miner does NOT engage until `zoom > 50` (`renderer.cpp:514`). So the
entire 2–50× zoom band gets neither miner help nor cheap orbits.

## 2. The OptiX denoiser is silently broken at 8K+ — exactly where noise is worst

Both deep logs open with:
```
[optix 2 DENOISER] input resolution too large, tensor size ... (max 4294967295)
[renderer] denoiser unavailable
```
`denoiser.cu:80-84` calls `optixDenoiserComputeMemoryResources` on the full
image; OptiX's internal tensor limit is 2³² elements, so ≥33 MP (8K = 33.2 MP)
fails. `main.cpp:282` sets denoise ON by default for headless. So the operator
believes every 8K/16K still is denoised; in reality none are.

## 3. The deposit path pays full-cost uint64 atomicAdd per channel per step

`buddhabrot.cu:258-261` does up to 4 `atomicAdd` on `unsigned long long` per
in-viewport step. 64-bit atomics are markedly slower than 32-bit on Ada
(DEEPRESEARCH §1.7). With kHistScale = 2^30 and λ ≥ 0.05, a single deposit
can reach ~2^33-2^35, so a naive drop to u32 would overflow. The documented
fix — split lo/hi 32-bit accumulators with periodic carry — keeps the fast
32-bit atomic on the hot path. Not present.

## 4. Lower-impact but real
- Hardcoded launch geometry (blocks=1024, tpb=256) — fine on 4070 Ti SUPER.
- Brent periodicity check (`1e-22f` radius) — tight; near-boundary interior
  orbits can run long before bailing.
- Display chain runs every frame even when paused.

## What the diagnosis predicted vs. what measurement showed

| Diagnosis claim | Measured outcome |
|---|---|
| Escape-then-replay 2×/3× iteration is the bottleneck (§1a) | **Wrong** — projection-per-step cost ≈ saved iteration (Phase 2 negative) |
| 64-bit atomics are the bottleneck (§3) | **Wrong at measured regimes** — iteration dominates atomic (Phase 3b deferred) |
| Denoiser broken at ≥8K (§2) | **Correct** — Phase 1a, the headline fix |
| Discovery-rate ceiling (implied by §1 + BUILD_LOG) | **Correct** — Phase 5, +4.87pp coverage |

The diagnosis was right about the noise/coverage problems and wrong about the
throughput bottleneck. Measuring before shipping is what separated the two.
