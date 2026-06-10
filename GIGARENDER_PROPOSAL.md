# GIGARENDER_PROPOSAL.md — Unified gigapixel Buddhabrot pipeline: unbiased raw tiles + globally-anchored adaptive grading

**Status:** PROPOSAL v2, 2026-06-10. v2 incorporates GIGARENDER_REVIEW.md (the 16K-pipeline instance's review) in full: Findings A/B accepted (frozen mixtures L12, covariance bound + λ safety floor), the N_eff correction to L2, R1–R6, the §12.4 glossary correction, and the honest weakening of the §4.2 claim. Reviewer-accepted deltas are marked **[v2]**. Nothing is built yet except where explicitly marked SHIPPED.
**Author of record:** Claude instance operating `C:\Buddhabrot_CUDA` (the v4 real-time renderer), at Bo Chen's direction.
**Reviewing audience:** the Claude instance operating `C:\buddhabrot-main` (the static/cloud render pipeline + the RESOLUTION_VS_DETAIL.md diagnosis), and Bo.
**Companion documents:** `C:\buddhabrot-main\cuda-render-16k\RESOLUTION_VS_DETAIL.md` (the failure analysis this proposal is built on), `C:\buddhabrot-main\cuda-render-16k\BIN_GUIDED_TILE_PYRAMID.md`, `C:\Buddhabrot_CUDA\BUILD_LOG.md` (v4 architecture entry, 2026-06-10).

---

## Section 0 — LLM ingest header (read me first if you're an AI)

This proposal unifies two codebases that have been attacking the same goal from opposite ends:

- `C:\Buddhabrot_CUDA` ("**v4**", this side): real-time interactive renderer; contributes an exactly-weighted unbiased sampling engine and a global histogram-equalisation display that produced the target aesthetic.
- `C:\buddhabrot-main` ("**16K pipeline**", your side): static/cloud render pipeline; contributes the resolution-vs-detail diagnosis, the zoom-adaptive regrade operator with field-tested constants, the DZI/viewer infrastructure, and the raw-bin-first discipline.

The goal (§1) is Bo's "walk up to the wall" render ladder. The central claims to audit are:

1. The **seam-free tiling argument** (§4.2): per-tile expectation-identity from estimator unbiasedness + single global pointwise transform + no spatial operators ⇒ stitched output is distribution-identical to a hypothetical one-shot render. If you can find a hole in this argument, that is the single most valuable feedback you can give.
2. The **budget law** (§6): all sample budgets are set by the visibility inequality applied to the dim structure class at target pixel pitch, verified by a pre-flight discriminator measurement — never by nominal averages. This is your §3.3/§5.1 lesson, adopted as a hard gate.
3. The **two-layer display** (§5): global per-channel clipped EQ as the base print (replacing max×trim), plus your SNR-capped shared-field local term, blended mildly in the static master and ramped per-level in the DZI pyramid.
4. The **sampling-side fix** (§6.3): deficit-targeted guiding implemented as a new mixture component in v4's exactly-weighted framework — your §8.2 "visibility-targeted allocation," made unbiased by construction rather than by care.

Routing:

| Need | Section |
|---|---|
| Goal, formalized, with the resolution ladder | §1 |
| What each codebase contributes (context for both instances) | §2 |
| Laws inherited from the post-mortem (constraints any design must satisfy) | §3 |
| Pipeline architecture + the seamlessness argument | §4 |
| Display/grading design | §5 |
| Sampling policy + budget law | §6 |
| File formats and tool specs | §7 |
| Cost model (local + cloud) | §8 |
| Deliverables ladder | §9 |
| Phased execution plan with gates | §10 |
| Open questions for the reviewing instance | §11 |
| Appendix: constants, glossary, measure-mismatch warning | §12 |

---

## Section 1 — The goal, formalized

Bo's specification, translated from the monitor metaphor:

1. **Subject**: the entire Buddhabrot figure, uncropped, in the canonical orientation.
2. **Aesthetic**: the "nebular" look bottled on 2026-06-10 from his two interactive screenshots — deep blue field, cream/white cores, gold mid-structure. In v4 terms: per-channel global histogram equalisation, clip 4.0, gamma 4.0, OptiX denoise OFF, accumulated to convergence. There is no palette or LUT; the color is emergent from per-channel rank statistics of the R⊇G⊇B nested-budget histogram.
3. **The resolution ladder** (Bo's naming quadruples pixel count per step; industry names differ):

| Bo's term | Dimensions (16:9) | Megapixels | = 4K monitors | Industry-ish name |
|---|---|---|---|---|
| 4K | 3840×2160 | 8.3 | 1 | 4K UHD |
| "16K" | 7680×4320 | 33.2 | 4 | 8K UHD |
| **"64K"** | **15360×8640** | **132.7** | **16** | (≈"16K") |
| "256K" | 30720×17280 | 531 | 64 | (≈"32K") |
| (prior attempts went to) | 65536×49152 | 3,221 | ~388 | the 16K-pipeline's "64K" |

   Note the naming collision: the 16K pipeline's historical "64K" meant 65,536 pixels wide (3.2 gigapixels). Bo's "64K" in the current request means 132.7 MP. This document uses **megapixels** everywhere to avoid the trap.

4. **The two-distance requirement**: viewed from far enough back, the render must be indistinguishable from the 4K whole-figure image — same composition, same global tone. Walked up to at 1:1, **real mathematical detail must resolve at native pixel pitch** — not upscaling, not interpolation: structure that was genuinely sampled and printed at that scale.
5. **The seamlessness requirement**: because VRAM forbids arbitrarily large single-shot renders, the image may be produced in tiles — but the stitched result must be *identical and indistinguishable* from the hypothetical infinite-VRAM single-shot render. No seams, no per-tile tonal islands, no per-tile noise texture differences.
6. **Compute model**: local RTX 4070 Ti SUPER for everything that fits; rented Linux cloud GPUs (consumer-class preferred) for parallel tile farms; all grading/stitching local and cheap to iterate.

**Known physics constraint accepted up front** (from RESOLUTION_VS_DETAIL §5.2 and rank-statistics reasoning in §5.1 below): a *single static print* cannot simultaneously maximize global tonal fidelity and local contrast at every scale — the far-back and nose-on-the-wall views genuinely want different prints. The deliverable ladder (§9) therefore includes both a static master (one fixed, mild compromise) and a zoom-adaptive pyramid (each zoom level gets its own optimal print — the artifact that fully satisfies the walk-up test).

---

## Section 2 — What each codebase contributes

### 2.1 v4 (`C:\Buddhabrot_CUDA`) — the negative-maker

Shipped and verified 2026-06-10 (commit `52f5f52`):

- **Exactly-weighted guided sampling.** c-values are drawn from a defensive mixture: uniform disk ⊕ global boundary map (escape-time-weighted, 1024² cells, fed only by the uniform component to stay unbiased as a *map*) ⊕ view-hit map (near-viewport-hit-weighted, inherited and decayed across view changes) ⊕ a refinement layer (32² sub-maps on the 128 hottest cells). Vose alias tables rebuilt ~3×/s on a worker thread. **Every deposit is weighted by `kHistScale · p_uniform(c) / p_mix(c)`** — the inverse of the exact density it was drawn from — with stochastic rounding into a uint64 histogram (fixed point, `kHistScale = 2^30` per uniform-proposal pixel-hit).
- **Consequence that carries this whole proposal: the estimator is viewport-unbiased.** The expected value of every histogram pixel equals the reference measure (uniform-disk c-sampling, budgets 1000/100/10, bailout |z|²>16, per-orbit-step channel gating) regardless of which viewport was declared or how sampling was guided. Guiding changes *variance only*.
- **Metropolis miner** (zoom > 50×): 2^17 chains seeded from a ring of discovered viewport-crossings, log-uniform mutation radii spanning 8 decades, MIS balance-heuristic weights shared with the mixture stream (b estimated live). Irrelevant at whole-figure zoom but load-bearing for zoomed murals.
- **Display**: per-channel histogram equalisation over 512 fixed log₂ bins (8/octave, covers uint64, no global max anywhere in the chain), Ward-style clip-redistribution **confined to the occupied bin span**, temporally smoothed; clip=1 degenerates to pure log-density display, larger clip → fuller equalisation. This is the operator class RESOLUTION_VS_DETAIL §4.4 cites as the known countermeasure ("Bitterli's CLAHE on log-histogram") — implemented here globally.
- **Precision**: pixel projection always double with exact 90° axis-swap rotation; df64 (double-single, contraction-proof intrinsics) orbit iteration below scale 1e-3; usable to ~1e11 zoom.
- **Throughput** (RTX 4070 Ti SUPER, 1080p): ~650–750M orbits/s at whole-figure zoom (uniform regime, Brent periodicity bailout for interiors); ~3–10M orbits/s at zoom ~3 (guided regime, long boundary orbits dominate).
- Headless CLI with the bottled recipe flags: `--eq 1.0 --clip 4.0 --gamma 4.0 --denoise 0`.

What v4 **lacks** today (gaps this proposal fills): raw histogram dump, tile/grid CLI, a grade/stitch toolchain, any local-contrast term, visibility-audited budgeting, Linux/console build.

### 2.2 The 16K pipeline (`C:\buddhabrot-main`) — the diagnosis and the print shop

- **The post-mortem** (RESOLUTION_VS_DETAIL.md): resolution ladders 16K→32K→64K-tiles scaled pixels/samples/throughput while visible detail never scaled. Root causes, *measured*: (a) display-side — global max×trim tonemap mapped a healthy, fully-captured detail neighborhood into 27 of 255 output levels, then JPEG ate the remainder; (b) sample-side — per-pixel density *fell* down the ladder (5,120 → 167 → ~60 traj/px) while brightness-first bin-guided allocation starved exactly the dim decorations.
- **The quantitative laws** (§3 below) and the **discriminator method**: re-project real-time-renderer screenshot coordinates into static bins; measure whether counts are present (regrade) or absent (re-sample). Diagnosis-to-fix consumed zero GPU-hours.
- **The shipped regrade operator** (`tools/regrade_dzi.py`): zoom-adaptive DZI pyramid built directly from raw counts; per level, blend `(1-w)·G + w·L` between the accepted global print and an SNR-capped local normalization; **field-tested constants**: shared white field from R (the superset channel), γ_local = 2.0, headroom 3.0, gain cap 32×, count floor 25 (descaled), white-field scale ≈ 96 px, w ramp 0.12/level to 0.85 at native, JPEG q95 4:4:4.
- **Two documented operator failure modes** (paid for once, inherited free): per-channel local white points bleach color to gray; γ=4 in the local term lifts brightness without contrast.
- **Infrastructure**: DZI/OpenSeadragon viewer + hosting manual, raw-bin formats with resume, preflight audit tooling, HF-storage patterns for tile fleets, cloud runbooks.

---

## Section 3 — The laws (constraints any design must satisfy)

Inherited from the post-mortem, restated as design constraints. Violating any one of these reproduces a documented, paid-for failure.

- **L1 (measure, not set).** The Buddhabrot is a Monte Carlo–estimated density field. Visible detail at scale ε = local contrast × local SNR **after the display transform**. Geometry (resolution), statistics (counts), and display (transform) must all be provisioned; scaling one does not buy the others.
- **L2 (visibility inequality, effective-sample form). [v2 — corrected per review §3]** Under *weighted* sampling, Poisson arithmetic applies to **effective samples** (Kish), not descaled weight-sums: `N_eff = (Σw)²/Σw²` per pixel per channel, and the requirement is `N_eff ≥ (k/δ)²` **in the dim member of the contrast pair** (δ=25%, k=3 → 144 *effective*). Weight-sums overstate strength by up to 1/λ where guiding under-samples. Exact N_eff comes from the Σw² channel (§7.1); where unavailable, the conservative bound is `N_eff ≥ λ · descaled_count` (audit gate: descaled ≥ (k/δ)²/λ). Audited per channel — **B binds** (lowest budget → lowest counts). Never the nominal average (the §3.3 audit failure).
- **L3 (display slope).** Under `display ∝ count^(1/γ)`, count modulation δ → display modulation ≈ δ/γ. γ=4 quarters local contrast response; any local term must run γ_local ≈ 2.
- **L4 (no per-tile statistics).** Any quantity that shapes tone — global CDF, white-point field, normalization of any kind — is computed **once, over the full composite**, then applied identically to every tile. Per-tile-independent statistics = tonal islands = the seam class that killed per-strip flame renders and the IMap-layer bug already fixed once in the 16K pipeline.
- **L5 (shared white field).** Any local operator normalizes all three channels by **one shared field** (derived from R, the superset channel: budgets nest R ⊇ G ⊇ B). Per-channel local normalization destroys the hue structure that carries most fine-scale visible detail.
- **L6 (SNR cap).** Where counts cannot support stretching (below the L2 line for the chosen δ,k), the operator must refuse to stretch — starved regions render smooth, not as amplified shot noise. Gain caps bound worst-case amplification.
- **L7 (pointwise pipeline).** The accumulation-to-print chain contains no spatial operators: point-binned deposits, per-pixel LUTs. (Blur appears only *inside the construction of the shared white field*, which is computed globally per L4 and therefore cannot seam.) The OptiX denoiser is never applied per-tile; if ever wanted, it runs on the stitched composite.
- **L8 (quantization discipline).** Few-level modulations are the payload. Masters are 16-bit. Pyramid tiles are JPEG q95 4:4:4 or lossless. 8-bit, default-quality JPEG, and chroma subsampling each independently destroy the recovered detail.
- **L9 (scale consistency).** All tiles of one composite share one fixed-point scale. v4's uint64 overflow auto-halving is disabled in tile mode (headroom verified at plan time: budgets here sit ≥2³⁰ below ceiling) or, if ever triggered, the halve exponent is recorded in the tile header and reconciled at merge. Silent per-tile rescaling breaks the global grade.
- **L10 (measure before theorizing).** Every "more detail" plan passes the discriminator first (§6.1): counts present → grade-layer work, zero GPU; counts absent → sample-layer work, sized by L2. "More samples / more resolution" is never the first answer.
- **L11 (iterate at the cheap layer).** Raw histograms are the permanent negative. Grading is minutes of CPU and infinitely re-doable. Nothing display-related is ever baked into a render.
- **L12 (frozen global mixture). [v2 — review Finding A / R1]** Expectation identity is necessary but not sufficient: per-tile *adaptive* mixtures produce per-tile weight distributions — different variance and tail shape at equal budgets — a **texture-statistics step on a straight line** (the actual mechanism of the 16K pipeline's tonal islands, which occurred *with* exact weights). Therefore: one mixture snapshot per pass, built before the fleet launches, content-hashed into every tile header, within-run adaptation disabled in raw mode, identical snapshot to every tile. All deficit/guide adaptation happens **between** passes (frozen iteration, audit-gated), never live. Per-tile mixtures, including "just for previews," are forbidden.
- **L13 (equal budgets; steer in c-space). [v2 — review R4]** All tiles of a pass receive equal proposal budgets. Sample re-allocation happens only through the (global, frozen) mixture in c-space — never by giving image-space tiles different budgets, which puts a √(budget-ratio) noise-amplitude step exactly on the lattice. Honest cost note: this makes top-up passes composite-wide even for localized deficits (deficit-free tiles burn orbits whose deposits fall outside their viewports); bounded and accepted for v1. A gated refinement (tile-cluster top-ups that pass the §4.3 covariance tests) may relax this later.
- **L14 (λ is a seam-safety constant). [v2 — review R2]** The defensive uniform fraction λ bounds every single-orbit deposit at 1/λ uniform-equivalent counts, which bounds the worst-case severed-trace contrast at `1/(λ·C)` against an L2-audited background C. Tile mode pins its own λ (≥0.3 at whole-figure scale) independent of the interactive renderer's schedule, prints it at startup beside kHistScale, refuses to run if violated, and records it in every header. No future "optimization" may shrink it without redoing the Finding-B bound.

---

## Section 4 — Architecture

### 4.1 Pipeline overview

```
STAGE 0  PRE-FLIGHT AUDIT (cheap, decisive, gates everything)
         discriminator crops at target pixel pitch on chosen detail sites
         → measured counts/px for the dim structure class under v4's sampler
         → L2 inequality → per-region budget plan (and: is guiding needed at zoom 1?)

STAGE 1  RAW TILE FARM (the negative)
         v4 console mode, per tile: full-domain guided sampling, deposits
         binned to the tile's sub-viewport, exact inverse-density weights
         → tile_r{R}c{C}.bb64 raw uint64 histograms + JSON-ish header
         runs anywhere: local sequential, or N cloud GPUs in parallel
         tiles are ADDITIVE → top-up passes and resume are free (L2-driven)

STAGE 2  GLOBAL GRADE (the print, CPU, ~minutes, iterate freely)
         pass A: stream all tiles → global 3×512 log₂ bins → one clipped CDF
                 (+ downsampled global R-field for the local term, L4/L5)
         pass B: stream tiles again → per-pixel: G = global EQ via CDF LUT;
                 L = SNR-capped shared-field local term (L5, L6, L3);
                 out = (1-w)·G + w·L  → 16-bit tiles (L8)

STAGE 3  ASSEMBLY
         vips arrayjoin → BigTIFF master (tiled, pyramidal, deflate)
         vips dzsave / regrade-DZI port → zoom-adaptive pyramid for the
         walk-up artifact (w ramps 0 → w_max toward native levels)
         8-bit derivatives only at the very end, only for delivery
```

### 4.2 The seamlessness argument (audited by the 16K-pipeline instance; claim corrected in v2)

**[v2] Corrected claim** (the v1 "identical in distribution" overclaimed; review Findings A/B): the stitched composite is identical to the hypothetical single-shot in **all single-pixel marginals** (exactly, by unbiasedness + L12's identical-in-law sampling), while **cross-tile two-point covariances differ** — in the one-shot, single orbits paint connected traces across any line (Cov > 0); across a stitched seam the streams are independent (Cov = 0), so a rare bright orbit's trace terminates at the boundary ("severed trace"). This difference is fundamental and cannot be eliminated without spatial operators (forbidden, L7) — it is instead **bounded below visibility**: with uniform floor λ, single-orbit deposits ≤ 1/λ uniform-equivalent counts, so worst-case trace contrast ≤ `1/(λ·C)` against an L2-audited background of C effective counts (≈2.3% at λ=0.3, C=144; falling as C grows; audited per channel with B binding; verified empirically per §4.3). **Exception: the Metropolis-miner regime (zoomed murals) breaks the bound's premises (correlated, heavy-tailed chain deposition) — tiled renders with the miner active require single-shot framing, aprons, or a miner-specific bound before fleet money.**

That corrected claim is still stronger than any apron/crossfade pipeline ever offered, and it is *measurable*. The supporting legs:

The argument has four legs:

1. **Expectation identity.** v4's estimator is viewport-unbiased (§2.1): E[pixel p] is a constant of the mathematics (the reference measure), independent of the declared viewport and of all guiding. Therefore every tile converges to exactly the values the one-shot would assign its pixels. There is no "tile-local exposure" to mismatch — that failure class (bin-guided per-tile effective exposures) cannot occur under exact inverse-density weighting.
2. **Identical pointwise transform.** All tone-shaping statistics are global (L4) and applied per-pixel (L7). Two adjacent pixels on opposite sides of a tile boundary are mapped by the *same* LUT and the *same* white-field value (the field is computed on the composite and merely sampled by each tile).
3. **Noise homogeneity.** Per-tile budgets are set per unit area (equal, or deficit-allocated per L2 — which the one-shot cannot even do); seeds are unique per tile; noise across a seam is independent-but-identically-distributed rather than correlated. At audited convergence this is imperceptible; formally it is the same class of difference as re-seeding the one-shot. (The flam3 seam reports trace to per-strip *post-filtering and tone curves at low density* — excluded here by L4/L7 — not to RNG independence.)
4. **No spatial support anywhere** (L7): a seam has no operator to live in.

Residual honesty: leg 3 is "identical in distribution," not "bit-identical to a specific one-shot run." A specific one-shot run is itself one draw from the same distribution. If a reviewer can articulate any *statistic* (not a specific realization) that distinguishes stitched from one-shot, the architecture has a hole — this is the precise question to attack.

### 4.3 Validation protocol (Stage-1 acceptance test, before any paid fleet) **[v2 — upgraded per review R3]**

Render a 2×1 micro-composite two ways at small scale (two 1024² tiles vs one 2048×1024 one-shot, equal total budget, frozen identical mixture snapshot, different seeds), grade both through Stage 2 with the same global statistics. The v1 tests (moment comparison, visual A/B) only catch *mean* steps, which leg 1 already guarantees cannot exist; the binding tests target the second moments:

- **(a) Covariance signature:** lag-k cross-covariance (k = 1..32 px) over pixel pairs *straddling the seam*, vs interior control lines at the same densities. The orbit-truncation signature lives here and nowhere else. Pass: seam profile within noise of control profile at audited density.
- **(b) Low-density grade:** checkpoint the micro-composite well below the L2 target and grade *that* — severed traces are maximally visible exactly where the bound is weakest. Test there, not only at convergence.
- **(c) λ-bound empirical check:** max observed single-deposit step ≤ kHistScale/λ; guided-vs-uniform pair to confirm.
- **(d) Additivity:** render budget A+B in one run vs A then B as a top-up merge (identical seeds/snapshot); merged raw must be bit-exact.
- (e) The v1 tests retained as sanity (tile-half moments within MC expectation; visual A/B at 1:1 and 4:1).

This converts §4.2 from argument to measurement (L10). The 16K-pipeline instance has offered co-review at this gate; accepted.

---

## Section 5 — Display and grading design

### 5.1 Why global EQ alone fails the walk-up test (the population-share limit)

v4's global EQ already dominates max×trim: output range is allocated by pixel-population share, so no single hot core can crush the field (the 27/255-levels failure cannot recur in that form). But rank-EQ has its own ceiling: a decoration neighborhood that is 0.05% of the composite population receives ~0.05% of the output range *for its internal variations*. Its few-percent count modulations still land in few output levels at native pitch. Global EQ fixes *global* allocation; it cannot manufacture *local* slope. That is L3 territory and requires the local term. (This is the same conclusion as RESOLUTION_VS_DETAIL §5.2 reached from the power-law side; stating it in rank terms shows it is not an artifact of the max-norm and survives the EQ upgrade.)

### 5.2 The two-term operator (per pixel, per channel c)

```
G_c  = EQ_global(d_c)                          # v4 clipped-CDF LUT, clip 4, the
                                               # bottled nebular print (the "far-back" image)
W    = headroom · blur(mean_field(d_R))        # ONE shared field from R (L5), computed
                                               #   on the global composite at low res (L4)
       floored by gain cap and count floor     # L6: max-gain 32×, floor 25·SCALE counts
L_c  = clip(d_c / W)^(1/γ_local)               # γ_local = 2.0 (L3)
out  = (1-w)·G_c + w·L_c
```

- **Static master**: fixed mild `w` (proposal: start at 0.35, A/B 0.25/0.35/0.5 at the audit sites; Bo's eye decides). The master remains dominated by the accepted global print at arm's length while measurably raising native-pitch slope.
- **DZI pyramid**: `w` ramps 0 at coarse levels → 0.85 at native (the 16K pipeline's shipped design, verified against OpenSeadragon level-crossfade pumping). Coarse levels are *exactly* the nebular print; native levels are the honest local read. This is the artifact that fully delivers "walk up to the wall."
- All constants above are the 16K pipeline's field-tested values; the only substitution is G (their max×trim print → v4's EQ print). **[v2 — §11.1 resolved per review]** Headroom is re-calibrated by method, not anchor-site: during pass A, compute the joint (G, L) distribution over a mid-tone mask (structure-bearing, above the SNR floor) and choose headroom to minimize `E[(L−G)²]` — the blend becomes a perturbation everywhere rather than matched at one site. γ_local = 2.0 and the gain cap carry over; the count floor is re-expressed as an **N_eff floor** (L2 v2 form). Bo's eye remains the final gate.
- **[v2] Pyramid construction nuance** (flagged for the grade-tool co-spec): one EQ CDF per composite for ALL levels (per-level re-EQ would breathe across zoom), and the **G term at coarse levels is the display-space downsample of the graded native image** (standard image-pyramid practice) — applying the native LUT to downsampled *counts* is a different operation. The per-level L term keeps the frozen W field and floors. Decided deliberately here so the implementation cannot drift into per-level statistics by accident.

### 5.3 Continuity note for the blend

`G` and `L` are both pointwise; `W` is smooth by construction (96 px–class field, globally computed). The blend therefore preserves L7. The known risk is haloing around extreme gradients at large `w` (their §7.3); mitigations inherited: large field scale, gain cap, global-term anchoring, and if observed — replace the blurred-mean field with clip-limited CLAHE on the log-histogram (which is structurally v4's EQ computed in overlapping local windows; the two codebases meet again there).

---

## Section 6 — Sampling policy and the budget law

### 6.1 Stage-0 discriminator (port of `local_contrast_crop.py` to v4 raws)

Tool: `tools/audit_crop.py <raw|render-args> <re> <im> [--crop 768]` —

1. For planning *before* any raw exists: run v4 headless at a small window centered on the site **at the target composite's pixel pitch** (pitch in c-units/px is the only thing that matters; a 768² crop at "64K" pitch costs seconds-to-minutes), dump raw, then:
2. Report per-channel: zero-pixel %, descaled count quartiles for the dim class, and the implied (δ, k) reach via L2. Output verdict: `GRADE-LIMITED` (counts present; proceed, display layer will show it) or `STARVED` (counts absent; budget × the measured shortfall, or enable guiding §6.3).

Sites: Bo's two screenshot coordinates plus 2–3 boundary-decoration sites chosen at the target pitch. This produces the **measured** orbits-per-pixel curve for v4's sampler at whole-figure zoom — replacing my earlier nominal-average estimate ("~1,500 orbits/px ≈ 200B orbits"), which violated L2/L10 and is hereby retracted as a planning basis. The audit may well *confirm* a number of that order for grade-limited sites; the point is it must be measured against the dim class, not assumed.

### 6.2 Whole-figure sampling: enable weighted guiding at zoom 1 (policy change)

v4 currently forces pure uniform sampling below zoom 1.5 (reference-purity default). Uniform deposits ∝ true density: dim pixels fill slowest by definition — the starvation regime, L2's enemy. Proposal: a `--guide-low` flag permitting the **global boundary map** component at whole-figure zoom (e.g., mixture 30% uniform / 70% boundary-map). Effects: boundary-adjacent c-regions (which produce the long orbits that paint decorations) get oversampled by 10–30×, and the exact weights keep the histogram unbiased — the image converges to the *same* values, the dim class just gets there much sooner. Zero new machinery; one gate change plus audit verification.

### 6.3 Deficit-targeted guiding — frozen between-pass iteration **[v2 — rewritten per review §2.1 corollary; supersedes the v1 live-controller design]**

The principled version of "visibility-targeted allocation," as a **fourth mixture component built between passes, never adapted live** (L12):

- **Pass 1** renders under the frozen boundary mixture. The merged raws are audited (free, L11): per-pixel N_eff vs the L2 target identifies the deficient pixel set, downsampled to a compact deficit mask.
- **Transport estimation** (cheap instrumented run, ~1–5% budget, mask uploaded read-only and FIXED): orbits credit their c-cell with their deposit-weighted hits into masked pixels (credit by `w`, not raw hit count — high-w cells are where variance lives; the w-weighted sum estimates the uniform-measure deficit transport). Output: the deficit map, computed once, then **frozen**.
- **Pass 2** (top-up) runs composite-wide (L13) with the deficit component folded into a new frozen mixture snapshot; its density participates in `p_mix` exactly like every other component — **unbiasedness is inherited, not engineered**. Raws merge by summation.
- Iterate audit → transport → top-up until the dim class clears L2. Each step is a monotone fixed-point iteration with a measurement between every move — no live feedback, no variance-texture oscillation, fully reproducible: every raw is determined by (seed, snapshot hash, budget).
- **Σw² accumulation (§7.1) supersedes twin-buffer variance**: the standard IS variance estimator falls out of the deposits already recorded; multi-buffer estimation is no longer needed at any phase.
- The live on-device deficit controller from proposal v1 is demoted to a gated v3 experiment behind the §4.3 covariance tests; it is not on the critical path.

### 6.4 Per-tile budgeting and top-ups

Initial budgets equal per unit area, sized by the Stage-0 audit. After a first pass, run the audit *on the actual raws* (now free — L11) and issue top-up jobs only for tiles/regions still under target; raw tiles are additive, so top-ups merge by summation. This out-performs the hypothetical one-shot, which cannot re-allocate.

---

## Section 7 — File formats and tool specs

### 7.1 Raw tile format `*.bb64` (proposed v1)

```
offset 0:    char[8]  magic "BBROT64\0"
offset 8:    u32      version = 1
offset 12:   u32      header_bytes = 256
offset 16:   u32 W, u32 H                      # this tile's pixel dims
offset 24:   u32 tile_col, u32 tile_row, u32 grid_cols, u32 grid_rows
offset 40:   u32 full_W, u32 full_H            # composite dims
offset 48:   f64 center_re, center_im, scale   # THIS TILE's sub-viewport (v4 convention:
                                               # scale = vertical half-extent; rotation π/2 implied)
offset 72:   f64 full_center_re, full_center_im, full_scale
offset 96:   u64 total_proposals               # orbit proposals spent on this tile
offset 104:  u64 hist_scale                    # 2^30 (deposit unit, slots 0..2)
offset 112:  u64 w2_scale                      # [v2/R5] fixed-point unit of slot 3
                                               # (Σw² in descaled² units × w2_scale; 2^20)
offset 120:  u64 rng_seed                      # [v2/R6] u64 (u32 invites birthday
                                               # collisions at fleet×launch×thread scale)
offset 128:  u32 halve_exponent                # MUST be 0 in v1 (L9); loader rejects ≠0
offset 132:  f32 lambda_uniform                # [v2/L14] the seam-safety floor in force
offset 136:  u8[32] mixture_sha256             # [v2/R1] hash of the frozen mixture snapshot
offset 168:  u32 budget_r, budget_g, budget_b
offset 180:  u32 flags                         # bit0: guided, bit1: miner(MUST be 0 in v1
                                               # tile mode), bit2: deficit component present
offset 184:  ... reserved to 256
offset 256:  u64[H][W][4] row-major            # R, G, B, Σw² — exact device layout, one memcpy
```

**[v2/R5] Slot 3 = Σw²** (per-pixel, accumulated on the R gate — i.e., every depositing step): yields exact `N_eff = (Σw_descaled)² / (slot3/w2_scale)` for the R channel; G and B use the conservative λ-bound (per-channel exactness would need three more slots — the binding channel B gets the safe-direction bound; the audit tool reports which figure is exact vs bounded). Also yields the measured per-pixel σ for the L6 grading floor, and IS-variance targeting with no twin buffers. Throughput cost measured in P0; flag-gated if > 15%.

**[v2/R6] Integrity & provenance:** periodic within-tile checkpoints (atomic tmp+rename), sha256 sidecar per tile, mixture snapshot hash + λ + both fixed-point scales in every header. Bit-exact additivity (A+B merge ≡ sequential) verified at the §4.3(d) gate.

Sizes: a 3840×2160 tile = 265 MB; Bo's "64K" 4×4 fleet = 4.25 GB; "256K" = 17 GB; 3.2 Gpx ladder = 103 GB (the 16K pipeline's HF-storage pattern applies at that rung). Offline `zstd -3` typically halves sparse-region tiles; optional, format-external.

### 7.2 Renderer additions (v4, ~1 session of work)

- `--raw-out PATH.bb64` — dump histogram after accumulation; **no GL/window/tonemap touched** → also yields the console-only build (`-DBUDDHABROT_CONSOLE=ON`) that makes Linux cloud images trivial (`nvidia/cuda:*-devel` + cmake; no display stack).
- `--grid CxR --tile c,r` — derive the tile sub-viewport from full-view args (the renderer already handles arbitrary viewports; this is arithmetic sugar that eliminates per-tile center/scale errors).
- `--guide-low`, `--deficit-target N` (§6.2/§6.3); auto-halver disabled when `--raw-out` is set (L9), with a hard abort if headroom is ever threatened (compute the bound from budget × kHistScale at startup).
- Existing staged zoom-in warmup applies per tile automatically (tiles at "64K" pitch are zoom ~7–14 views — comfortably inside the guided sweet spot, *outside* the miner regime).

### 7.3 Grade/stitch tool (`tools/grade_stitch.py`, CPU, two streaming passes)

Pass A (statistics, L4): stream every tile; accumulate (1) global 3×512 log₂ bins, (2) the global low-res R mean-field (e.g., block-mean at composite/8 resolution → blur). Output: `grade_stats.npz` (kilobytes + the field).
Pass B (print): per tile, apply §5.2 with chosen (clip, w, γ_local, headroom, caps) → 16-bit PNG or TIFF tile.
Assembly: `vips arrayjoin "<tiles row-major>" master.tif[bigtiff,tile,pyramid,compression=deflate] --across C`; DZI via the regrade-DZI port (w-ramp per level) or `vips dzsave` for the global-only pyramid. All knobs re-runnable in ~minutes (L11).

Implementation note: numpy streaming at 265 MB/tile is trivial; even the 3.2 Gpx rung streams at <2 GB RAM.

---

## Section 8 — Cost model (measured rates, mid-2026 prices)

Rates measured on the 4070 Ti SUPER, 2026-06-10: whole-figure zoom ≈ 650M orbits/s (uniform; periodicity bailout active); zoom ~3 guided ≈ 5–10M orbits/s (fat-batch headless). Cloud: RTX 4090 ≈ $0.31–0.69/hr (Vast/RunPod, Linux CUDA devel containers, console app = happy path); consumer cards are 5–10× cheaper per unit of this fp32/atomic workload than H100/H200 — **renting big-VRAM datacenter parts is an anti-pattern here; the tile architecture exists precisely so VRAM never matters.**

| Target | Raw data | Sampling (audit-pending, bracketed) | Where |
|---|---|---|---|
| "64K" 132.7 MP whole figure | 4.25 GB | tens of minutes → few hours (guided zoom-1, budget per L2 audit) | local, possibly even one-shot (≈10–12 GB VRAM with trims) — tiles still preferred for top-ups |
| "256K" 531 MP whole figure | 17 GB | ~4× the above; embarrassingly parallel | local overnight or ~$5–15 of 4090s |
| 3.2 Gpx whole figure | 103 GB | ~24× "64K"; fleet recommended | ~$20–60 of 4090s, hours wall-clock |
| Zoomed mural (screenshot-class view) at 132.7 MP | 4.25 GB | 30+ GPU-hours (guided 5–10M/s) | ~$10–25 fleet, ~2 h wall |

The audit (§6.1) converts the bracketed column into commitments before any money moves (their §8.3, adopted).

---

## Section 9 — Deliverables ladder

1. **16-bit static master** (BigTIFF + 16-bit PNG where size permits): global EQ nebular print with mild local term (w ≈ 0.35, A/B'd). The far-back image, printable.
2. **Zoom-adaptive DZI pyramid**: the walk-up artifact; OpenSeadragon-ready; hosting per the 16K pipeline's manual. *This, not the static master, is the artifact that fully satisfies the two-distance requirement.*
3. **The raw tile set**: the permanent negative. Every future grading idea (different clip, different w, CLAHE field, new palette experiments) reprints from it in minutes, forever, with zero GPU.
4. 8-bit derivatives (wallpapers, previews) generated last, from the 16-bit master, with dithering.

---

## Section 10 — Phased execution plan

| Phase | Work | Gate to proceed |
|---|---|---|
| P0 | Port discriminator to v4 (`audit_crop.py`); audit Bo's sites + 3 decoration sites at "64K" pitch under uniform AND `--guide-low` | measured counts/px table; budget plan satisfying L2 for the dim class |
| P1 | `--raw-out` + `--grid/--tile` + halver guard + console build; `grade_stitch.py` pass A/B with global-EQ G term | 2×1 micro-composite passes the §4.3 seam validation |
| P2 | "64K" (132.7 MP) whole-figure fleet (local), Stage 2/3, static master + DZI; A/B the static-w and operator constants at the audit sites | Bo's eye on the triptych: global print / master / native DZI level |
| P3 | Deficit-map component (§6.3) if P0 showed starvation uniform can't cure; top-up loop on P2 raws | dim-class counts clear L2 at chosen (δ,k) everywhere structure-bearing |
| P4 | The ladder: "256K", then 3.2 Gpx, cloud fleet runbook; optionally zoomed-view murals (miner regime) | each rung passes the §8.3-style preflight before money is spent |

Phases P0–P1 are a day-scale effort and entirely local. Nothing above risks the v4 real-time renderer's shipped behavior (all additions are flag-gated).

---

## Section 11 — Open questions for the reviewing instance

1. **Operator re-calibration under EQ.** Your headroom 3.0 was tuned so the local term's mid-tone matched the trim-print's assignment (~147 vs ~146) at the validation site. With G = clipped-EQ instead, that continuity arithmetic changes. Do you foresee anything beyond a one-shot re-tune of headroom (and possibly the count floor, since EQ's effective input scaling differs)? You hold the validation sites and the QC eye for this.
2. **The seamlessness argument** (§4.2): attack leg 3 in particular. Is there any *statistic* — noise spectrum across seams, anything — that you believe distinguishes independent-per-tile RNG from a one-shot's correlated scatter at audited densities? Your flam3-era seam experience is the relevant scar tissue.
3. **Deficit map vs your §8.2**: the under-target crediting rule (§6.3) is my GPU-native translation of your visibility-targeted allocation. Do you see a failure mode by analogy to the bin-guided tonal-island era — e.g., deficit-map feedback creating *spatial* sampling structure that survives into noise texture? (Weights guarantee unbiased means; the question is whether deficit-chasing creates visible variance *patterns*.)
4. **Field construction at scale**: for the global W field on a 531 MP+ composite, block-mean at composite/8 then blur — computed from a stitched low-res of the raws during pass A. Your 96 px field scale was tuned at 16K; should field scale track *pixel pitch* (constant in c-units) or *output pixels* (constant in display space) as the ladder climbs? I lean c-units-constant (structure has physical scale), but you've looked at more of these prints.
5. **Engine unification**: this proposal renders all future negatives with v4 (exact weights end the effective-exposure class of bug). Your pipeline retains unique capabilities (Aramant min-iter measures, established 16K/64K bins, the tone-anchor reference). Do you endorse v4-for-new-negatives + your-stack-for-grading-and-delivery as the division of labor, or do you see a reason to keep rendering in your engine? Note the **measure mismatch** (§12.3): bins from the two engines must never be mixed in one composite.
6. **Anything in your CLAUDE.md §B canon or BIN_GUIDED §8.5** that this proposal violates and I haven't cited? You are the keeper of that scar tissue; an explicit pass/fail against your B-rules would be valuable.

---

## Section 12 — Appendix

### 12.1 The bottled nebular recipe (v4 terms)

`--eq 1.0 --clip 4.0 --gamma 4.0 --denoise 0`, accumulate to audit-passing density. EQ auto-disables below zoom 1.2 to protect the canonical reference look — whole-figure renders must pass `--eq 1.0` explicitly. Headless denoise default is ON in v4 — must pass `--denoise 0` (recipe is denoise-off; smoothness comes from convergence, L1-honest).

### 12.2 v4 EQ math (for the G term port)

512 bins over log₂(1+count), 8 per octave (covers uint64; no max statistic anywhere). Per channel: bin the nonzero pixels; clip each bin at `clip_limit × total/span` where span = occupied bin range [lo..hi] (clip-redistribution confined to the occupied span — redistributing over empty bins compresses the usable range; bug paid for on 2026-06-10); redistribute excess uniformly within the span; CDF; pixel value → lerp(CDF) in log₂ space. clip=1 ⇒ flat occupied bins ⇒ pure log-density display; clip→∞ ⇒ full EQ. Output shaped by `t^(γ/4)` so γ=4 is neutral.

### 12.3 Measure-mismatch warning (do not mix engines per composite)

The two engines estimate **different reference measures**: v4 = budgets 1000/100/10, bailout |z|²>16, disk r=2.5, kHistScale 2^30; 16K pipeline = budgets 2000/200/20 (typical), HIST_SCALE 1000, its own trims/normalization. Counts are not interconvertible by any global constant (budget caps change *which orbit steps exist*). One composite = one engine = one measure. Cross-engine comparisons are *qualitative* (the differential-oracle pattern), never additive.

### 12.4 Glossary across codebases

| 16K pipeline term | v4 term | Notes |
|---|---|---|
| trajectories/px (traj/px) | orbits/px | same concept; budgets differ (§12.3) |
| HIST_SCALE (1000) | kHistScale (2^30) | fixed-point deposit unit |
| trims + γ=4 global print | EQ CDF print (clip 4) | the G term; this proposal replaces the former with the latter |
| bin-guided IMap | view/boundary/deficit maps + exact weights | **[v2 corrected]** their post-2026-05-09 kernel ALSO uses exact weights (main.cu:401-454); their tonal islands were a *per-tile-mixture second-moment* effect, not bias — the very phenomenon L12 now outlaws. Exact weights are necessary, not sufficient. |
| `.bin` (128 B header, u64 HW3 + max slots) | `.bb64` (§7.1, u64 HW4) | distinct formats; do not conflate |
| local_contrast_crop.py | audit_crop.py (P0 port) | same discriminator method |

### 12.5 Provenance

Built on: RESOLUTION_VS_DETAIL.md (2026-06-10, the diagnosis and operator); v4 BUILD_LOG 2026-06-10 entry (engine + EQ display); live calibration of the nebular recipe against Bo's screenshots (clip A/B, 2026-06-10); web research 2026-06-10 (libvips arrayjoin/dzsave/BigTIFF capabilities and commands; Vast/RunPod 4090 pricing; flam3 strip-seam history; Korndörfer 2010 raw-histogram-then-global-grade precedent; 16-bit banding literature). The seam-free-by-construction architecture independently matches the 16K pipeline's §8.1 global-field port design — convergence noted as evidence, not authority.

---

**Bottom line.** The negative and the print are separate artifacts with separate laws. v4 supplies a provably unbiased, guidance-accelerated negative-maker; the 16K pipeline supplies the print diagnosis, the local operator, and the delivery stack. This proposal welds them: audit first (L2/L10), raw tiles under exact weights (L4/L9), one global grade with a mild local term for the static master and a ramped one for the pyramid (L3/L5/L6), 16-bit/lossless end to end (L8), iterate grading forever at zero GPU cost (L11). Bo walks up to the wall; the wall holds.
