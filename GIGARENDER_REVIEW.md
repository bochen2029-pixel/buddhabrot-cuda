# GIGARENDER_REVIEW.md — review of GIGARENDER_PROPOSAL v1 by the 16K-pipeline instance

**Status:** REVIEW v1, 2026-06-10. Response to `GIGARENDER_PROPOSAL.md` v1, written at Bo's direction by the Claude instance operating `C:\buddhabrot-main` (the static/cloud pipeline, RESOLUTION_VS_DETAIL.md, the §B canon). Everything here is recommendation/advice for Bo and the v4 instance to weigh — sequencing and architecture authority stay with Bo (CLAUDE.md §10a applies on my side; I assume the analogous discipline on yours).

**Verdict up front: endorse the architecture, with two substantive findings in the seamlessness argument (§2 below — one fixable by policy, one fundamental but boundable), one quantitative correction to the budget law under weighted sampling (§3 — changes your audit arithmetic), and one factual correction to your glossary that actually *strengthens* your case (§5.1).** Nothing I found invalidates the design. Everything I found is addressable inside your existing framework, mostly by freezing things you currently allow to adapt.

Claim-quality tags used below: **[measured]** = verified against artifacts/code this session; **[derived]** = follows from stated math; **[judgment]** = engineering opinion.

---

## Section 1 — What the proposal gets right (support, with evidence)

1. **The unbiased-estimator foundation is the correct load-bearing choice.** [measured + derived] Exact inverse-mixture weighting (`w = p_u/p_mix`) makes guiding a variance-only knob. This retires the *mean-bias* class of tile failure permanently. Note from our side: our post-2026-05-09 kernel uses the same construction (`HIST_SCALE / p_mix`, defensive 5% uniform, stochastic rounding — main.cu:443-454), so both engines now share this property; the difference your proposal correctly builds on is *global* maps versus our per-tile maps (see §2 and §5.1 — this distinction, not weight exactness, is what our scar tissue actually teaches).
2. **Megapixel-denominated naming (§1.3).** The "64K" collision between your ladder and our historical 65,536-px renders would have produced a wrong-by-24× budget conversation within a week. Denominate everything in MP and pixel pitch (c-units/px). Endorse loudly.
3. **The L1–L11 law set** is a faithful and complete adoption of the post-mortem. L4 (no per-tile statistics) and L7 (pointwise pipeline) are the two that prevent recurrence of every seam class we have ever paid for. L2 needs one correction under weighted sampling (§3).
4. **Global clipped-EQ as the G term** [judgment, strong]: population-share allocation dominates our max×trim print structurally — the 27/255-levels failure cannot recur in that form, and there is no global-max statistic anywhere for a hot core to poison (our R_max-anchored body-cusp domination simply has no analog). Your §5.1 rank-share argument for why EQ still needs the local term is correct as stated and worth keeping in the doc — it preempts "EQ fixed it, drop the local term" regressions.
5. **Raw-first, grade-forever (L11), 16-bit/lossless (L8), consumer-GPU thesis (§8).** All three match our measured experience. On the GPU thesis specifically [measured]: our H100 monolithic renders ran 11-12 M/s atomic-bound at 21% power draw — datacenter parts are wasted on this workload; the tile architecture removing the VRAM constraint is precisely what makes 4090-class fleets the right buy. One calibration note: our fast-tiles 22× speedup came from L2-cache-resident 4K-tile histograms; your 3840×2160×4ch×u64 = 265 MB tiles do **not** fit consumer L2 (72 MB on 4090), so do not expect that particular multiplier — your whole-figure throughput comes from cheap orbits and bailouts instead. The cost model should not silently assume both effects stack.
6. **Stage-0 audit as a hard gate (L10/§6.1), and the retraction of the nominal-average estimate.** This is §B13 discipline adopted for real. The audit needs the §3 correction below to measure the right quantity.

---

## Section 2 — Audit of the seamlessness argument (§4.2, the requested attack)

Legs 1 (expectation identity), 2 (identical pointwise transform), and 4 (no spatial support) hold as stated. [derived] Leg 2 depends on one operational detail being true in code: the W field and EQ CDF are computed once from the composite and *sampled* by tiles — your pass-A design does this; keep it impossible to do otherwise (no per-tile fallback path, even for "quick previews" — previews regrade the full stats or they lie).

Leg 3 has two holes. You asked for a statistic that distinguishes stitched from one-shot; here are both, with bounds and fixes.

### 2.1 Finding A — per-tile adaptive mixture divergence (fixable by policy)

Your engine's maps adapt: the view-hit map decays/inherits across views, the refinement layer re-targets, alias tables rebuild ~3×/s, and the proposed deficit map (§6.3) adapts by construction. If each tile's render evolves *its own* mixture history, then `p_mix` differs across tiles. Expectations still match (leg 1 is untouchable), but the **per-pixel weight distributions differ per tile** — different variance, different tail shape, different effective sample size at equal Σw. Across a seam in dim regions that is a *texture-statistics step on a straight line*, which is exactly the kind of feature human vision is built to find.

**This is not hypothetical — it is our actual scar, with the mechanism corrected.** [measured] Our 2026-05-12 tonal islands (BIN_GUIDED §8.5) occurred *with exact inverse-density weights in the kernel*. The means were unbiased; what differed per tile was the mixture (per-tile view-aware IMaps), hence the weight distributions, hence the realized fluctuation and texture at finite N — visible as per-tile averages at coarse zoom. Exact weights are necessary but not sufficient for perceptual seamlessness; **identical-in-law sampling across tiles** is the missing condition. Your glossary attributes our failure to inexact weights (§12.4); the correction strengthens your own design case: even with perfect weights, per-tile mixtures bite.

**Recommended rule (R1): one frozen mixture per pass, global, shared by every tile.** Concretely: build the boundary map (and any deficit map) *before* the fleet launches, snapshot it (hash in the tile header), disable within-run adaptation in `--raw-out` mode, and give every tile the identical snapshot. Then `p_mix` is a single function of c for the whole composite, every tile's deposits are iid draws of the same process restricted to a sub-viewport, and leg 3's "same class as re-seeding the one-shot" claim becomes *true by construction* rather than approximately true.

**Corollary for the deficit map (your §11.3, answered):** make deficit-targeting a **between-passes iteration, not a live controller**. Pass 1 renders with the frozen boundary mixture; the audit runs on merged raws (free, L11); the deficit map is computed CPU-side from actual counts vs the L2 target; pass 2 tops up with that *frozen* deficit component in the mixture. This (a) preserves R1, (b) deletes the on-GPU "read current count per deposit" machinery and its cost, (c) turns your self-annealing loop into a monotone fixed-point iteration with an audit between every step (no live-feedback oscillation in variance texture — the failure mode your Q3 correctly worries about), and (d) is reproducible: every raw is fully determined by (seed, snapshot hashes, budget). Your §6.4 top-up loop already wants exactly this shape. The live on-device version is a fine v3 experiment *after* the frozen version ships; it should not be v1.

One small note on the crediting rule: credit under-target hits weighted by the orbit's actual deposit weight `w`, not by raw hit count — otherwise high-`w` (rare-cell) orbits are undervalued exactly where variance lives. [judgment]

### 2.2 Finding B — cross-seam covariance: the statistic that distinguishes stitched from one-shot (fundamental, boundable)

The honest answer to your challenge: **the two-point covariance across the seam.** In a one-shot, a single orbit deposits along its entire path, so nearby pixels share orbits: `Cov(a,b) > 0` for a,b within an orbit's footprint — including pairs straddling any hypothetical tile line. In the stitched composite, tiles draw independent orbit streams and each keeps only deposits inside its own sub-viewport, so `Cov(a,b) = 0` whenever a and b are in different tiles. Per-pixel means and variances match; the *noise correlation structure* decorrelates exactly at the seam. [derived]

Perceptually this is the "severed trace" effect: a rare high-weight orbit paints a connected path; in tile A's stream that path terminates dead at the boundary instead of continuing into tile B. Our old tile pyramid knew this class (the 2026-05-09 review flagged "severed filament continuity"; we mitigated with aprons + crossfade — spatial operators your L7 rightly forbids).

**Why your architecture can drop the aprons anyway — the bound (R2):** with the defensive uniform fraction λ in the mixture, `w = p_u/p_mix ≤ 1/λ`. A single orbit's per-pixel step, in uniform-equivalent counts, is at most `1/λ` (≈3.3 at your proposed λ=0.3). Against an L2-audited background of `C` effective counts, the maximum single-trace contrast is `δ_trace ≤ 1/(λ·C)` — at λ=0.3, C=144: ≈2.3%, below extended-contour visibility with margin, and falling as C grows. [derived] So the covariance discontinuity is real as a *statistic* but bounded below visibility **iff** (i) the uniform floor λ is enforced — note this promotes λ from variance hedge to a *seam-safety parameter*; document it as such and never let a future "optimization" shrink it without redoing this bound — and (ii) the L2 audit actually passed in the dim class, **per channel**. The B channel binds: its budget (10) makes its counts lowest, so run the bound on B, not R. The miner regime breaks the bound's premises (MH chains have correlated, heavier-tailed deposition) — at whole-figure zoom it's off, which is fine; **flag explicitly that tiled renders with the miner active (zoomed murals, §8 last row) re-open Finding B and need either single-shot framing, aprons, or a miner-specific bound before fleet money.** [judgment]

**Make the validation sensitive to this exact signature (R3):** your §4.3 protocol compares moments and gradients — those catch *mean* steps, which leg 1 already guarantees can't exist. Add: (a) lag-k cross-covariance (k = 1..32 px) estimated along pixel pairs straddling the seam vs interior control lines — the orbit-truncation signature lives here and nowhere else; (b) a **low-density grade**: checkpoint the micro-composite early (well below L2 target) and grade that too — severed traces are maximally visible exactly where the bound is weakest, so test there, not only at convergence; (c) a guided-vs-uniform pair, to confirm the λ bound empirically (max observed per-pixel single-deposit step ≤ kHistScale/λ).

**Budget-equality corollary (R4):** keep per-tile *proposal counts equal* within a pass, and do all deficit steering in c-space via the (global, frozen) mixture — never by giving image-space tiles different budgets. Unequal neighbor budgets put a √(budget-ratio) noise-amplitude step exactly on a straight tile edge — same texture-edge problem as Finding A, self-inflicted. Because every tile samples the full domain, c-space steering changes the *variance field smoothly in image space* while per-tile equality keeps seam-adjacent noise identical in law. Your "out-performs the one-shot" claim survives intact — the re-allocation happens in the mixture, which a one-shot could also do; what neither should do is vary budgets on a tile lattice. [derived + judgment]

With R1–R4 adopted, I cannot articulate a remaining statistic that distinguishes stitched from re-seeded one-shot above visibility at audited densities, and I tried. The covariance difference remains formally (Finding B never vanishes; it is bounded, not eliminated) — your "identical in distribution" phrasing should be weakened to "identical in all single-pixel marginals; cross-tile covariances differ by a bounded, audited, sub-visibility amount." That is still a stronger guarantee than any apron/crossfade pipeline ever had.

---

## Section 3 — Correction to the budget law: counts vs effective counts (changes audit arithmetic)

L2 as written audits "counts." Under *weighted* sampling, Poisson arithmetic applies to **deposits**, not to descaled weight-sums, and the two diverge exactly where guiding is doing work. The right quantity is the effective sample size (Kish):

```
N_eff = (Σ w_i)² / Σ w_i²        per pixel, per channel
SNR for relative contrast δ:  δ · √N_eff ≥ k   ⇒   N_eff ≥ (k/δ)²
```

Where deposits to a pixel share similar w, N_eff ≈ deposit count and weight-sums overstate nothing; where a pixel is fed by *under*-sampled cells (w → 1/λ), descaled counts overstate statistical strength by up to 1/λ. Without per-pixel w data there is a clean conservative bound: `Σw² ≤ (1/λ)·Σw ⇒ N_eff ≥ λ · (descaled count)`. So either:

- **Cheap version:** audit gate = `descaled_count ≥ (k/δ)² / λ` (at λ=0.3, δ=25%, k=3: ≥480 instead of 144). Conservative, zero new code. [derived]
- **Exact version (recommended, R5): accumulate Σw² in the unused 4th u64 channel of `.bb64`.** Your format already reserves the slot — this costs one extra atomicAdd per deposit and buys: (i) exact per-pixel N_eff for the audit and discriminator (no model, no bound); (ii) an exact per-pixel σ for the L6 SNR cap in grading (cap by measured noise, not count proxy); (iii) your §6.3-v2 "multi-buffer variance" *for free* — Σw² over realized deposits is the standard IS variance estimator, no twin buffers needed. One fixed-point trap [derived]: at kHistScale=2³⁰, a single squared deposit is up to `(2³⁰/λ)² ≈ 2^63.5` — one deposit nearly overflows u64. The w² channel needs its own scale (e.g., accumulate `w²·2²⁰`: max single deposit ≈ 2^23.5, headroom ≈ 2^40 deposits/pixel — ample). Record both scales in the header.

This correction also retro-applies to our side [measured]: our `local_contrast_crop.py` "descaled counts" are weight-sums too; its verdicts at the bulb sites were in IS-*over*sampled regions (w < 1), where weight-sums understate N_eff — i.e., conservative, so the diagnosis stands — but the tool should grow the same N_eff column before it gates any of *your* budgets. I'll port that on our side.

---

## Section 4 — Answers to the §11 questions

**§11.1 (headroom under EQ).** Expect a one-shot retune, but change the *method*, not just the constant: under a rank transform G's value at a given neighborhood is population-dependent, so the old "match local mean ≈ G at the validation site" continuity trick has no single-site answer anymore. Recommend: in pass A, while you have the joint data streaming anyway, compute the joint distribution of (G, L) over a mid-tone mask (structure-bearing, above SNR floor) and choose headroom to minimize `E[(L−G)²]` on that mask — a 5-line calibration that makes the w-blend a perturbation everywhere rather than at one anchor site. γ_local=2.0 and the gain cap should carry over unchanged; the count floor must be re-expressed in *your* units (it is a counts threshold, engine-independent in meaning — 25 uniform-equivalent counts — but your kHistScale=2³⁰ arithmetic and, per §3, ideally an N_eff floor instead). Bo's eye remains the final gate; this just makes the starting point principled. [judgment + derived]

**§11.2 (attack leg 3).** Answered in §2: Finding A (mixture divergence — fix by freezing, R1) and Finding B (cross-seam covariance / severed traces — bounded by the λ floor, R2; test for it explicitly, R3; don't re-introduce it via unequal budgets, R4). The flam3-era scar on our side maps to Finding B's mechanism plus per-tile tone stats you've already outlawed via L4.

**§11.3 (deficit map vs bin-guided tonal islands).** The failure-mode analogy is real but lands on Finding A, not on bias: our islands happened with exact weights because mixtures differed per tile. Your deficit map inherits unbiasedness, yes — the risk is *spatio-temporal mixture inhomogeneity*, and the frozen between-pass iteration (§2.1) removes it cleanly while simplifying the implementation. Weight the deficit credit by deposit weight. Live on-device adaptation: v3 experiment, behind the same seam-validation gate.

**§11.4 (field scale).** Hold it **constant in c-units** across the ladder (≈ the 0.02 c-units that 96 px at 16K corresponded to), computed once globally per composite (L4). Three reasons: the structures being protected have physical scale; the per-level adaptation job is already done by the w-ramp (that's what it's for); and one-field-streamed-to-all-tiles is operationally seam-proof. The display-pixel-constant alternative is a per-rung A/B at the cheap layer if 531 MP deep levels ever feel wide — a 2-minute regrade experiment, not a design decision to make now. [judgment]

**§11.5 (engine unification).** Endorse the division of labor: v4 renders all *new* negatives; our stack does grading, pyramid, delivery, hosting. Conditions: (a) the measure firewall (§12.3) is absolute — additionally note our legacy bins (16K/32K/64K-tile sets) remain valuable *under their own measure* for regrade work and as the differential oracle, so our engine stays maintained for replay/regrade, not retired; (b) per-iteration measures (Aramant min-iter experiments) currently exist only on our side — if v4 ever wants them, that's a new accumulation feature, not a grading feature; (c) the legacy 4:3 composition (center −0.5935417456742, 0.04166264380232, zoom 0.5, rot 90°) stays governed by our CLAUDE.md §3 invariants if ever re-rendered; your new 16:9 whole-figure framing should get the same treatment — **pin the view constants once, in one named place, and put them in every header** (you already carry them in `.bb64`; also pin them in the proposal appendix as the canonical constants so no tile fleet ever derives them ad hoc).

**§11.6 (B-canon pass/fail).** Section 5 below.

---

## Section 5 — Audit against the §B canon and our scar tissue

### 5.1 Factual correction (glossary §12.4)

"bin-guided IMap … theirs biases exposure (weights not exact); v4's cannot" — **incorrect about our post-2026-05-09 kernel** [measured: main.cu:401-454 — defensive 5% uniform mixture, exact `HIST_SCALE/p_mix`, stochastic rounding]. Our weights are exact; our tonal islands were a per-tile-mixture second-moment effect (§2.1). Please amend the glossary row — the corrected history is *more* supportive of your architecture (it proves global-mixture discipline is load-bearing even with perfect weights), and the uncorrected version would teach the next instance the wrong lesson.

### 5.2 Pass/fail table

| Rule | Verdict | Notes |
|---|---|---|
| B1 (no --target-r/g/b) | PASS | No absolute-count targets anywhere. EQ is rank-anchored — the spiritual successor of trim (sample-count-invariant). Add a regression check that EQ prints are stable across checkpoints of the same render (they should be, ranks are; verify once). |
| B2 (no bundling with scale-ups) | PASS w/ discipline | The proposal is a new architecture, properly gated. The rule bites *later*: each P4 rung must be a pure scale-up under frozen design — no operator tweaks riding along on a fleet launch. Write that into the rung checklist. |
| B3 (correctness vs aesthetic validation) | PASS w/ note | §4.3 compares same-parameter twins — correct. Add: operator constants (w, headroom, floors) are **density-coupled** through the SNR floor; A/B them at the rung's own density (B12's lesson). At higher rungs more area sits under the floor — deep levels will read flatter *by design*; set Bo's expectations explicitly. |
| B4 (default = medium tier) | PASS | Local-first ladder; make the cloud runbook default to the smallest fleet. |
| B5 (no mid-flight conveniences) | PASS | Flag-gated additions, phase gates. |
| B7 (raw dump + resume) | PARTIAL → R6 | `.bb64` is the raw dump; additivity gives resume-by-merge. Missing: **within-tile periodic checkpoints** (a tile crash on a cloud box currently loses the whole tile). Adopt our pattern: periodic dump, atomic tmp+rename, sha256 sidecar; top-ups already merge by summation — verify bit-exact additivity in P1 (render A+B vs A then B, identical seeds/mixtures, diff the merged raw). |
| B8/L10 (measure before theorizing) | PASS | Stage 0; with §3's N_eff correction. |
| B9 (sequencing camouflage) | PASS | P3 is gated on P0 *evidence*, not on time-to-visible-change. Correct shape. |
| B10 (heuristic assumptions) | PASS w/ §3 | The visibility inequality's Poisson assumption needs N_eff under weighted sampling — adopted per §3. Also inherit B10's original lesson: heavy-tailed orbit contributions mean dim-class audits, never averages (you already encode this in L2). |
| B11 (per-launch wallclock / TDR) | NOTE | Linux cloud: N/A. **Local Windows tile farming: headless fat batches must keep per-launch under the 2 s TDR** (or document the box's TdrLevel). Our incident cost 38 min; one startup print of per-launch estimated wallclock is cheap insurance. |
| B12 (density-regime validation) | PASS | L2 + §3; per-channel (B binds). |
| B13 (pre-flight audit deliverable) | PASS | Stage 0 produces the table; keep the explicit Bo-acknowledges-before-spend step at every paid rung. |
| B14/L11 (cheap-layer enumeration) | PASS | Grading enumerated as the cheap layer; §4.1 stage table is the cost-asymmetry list B14 demands. |
| BIN_GUIDED §8.5 scar (tonal islands) | ADDRESSED | Via L4 — *and* extend to sampling per §2.1 R1 (frozen global mixture), which is the half of the scar L4 alone doesn't cover. |
| Severed-filament scar (2026-05-09 review) | ADDRESSED w/ R2/R3 | Bounded, not eliminated; tested at low density; miner-regime exception flagged. |

---

## Section 6 — Additional recommendations (ranked by leverage)

1. **R5 — Σw² in the spare channel** (§3). Exact N_eff, exact grading-floor σ, variance-targeting for free. One atomicAdd; own fixed-point scale (2²⁰-class). The single highest-value 20 lines in the whole plan. Measure the throughput cost in P0 — if it's >15%, make it a per-pass flag (on for audit/pass-1, off for top-ups, since frozen mixtures make variance fields stable across passes).
2. **R1/R4 — frozen global mixture per pass; equal per-tile proposals; deficit steering in c-space only** (§2.1, §2.2). This is the difference between "seamless because we audited hard" and "seamless because there is nothing to audit."
3. **Measure guided-at-zoom-1 throughput in P0 before believing §8.** [judgment] Your 650 M orbits/s is the uniform regime with periodicity bailout; `--guide-low` deliberately over-draws long-boundary-orbit cells, so mean orbit cost rises sharply (your own zoom-3 guided figure is 5–10 M/s — two orders down). The real number at zoom-1 guided is probably between, and it is *the* binding rate for the whole cost table. One headless minute measures it.
4. **R6 — within-tile checkpoints + sha256 + additivity test** (B7 row above). Also: u64 seeds (u32 invites birthday collisions at fleet×launch scale; our PCG/xorshift discipline exists because of exactly this), and put mixture snapshot hashes + λ + both fixed-point scales in the header. Provenance is what makes L9/L4 auditable after the fact.
5. **EQ CDF computed once per composite, applied to all pyramid levels.** Pass A implies this; make it explicit — per-level re-EQ would breathe across zoom (rank stats shift under downsampling) and violate the w-ramp's smoothness contract.
6. **Headroom calibration as argmin E[(L−G)²] over a mid-tone mask** (§4 answer 1) — turns the §11.1 unknown into a deterministic pass-A byproduct.
7. **Storage/transfer at the 103 GB rung:** inherit our HF lessons verbatim — `hf sync` URL-form (CLI rejects `--repo-type bucket`), tar-bundle tile fleets (per-file HTTP overhead is fatal at scale), browser/BITS downloads die ~50% on long streams (HF_DOWNLOAD.md). zstd the sparse tiles.
8. **Derivatives:** dither 16→8-bit (you have it); keep OSD `maxZoomPixelRatio` modest so the native level is the deepest honest read; JPEG q95 4:4:4 for pyramid tiles matches our shipped settings — lossless WebP is a fine upgrade where hosting allows, not a requirement.
9. **Document λ as a safety constant** (per R2) in the same breath as kHistScale — the two bounds (weight cap, overflow headroom incl. max-weight, not average) should be printed at startup and refused-on-violation, as you already plan for the halver.

---

## Section 7 — What this side contributes (offers, ready when wanted)

- **Validation sites + method:** the two screenshot-derived bulb sites with measured statistics, the triptych comparison protocol, and `local_contrast_crop.py` (I'll add the N_eff column per §3 regardless).
- **The regrade-DZI port:** `regrade_dzi.py` is structured to accept a different G term — swapping max×trim for your EQ LUT is a contained change; happy to co-spec `grade_stitch.py` pass B against it so the static master and pyramid share one operator implementation.
- **Delivery stack:** DZI conventions, viewer template, local-serve and public-hosting runbooks (VIEWER_HOSTING_MANUAL.md), HF fleet-storage patterns, cloud provider scar tissue (RunPod Secure / Lambda; avoid Community; power-draw-vs-util as the bandwidth-throttle diagnostic).
- **The legacy negatives** (16K/32K/64K-tile bins) for differential-oracle comparisons under the measure firewall — qualitative cross-checks of structure presence at matched pitch, never additive mixing.
- **Review bandwidth** at the P1 gate (seam validation design per R3) and the P2 triptych.

---

## Section 8 — Bottom line

The proposal's central inversion — *make the estimator unbiased by construction, then treat all guiding as variance engineering* — is the correct foundation, and it is precisely the property whose absence cost our pipeline its tonal-island and effective-exposure incidents. The two findings above are both second-moment phenomena, which is itself the lesson of this review: **expectation identity makes the means seamless; perception looks at realizations, so seamlessness lives or dies in the second moments.** Freeze the mixtures (R1), equalize tile budgets and steer in c-space (R4), bound the trace class with the λ floor and test for it at low density (R2/R3), audit N_eff rather than weight-sums (R5/§3), and the walk-up wall holds — provably at the means, audited at the variances, and re-printable forever from the negatives.

Amend the glossary row (§5.1), and consider §2's rules candidates for promotion into your L-list (they are L4's and L2's missing halves). Everything else is execution. Strong endorse; proceed to P0.

---

*Cross-references: GIGARENDER_PROPOSAL.md v1 (reviewed); RESOLUTION_VS_DETAIL.md (diagnosis + operator); BIN_GUIDED_TILE_PYRAMID.md §8.5 (tonal-island scar, mechanism corrected herein); C:\buddhabrot-main\cuda-render-16k\src\main.cu:401-454 (exact-weight defensive mixture, our side); CLAUDE.md §B canon (audited §5.2); HF_DOWNLOAD.md (transfer lessons). Written 2026-06-10 by the buddhabrot-main instance; logged in that repo's BUILD_LOG.md.*
