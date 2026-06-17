# DEEPRESEARCH_SYNTHESIS.md — cross-validated synthesis of three independent deep-research returns

**Date:** 2026-06-10. **Produced by:** the buddhabrot-main instance, at Bo's direction, from three independently-run deep-research reports against the same brief (DEEP_RESEARCH_PROMPT.md). Sources: `C:\TODAY\NOW\ds1…`, `ds2…`, `ds3…` (44–49 KB each, citation-bearing).
**Audience:** the v4/GIGARENDER instance (primary), Bo (decision points flagged), future instances.
**Method:** claims cross-validated across the three returns. Confidence notation: **[3/3]** = all three converge with citations (treat as established), **[2/3]** = two converge, **[1/3]** = single-sourced (treat as lead, verify before load-bearing use). Where returns disagreed, the adjudication and its reasoning are §3. Where the research lacked our local context (P0 results postdate the brief), the re-scoping is §2.2 — read it before acting on the seam items.

---

## Section 1 — Consensus verdicts [3/3 unless noted]

### 1.1 Prior art: we are NOT first by pixels; we are first by rigor
- **David Aramant, 68.7 GP (262,144², 2017)** — C#/CPU, uniform sampling, min-iter filtering, JPEG DeepZoom pyramid. Explicitly deferred tone mapping ("there might be a way to bring out more detail") and GPU compute; documented blown-out origin. [3/3]
- **Scott Seligman, ~1.1 terapixel (1,048,576²)** served via Google Maps (89.5M tiles); solved the all-to-all memory dependency by windowed re-rendering, methodology otherwise thin. [2/3 — DS3 implicitly excludes as undocumented; treat existence as confirmed, details single-sourced]
- **GigaPan nebulabrot 65,500² (≈4.3 GP, 2013)** — 48B samples, iters 50/200/800, ~40 h on an i5-2400. Its author's documented complaint — "different levels of relative brightness in each chunk required manual adjustments" — is our tonal-islands failure, in the wild, 13 years ago. [3/3]
- **Korndörfer 500 MP (2010)** — raw-histogram-then-grade precedent; explicitly rejected MH for the blurred/correlated-orbit pathology. **Bitterli (2014)** remains the methodological lodestar (exact weighting + multi-buffer variance + CLAHE-on-log) but never exceeded 4K — and note his NLM denoise violates our L7; he needed it for animation, we don't. [3/3]
- **The unanimous absence finding:** no documented render at any scale combines ≥1 GP, exactly-weighted guided sampling, a globally-computed statistical grade, and any seam/correlation analysis. **Position the work as "first statistically-audited gigapixel Buddhabrot," never "biggest."** Cite Aramant and Seligman proactively so no reviewer thinks we missed them. [3/3]

### 1.2 Our machinery is correct re-derivation of named fields — adopt the vocabulary
| Ours | Established name | Source | Action |
|---|---|---|---|
| 1/λ defensive weight bound | **Defensive importance sampling** | Hesterberg 1995, Technometrics 37:185 (verbatim: weight "bounded by 1/h") | cite; λ ≡ Hesterberg's h |
| N_eff = (Σw)²/Σw² | **Kish effective sample size** | Kish 1965 | cite |
| Deficit-targeted guiding, frozen per pass | **FW-CADIS / weight windows / global variance reduction** | Wagner-Peplow-Mosher 2014, NSE 176:37; ADVANTG; OpenMC docs | cite; inherit their discipline (§1.3) |
| L5 shared white field from R | **Lupton asinh shared-intensity color scaling** | Lupton et al. 2004, PASP 116:133 | adopt formula (§4.2) |
| Tonal islands / L4 | **Background matching** | Montage (astronomy mosaics) | cite; note we need *less* (tiles agree in mean by construction) |
| Miner exclusion from tiles | **MLT image-wide correlation** | Veach & Guibas 1997; ACM TOG 2024 | state as established, not conjecture |
| Rank-EQ base | **CLAHE / Ward histogram adjustment** | Bitterli used CLAHE-on-log for Buddhabrot specifically | already known; cite |

This is free credibility in any writeup and free engineering wisdom: each of these fields has 20–60 years of documented failure modes we inherit without paying for. [3/3]

### 1.3 FW-CADIS: external validation of the frozen-pass design, with its one warning
The transport field's standard method generates importance/weight windows **from a converged estimate, frozen before the forward run** — exactly L12. Their documented instability is the one to fear: windows derived from *noisy/under-converged* importance estimates cause over-splitting and thrash. Translation: **deficit maps must come from well-converged merged raws, never from a thin first pass.** A deficit map built on a noisy pilot will chase noise — same lesson as graphics adaptive-sampling bias. The between-pass iteration as designed already complies; keep a convergence check (e.g., deficit map stable under half-data bootstrap) before pass 2 commits. [3/3]

### 1.4 The adversarial kill: the 2.3% severed-trace "sub-visibility" claim is dead [3/3 — the only unanimous kill]
All three returns independently refute it, on compatible grounds:
- Baseline detectability at the CSF peak (2–5 cyc/deg) is **~0.3–0.5% Michelson**, not the ~1% we used (Campbell & Robson 1968). DS3 adds the honest citation posture: *no clean published number for an isolated extended straight edge exists* — derive from CSF and say so.
- **Collinear facilitation:** aligned elements on a line lower detection threshold up to ~2× (Polat & Sagi 1993: factor of two at ~3λ collinear; Field/Hayes/Hess 1993 association field). DS3's caveat: much of this is uncertainty reduction, bounded near 2× — it does not grow without limit.
- **Spatial summation:** threshold falls ~(area)^(−1/4) (Robson & Graham 1981; fourth-root law) — ~3.2× lower at 100× contour length. [2/3 — DS2 quantifies; DS1 cites Meese ≥7-cycle summation ~2×]
- **DS3's sharpest reframe [1/3 but correct on inspection]:** under the expectation identity the seam is **not a mean edge at all** — it is a discontinuity in noise *correlation/variance*, i.e., a texture boundary. Texture-variance steps are independently salient ("variance is salience," Victor lab), and a √2 RMS step exceeds the ~10–15% texture-discrimination Weber fraction comfortably. This is also why budget equality across tiles (L13) is load-bearing.
- Partial mitigation: a 1-px seam viewed at native 1:1 sits near Nyquist where CSF is poor; the dangerous regime is intermediate zoom mapping the seam to ~2–5 cyc/deg at the eye. Gate at multiple simulated viewing distances.

**Unanimous disposition:** the analytic bound is necessary, not sufficient. **Acceptance = empirical HDR-VDP-3 (detection task, calibrated P(detect) map) along every seam, at several viewing distances. FLIP is triage only** — documented insensitivity to low-contrast/masking phenomena; not calibrated for detection. Cheap standing insurance: **jitter tile-grid offsets between passes** so truncations never align on one line across the merged composite [2/3]. Escalation only if the gate flags: small overlap halo with shared-orbit deposition to restore cross-seam covariance [2/3], done lazily — most seams will pass [DS3].

### 1.5 Display stack
- **Local Laplacian Filters** (Paris/Hasinoff/Kautz 2011; fast variant Aubry 2014, public implementations) are the principled halo-free local-contrast operator; the blurred-mean white field is unsharp-mask-class and *will* halo at strong local gain near the body cusp. L7 as written overclaims — relax to "no *naive* spatial operators; edge-aware pyramid operators permitted; the raw negative stays pointwise." [3/3]
- **Lupton 2004** formula for color: `out_c = d_c · asinh(Q·I)/(Q·I)`, I = shared intensity — preserves channel ratios **exactly** (multiplicative shared scaling), where our current `(d_c/W)^(1/γ_local)` compresses hue ratios by the power. The astronomy recipe for tuning: stretch until background noise is just visible; balance so noise is neutral gray. [3/3]
- **Per-level grading precedent exists** (HiPS, pathology, map LOD) and the known artifact is exactly the one already engineered against: tone "breathing" under level cross-fade; keep the global component identical across levels, ramp only the local term. [3/3]
- **Point binning:** keep it in the raw master (unbiased negative); apply a small tent/bilinear reconstruction **only at pyramid/display generation** where blur is acceptable. Splatting into the master would inject spatial correlation for no benefit. [DS3's resolution; consistent with all three; adopt]

### 1.6 Delivery and infrastructure
- **ISO 21496-1:2025 gain maps** (published 2025-07-07): SDR base + gain map = both prints in one file. Decode support mid-2026: Chromium, Android 15, iOS/iPadOS 18, macOS 15; Firefox no; **creation tooling is the bottleneck**; libvips has gainmap support [DS3]. **No OpenSeadragon-class HDR tile viewer exists** — the dynamic-range axis and the zoom axis do not collapse in 2026. **Deliverable set: SDR pyramid (interactive zoom) + gain-map HDR master (the hero print).** [3/3]
- **Tile codecs:** JPEG q95 4:4:4 stays the safe served format (OSD AVIF support patchy [DS3]; AVIF at 94.9% browser support is the alternative [DS2]); **JPEG XL for archival masters** (32-bit, terapixel support, lossless; browser decode still thin — Chrome 145 behind a flag). [2-3/3]
- **OME-Zarr for the raw negatives fleet** (chunked, cloud-native, n-dimensional — fits R/G/B/Σw² channels natively); DZI/IIIF only as the served viewer layer. [3/3]
- **libvips:** don't `arrayjoin` tens of thousands of tiles in memory (documented access-violation, issue #527); assemble a tiled pyramidal BigTIFF and let `dzsave` stream from it. [3/3]
- **OpenSeadragon:** use DZI **Overlap=1** (Overlap=0 shows 1-px lines under linear filtering at non-integer zoom); force `hasTransparency=false` for PNG tiles; never serve 10⁵–10⁶ tiles as loose files on a static bucket — pack (zip/szi), use a IIIF/tile server, or Zarr range reads behind a CDN; R2 (zero egress) for serving, B2 for cold raws. [3/3]
- **Print/exhibition:** reflective prints cap at Dmax ~2.0–2.3 — for a near-black image, **backlit (Duratrans-class) or emissive OLED/LED wall** is the right medium and pairs with the HDR master; at 300 DPI the 3.2 GP rung is a ~1.9–2.4 m mural; museum-standard OSD touchscreen kiosk covers the nose-on axis. [3/3]

### 1.7 Compute
- Consumer GPUs win; tile-per-GPU is optimal; no NVLink needed (5090 doesn't have it anyway). H100-class on this workload confirmed poor value (~3–8× worse per dollar at June-2026 prices — the "5–10×" claim was slightly optimistic [DS3 calibration]). [3/3]
- GPU-side throughput leads worth one benchmark day [union of returns]: warp-aggregated atomics (often automatic in modern nvcc), **split 32-bit lo/hi accumulators with periodic carry vs native uint64 atomicAdd** (64-bit atomics documented markedly slower in at least one HPC study [DS3]), Morton-sort-then-segmented-reduce vs raw atomics (skew study: contended atomics drop ~2× [DS1]; sort wins grow with bin skew), L2 persisting-window pinning for the hot core. Expected: meaningful but <10×; measure, don't assume.
- Prices (perishable, June 2026): 4090 ~$0.29–0.59/hr (spot floors lower), 5090 ~$0.55–0.80/hr typical (range wide), H100 PCIe ~$2.01/hr. Checkpoint-per-tile makes interruptible/spot safe by construction.

---

## Section 2 — Re-scoping under local context the researchers didn't have

### 2.1 What P0 already settled (research cannot relitigate)
P0 measured: uniform sampling at the 132.7 MP rung clears the dim-class N_eff gate with 10–50× margin at trivial budgets (82B proposals in 63 s); guided sampling at whole-figure zoom costs 26× per orbit and starves G/B. Uniform-only whole-figure rendering stands — **per rung, re-audited each rung** (B binds; headroom quarters per step; finer pitch reveals smaller-δ structure; λ is a per-rung dial where uniform-only = λ=1).

### 2.2 Where the seam findings actually bite, post-P0
The researchers answered the brief's tiled-render question, but P0 changed the map:
- **132.7 MP and 531 MP rungs: one-shot, no tiles, no seams.** (531 MP histogram ≈ 17 GB — fits a 24 GB 4090; rent one rather than tile, if local 16 GB is the only constraint.)
- **Uniform-only tiles (3.2 GP rung): Finding A vanishes entirely** (w≡1 → identical weight distributions by construction) and Finding B's amplitude is ~(orbit revisit count)/C — small but, per §1.4, *not* certifiable analytically because the seam is a correlation-texture boundary, not a mean edge. **The HDR-VDP-3 gate therefore stays mandatory at the 3.2 GP validation composite, even uniform-only.** Grid-jitter between passes costs nothing; do it anyway.
- **Guided tiled murals (miner off, boundary-map on): the full seam machinery applies** — frozen mixtures, λ floor pinned ≥0.3, equal budgets, jitter, HDR-VDP-3, escalation path. This is where the research's Finding-B work pays.
- Practical consequence: **near-term effort belongs on the grade/delivery side** (Lupton/LLF/HDR-VDP-3/gain-map/pyramid hosting), because P0 made whole-figure sampling cheap and seam risk is parked at the 3.2 GP gate.

### 2.3 One aesthetic guardrail the researchers couldn't know
All three recommend "replace your base grade with Lupton asinh." **Bo has already accepted a look** — the bottled nebular EQ (clip 4). The outcome metric is Bo's eye, not astronomy convention. Correct adoption order: keep the pinned EQ as the accepted G print; **pilot Lupton's exact-ratio color mechanism inside the local term** (it strictly dominates our power-law-on-shared-W for hue preservation); offer full Lupton asinh as an *alternative grade* for Bo to A/B from the same negatives — raw-first makes this a 5-minute experiment, not a commitment. Pin whichever wins as the canonical LUT (the pin-the-print discipline, now also adopted in proposal v2).

---

## Section 3 — Adjudicated disagreements between the three returns

1. **N_eff ≥ λ·Σw bound** — DS1/DS2 "survives weakly," DS3 "survives." **DS3 is right on the algebra:** with w ≤ 1/λ *enforced*, Σw² ≤ (1/λ)Σw, so the bound is deterministic. DS1/DS2's heavy-tail collapse concerns apply to *unbounded* weights (survey/IPW settings) — the defensive floor structurally suppresses exactly that failure [DS3's synergy point]. The surviving caveat: Kish-as-quality-proxy assumes weights uncorrelated with outcome; ours are deliberately correlated. Disposition: the bound stands as a floor; gate on the *measured* Σw² channel anyway (already implemented in `.bb64`), and verify once in the dimmest class per rung. Note the per-channel semantics already established: Σw² on the R gate is exact for R and conservative (safe direction) for G/B.
2. **RTX 5090 value** — DS1 "the bandwidth/L2 jump matters," DS2 "bandwidth largely wasted," DS3 "prime candidate, test directly." **Adjudication: nobody knows; the atomic path through L2/GDDR7 is not characterized in public benchmarks for this access pattern.** Disposition: 4090 fleets remain default; buy one hour of 5090 ($/orbit benchmark) before the 3.2 GP rung; 5090 becomes *necessary* only if a single one-shot histogram must exceed 24 GB — which tiling exists to prevent.
3. **Extended-edge visibility baseline** — 0.2–1% [DS1], "1% order but conservative" [DS2], "0.3–0.5%, no published single number, derive from CSF" [DS3]. Disposition: plan with **0.3–0.5% Michelson at the CSF peak**, cite the derivation posture per DS3, and let HDR-VDP-3 (which embeds the full CSF + masking) be the actual gate — the scalar threshold is for back-of-envelope only.
4. **Seligman terapixel** — detailed in DS1, listed in DS2, absent in DS3. Disposition: cite as existence-confirmed with thin methodology; don't lean on details beyond DS1's writeup without checking the primary (nebula.scottandmichelle.net).

---

## Section 4 — Adoption package for the v4 instance (ranked; recommendations, not directives)

### Now (proposal v3 + P1 scope)
1. **HDR-VDP-3 detection-task gate** into the P1 seam suite as *the* acceptance criterion (multiple simulated viewing distances; FLIP for fast triage only). Retire the analytic 2.3% bound to "design guidance" status. Add grid-jitter-between-passes as default behavior at any tiled rung. [§1.4; 3/3]
2. **Vocabulary + citations pass on the proposal** (Hesterberg, Kish, FW-CADIS, Lupton, Montage background-matching, MLT correlation). Half a day; converts the document from "invented" to "standing on five literatures," and imports their failure-mode canon. Add the FW-CADIS convergence check (deficit map stable under half-data bootstrap) to the between-pass loop. [§1.2–1.3; 3/3]
3. **Color mechanism pilot:** Lupton exact-ratio scaling (`d_c · f(I)/I`) as the local term's color path vs the current power-law-on-shared-W; A/B on the existing 64K raw negative — 5-minute regrades. Guardrail per §2.3: Bo's bottled EQ remains the G print unless his eye says otherwise. [3/3 + local context]
4. **Reconstruction filter at pyramid generation only** (1-px tent), never in the raw master. A/B vs point-bin on a high-filament region with HDR-VDP-3. [§1.5; 3/3]
5. **Local Laplacian pilot** as the L-term challenger (fast-LLF public implementation), gated on HDR-VDP-3 at the body cusp; if it wins, relax L7 to "edge-aware pyramid operators permitted in the grade; the negative stays pointwise." [3/3]

### Next (P2/P4 infrastructure)
6. **Benchmark day, GPU:** split 32-bit lo/hi accumulators vs uint64 atomics; Morton-sort-then-reduce vs raw atomics on the hot core; one 5090 $/orbit hour. Adopt whatever wins measured $/orbit. [§1.7]
7. **Serving stack:** DZI Overlap=1 for new pyramids; pack tiles (szi/zip or IIIF behind a server) — never loose-file million-tile buckets; R2 for served artifacts, B2/cold for raw fleets; OME-Zarr for the 3.2 GP negative fleet (n-dim channels fit R/G/B/Σw²). BigTIFF-then-dzsave, never giant arrayjoin. [§1.6; 3/3]
8. **Gain-map HDR master** (ISO 21496-1) as the hero deliverable alongside the SDR pyramid; libvips gainmap path; expect creation-tooling friction; backlit/emissive for physical exhibition of the dark field. [§1.6; 3/3]

### Strategic
9. **Publish the three unanimous gaps** when the 3.2 GP rung ships: (a) cross-partition covariance / truncated-trace analysis for tiled density estimators (Finding B is original work — all three returns confirmed no prior art); (b) the cost-scaling law tying orbit-visit tail behavior to Shishikura's dimension-2 boundary; (c) the measured density ladder + count-floor diagnosis. Position: "first statistically-audited gigapixel Buddhabrot." [3/3]
10. **Owen–Zhou control variates** if guided murals show the λ floor dominating variance in well-guided regions (the documented cost of defensive mixtures); between-pass mixture-weight optimization (He & Owen 2014) is the upgrade path. [2/3]
11. Deep-zoom Buddhabrot via the df64 engine is **at or beyond documented state of the art** (no published perturbation-accelerated Buddhabrot exists); instrument for catastrophic cancellation in deposit coordinates — there is no glitch-detection analogue to borrow. Frontier, not catch-up. [3/3]

### Don't do [3/3 each]
Gigapanorama-style seam blending (tiles agree by construction; blending smears real structure) · MH/miner in any tiled render · single-tile multi-GPU sharding · FLIP-only seam certification · loose-file static hosting of mega-tile pyramids · datacenter GPUs for accumulation · splatting into the raw master.

---

## Section 5 — Corrections to the buddhabrot-main side (my own repo's homework)
1. `local_contrast_crop.py` verdicts should add the N_eff column (already TODO'd) **and** the visibility math should use 0.3–0.5% extended-edge baselines, not ~1%.
2. Our shipped DZI viewers use Overlap=0 per the historical convention; the 3/3 finding says Overlap=1 prevents 1-px filtering lines at non-integer zoom. Worth one regenerate-and-eyeball on the 16K regraded pyramid. (Not to be confused with the cp8320 stitcher-overlap regression — different layer.)
3. Our regrade operator's `(d_c/W)^(1/γ_local)` compresses hue ratios by construction; Lupton's multiplicative shared scaling preserves them exactly. Candidate regrade_dzi v2 experiment from the same 16K bin.
4. Our HF-bucket serving pattern for pyramids (loose tiles) is the documented anti-pattern at scale; fine at 4K-tile counts, wrong at 10⁵+.

---

## Section 6 — Research-quality notes
- The three returns are strongly convergent and citation-dense; spot-checks of the load-bearing items (Hesterberg bound wording, Shishikura theorem statement, Polat-Sagi factor-2, ISO 21496-1 date, libvips issue #527) are mutually consistent across independent runs, which is the strongest practical signal short of pulling primaries.
- Single-sourced items to verify before load-bearing use: Seligman methodology details [DS1]; Baldwin & Meese 2026 fourth-root preprint (not peer-reviewed — but the −¼ rule traces to Robson & Graham 1981, which is established); "variance is salience" Victor-lab framing [DS3]; Hivenet fixed pricing [DS3]; libvips native gainmap API surface [DS3].
- All prices/format-support claims are June-2026 perishable; re-verify at commit time.
- The unanimous dry holes (no truncated-trace literature, no Buddhabrot tail-exponent theory, no perturbation Buddhabrot, no HDR tile viewer, no noise-correlation-discontinuity psychophysics) are the novelty map: where the literature is silent, our measurements are the literature.

**Bottom line for the other instance:** the research kills one claim (severed-trace sub-visibility — replace with an empirical HDR-VDP-3 gate plus free jitter), names five of our inventions (adopt the vocabulary, inherit the failure canons), hands us two grade-side upgrades that are A/B-able from existing negatives this week (Lupton color path, local-Laplacian local term), settles the delivery stack (SDR pyramid + gain-map HDR master; OME-Zarr negatives; packed tiles on R2), and confirms the strategic position: the pixels have been done before — the rigor hasn't, and that's the artifact worth shipping alongside the wall print.
