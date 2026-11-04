# Final Ideas Brief — Tangential Directions for the Aneumo/Transolver Project

---

## TOP 3 RECOMMENDATIONS

### #1 — Size-Conditioned Hemodynamic Response Curves and Per-Aneurysm Danger Size (merged Ideas 1 + 14, reframed per adversarial checks)

**This is the single recommendation. Do this one.**

**Pitch.** Use the trained Transolver (12.96% WSS within-family — *exactly* the along-morph-axis regime) plus dense per-parent Aneumo downloads to trace rupture-linked markers — parent-normalized sac-mean WSS, low-shear area (LSA%), low-WSS burden, peak WSS — as a function of sac size across 100–150 parent aneurysms, ~25 size-conditioned morphs each. Deliver (a) the first population-scale atlas of how sac hemodynamics respond to enlargement, (b) a per-aneurysm hemodynamically-derived critical size ("danger size") replacing the one-size-fits-all 7 mm rule, and (c) a snapshot-to-curve forecaster tested under family-clean splits.

**Critical reframe (from the adversarial checks — non-negotiable).** Aneumo's morphs are *independent randomized inflations* of a fixed resected patch (offset d ∈ [0.5, 1.0], physician-reviewed for plausibility), not ordered growth sequences. So: never say "growth trajectory," "natural history," or "neurosurgeon-validated growth." Say **"size-conditioned hemodynamic response curves under Aneumo's randomized sac-inflation model."** Monotonicity becomes a *finding*, not an assumption. And the headline science must be **deviation from the scaling law**: Long et al. 2014 already published WSS ≈ a·V^b for n=1 (r = −0.925), and local data confirms log-volume explains R² 0.81–0.96 of mean WSS per family. The paper leads with what the power law *cannot* do — which parent anatomies destabilize earlier, later, or never relative to a·V^b, and whether families cluster into response phenotypes — with the power-law null in every results table.

**Headline claim if it works.** "Across 150 parent anatomies and ~3,750 CFD-grounded size stages, sac hemodynamic collapse is not universal: parent geometry stratifies aneurysms into distinct enlargement-response phenotypes, including a subpopulation whose low-shear burden never crosses rupture-associated thresholds — and a learned forecaster predicts a held-out aneurysm's full response curve, and its threshold-crossing size, from a single snapshot, beating the per-family scaling law."

**Why significant, not meta.** It targets the central controversy in unruptured-aneurysm management (small aneurysms rupture; the 7 mm rule fails; LSA is rupture-associated even ≤3 mm). The closest morph-CFD study is 3 aneurysms × 10 steps; the best real longitudinal series is n=34 with ~3 sparse timepoints (AJNR 2026 — cite it, position as real-growth/sparse vs synthetic/dense). The atlas is standalone science even with zero ML (CFD ground truth exists at every stage). And it flips your criticized result: within-family interpolation stops being leakage and becomes the validated core competence, with your relweight low-shear fix mattering most exactly where curves end.

**Plan on the 5080.**
- **W0 (2 days, gate, data already on disk):** on the 40–54 local families: per-family sac-volume spread, ID-order monotonicity (verified near-monotone locally), per-family power-law fits, LSA-proxy-vs-volume. Gate: enough families with usable spread AND non-flat LSA (one local family showed corr(V, LSA)=0.013 — quantify how common that is; "a third never destabilize" would itself be a finding).
- **W1–2:** index panel for 208 geometries × 8 flows (CPU, LSQ WSS pipeline); sac segmentation + parent-normalization via each family's aneurysm-removed sibling (a unique Aneumo affordance); atlas v0 + phenotype clustering; power-law baseline table.
- **W3–4:** models — (i) snapshot→curve regression (frozen geometry embedding + size fraction; trivial on 16GB), (ii) Transolver rollout on future morphs, (iii) per-family power-law null. Family-clean splits via `Connection.csv` (ships now — replaces chamfer-inferred families). Metrics: curve rel-L2, threshold-crossing-size error, concordance.
- **W5–6:** scale to 100–150 full families. Budget the download honestly: HF ships ~12 GB zips, ~2 parents/zip → 600–900 GB transfer; run as a multi-day background stream-extract-delete job keeping wall + near-wall band only (1–3 flow conditions). Cap at what disk allows; 100 families already 3× the entire prior literature combined.
- **W7–8:** deviation-from-scaling analysis, danger-size table with CIs (3 seeds), sensitivity bands over threshold definitions (labels are solver-relative — your own A3 finding), writeup + interactive atlas artifact shipping *derived scalar curves only* (CC BY-NC-ND forbids redistributing geometry/fields).

**Closest prior work and the difference.** [Long 2014 geometric scaling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3930299/) (n=1, hand-scaled — we do 150 anatomies and model the *residual*); [MacRaild 2023](https://pubmed.ncbi.nlm.nih.gov/37598472/) (3×10 morphs, sensitivity only); [AJNR 2026 paraclinoid longitudinal, n=34](https://www.ajnr.org/content/47/4/903) (real growth, 3 sparse stages — we are synthetic but dense and at scale); [Aneumo itself](https://arxiv.org/abs/2505.14717) benchmarks only static field prediction — no published work uses its families as size-ordered objects. Both halves survived adversarial novelty checks (NOVEL_ENOUGH).

**Biggest risk + mitigation.** The "flat-family / narrow-spread" risk: if most families span little volume or never cross thresholds, the forecasting task thins. Mitigation is the W0 gate on data already local — you know within two days, before downloading a byte — and the descriptive atlas + phenotype heterogeneity result survives either branch. Second risk: reviewers attack synthetic-growth language; mitigated entirely by the response-curve framing and by validating the WSS-drop/LSA-rise signature against the published longitudinal series. Third: steady-state only — state up front these are steady-flow analogues (no OSI/RRT).

---

### #2 — Rupture-Risk Region Segmentation (Idea 13)

**Pitch.** Change the target from WSS field regression to probabilistic segmentation of the clinically-thresholded danger zone: wall regions below a parent-referenced WSS threshold, scored with Dice/IoU, LSA% error, and calibration (ECE), under family-clean splits — asking whether the *clinical target* survives cross-family where field regression fails (78–128%).

**Headline claim if it works.** "Operators that fail catastrophically at cross-patient field regression can still localize the CFD-defined rupture-risk region with clinically usable Dice and calibrated confidence" — or the equally publishable measured negative.

**Why significant.** LSA is what clinicians actually threshold (top-3 feature in ML rupture classifiers), and a relative-threshold mask is robust to the inter-solver absolute-WSS variability that blocks clinical claims about raw fields. Bonus feasibility unlock: the task lives on the wall (7–15k nodes vs 122–271k volumetric), making graph/equivariant operators — the field's fix for position memorization — affordable on 16GB for the first time. Wall-band-only storage also collapses per-parent disk cost, reaching 300+ parents.

**Plan.** W1: three threshold variants (0.4 Pa absolute; <10% parent mean via aneurysm-removed sibling; mean−1SD), masks for 208 geometries, stability audit across 8 flows. W2–3: regress-then-threshold Transolver vs direct segmentation head vs wall-only PointNet++/GNN, within- vs cross-family. W3–5: wall-band strided download to 300+ parents (check first whether HF now exposes per-case file paths; if zip-granular, cap at 100–150). W5–7: calibration, threshold sensitivity, "is it just geometry?" controls (multi-Re, aneurysm-removed). W8: writeup.

**Closest prior work and the difference.** Must cite [Niemann BVM 2021](https://link.springer.com/chapter/10.1007/978-3-658-33198-6_25) (2-class *high*-WSS segmentation, tiny artificial models) and the [coronary GDL paper reporting Dice 0.88 on thresholded high-WSS](https://www.sciencedirect.com/science/article/pii/S0010482526001460) (post-hoc eval of regression, not a trained target); position against [Garnier 2512.09013](https://arxiv.org/abs/2512.09013) (cross-patient field regression works with graph transformers — our question is whether the clinical target survives where it doesn't, morph-family-controlled, consumer compute). Low-WSS/LSA as *the learned target* with calibration and leakage-controlled splits is unclaimed (check verdict: NOVEL_ENOUGH).

**Biggest risk + mitigation.** Within-family may be near-saturated (danger zone ≈ dome geometry) while cross-family fails — thin-paper risk. Mitigation: multi-Re/aneurysm-removed controls make "just geometry" testable, and the negative branch lands on your verified stratified-metrics/seeds gap as a measured novel result. Call it a "steady-flow analogue of LSA."

---

### #3 — Virtual WSS Sensor (Idea 4) — only with the repositioning, and with a kill-gate

The check verdict was CROWDED: LoFNO owns degraded-aneurysm-flow→WSS, the npj 2026 physics-constrained GNN owns "amortized aneurysm WSS in seconds," and conformal-for-operators is off-the-shelf. The surviving delta is the intersection only: **measurement-conditioned + NS-co-trained + per-vertex conformal + low-WSS-region metrics**, evaluated against a *geometry-only ablation*.

**Headline if it works.** "At true 4D-flow resolution, degraded velocity measurements carry recoverable information about sac WSS beyond what geometry alone predicts — and physics-constrained amortized inference extracts it with calibrated per-vertex intervals."

**Plan.** W1–2: MR forward model — follow the published literature (k-space truncation/Gibbs, venc phase noise, segmentation jitter), not invented box-averaging. W3: **kill-gate** — geometry-only baseline vs degraded-velocity-conditioned model; if velocity input adds nothing at 0.5–1.0 mm (a 5–10 mm sac is a handful of voxels), stop or pivot to the resolution-threshold question ("at what voxel size does measurement stop informing WSS?" — itself publishable). W4–6: NS co-training + test-time refinement, cross-family rescue test on the 8-arm protocol. W6–8: split-conformal over noise realizations and held-out families, low-WSS metrics, PINN hours-vs-seconds contrast.

**Biggest risk.** Circular validation — degradation operator and labels both come from your CFD, and no in-vivo/phantom ground truth exists. Mitigation: hunt for one public in-vitro phantom set; otherwise scope every claim as "under a literature-standard MR forward model." This is why it ranks third despite the second-highest panel score.

---

## WORTHY MENTIONS

- **Idea 8 — Surveillance Twin (23.6).** Deliberately absorbed into #1: its one genuinely new experiment (train on small-sac stages, test extrapolation to enlarged stages, conformal bands widening with morph step) should be *a section of #1's W3–4*, not a separate project. A mentor who values UQ may want it promoted to the centerpiece.
- **Idea 15 — Pulsatile Indices Without Pulsatile CFD (19.3).** Scored low but is the cleanest self-contained project on the list: Aneumo's ~1,000 transient cases exist, OSI/RRT carry half the rupture association and steady data cannot give them, and "steady CFD + learning replaces transient CFD, 50× cheaper, with error bars" is a crisp exportable claim. Low novelty risk, low glamour; a pragmatic mentor might prefer it.
- **Idea 7 — Geometry-Aware Conformal with a Chamfer OOD Gate (22.3).** Minimal compute, turns the leakage discovery into a trust mechanism, and stacks onto *any* of the top 3 rather than competing with them.

---

## HONEST COMPARISON WITH THE PREVIOUSLY-RECOMMENDED PATH

The leakage-audit paper + mesh-GNN feasibility path is rigorous, nearly finished in spirit, and safe — but it is referee work: its contribution is telling the operator-learning field how to evaluate, not producing a scientific or clinical object. The right move is **combination, not replacement**, and it is unusually clean here: (a) #1 *is* the constructive twin of the audit — the same 12.96%-within-family result appears in both papers, once as a leakage warning and once as the validated engine for the clinically-correct regime, so the audit becomes the methods backbone rather than the headline; (b) Idea 13 literally *contains* the mesh-GNN feasibility study — wall-only graphs are the first setting where equivariant operators fit on the 5080, so the GNN feasibility stops being a standalone deliverable and becomes #2's strongest baseline arm; (c) the dense-family download in #1's W5–6 is the same data acquisition #2 and Idea 8 need, so weeks are shared, not duplicated. Concrete recommendation: finish and submit the leakage audit as the short rigorous paper it is (it de-risks nothing by waiting), fold the mesh-GNN feasibility into #2 as a baseline, and make #1 the next phase's main effort — its W0 gate costs two days on data already on disk before any commitment is made.

---
*Caveat: one finalist ('Surveillance Twin' calibrated-UQ idea) failed its adversarial novelty check on a transient API error — plausible but unverified.*
