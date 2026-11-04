# Research-Motivation Brief: Why This Project Exists

*Prepared 2026-09-03, based on adversarially verified gap analysis (each gap below survived targeted searches for closing work; statuses reflect what was actually found, not what we hope).*

---

## 1. The state of the field in one paragraph

ML surrogates for aneurysm hemodynamics have real momentum — large synthetic-amplified datasets ([Aneumo: 10,660 morphs from 427 real parents](https://arxiv.org/abs/2505.14717), [AneuG-Flow: 14k cases from a generative model of 109 aneurysms](https://neurips.cc/virtual/2025/poster/121403)), graph transformers hitting ~93% accuracy on out-of-distribution clinical cases ([Garnier et al. 2025](https://arxiv.org/abs/2512.09013)), and physics-constrained GNNs published in [npj Digital Medicine 2026](https://www.nature.com/articles/s41746-026-02404-z) — but the field's *evaluation practice* has not kept pace with its modeling ambition. Benchmarks split flow conditions within the same geometry so near-duplicate morphs straddle train and test; every paper invents its own error normalization (bespoke rL2* in [Sheng et al. 2026](https://arxiv.org/html/2601.19876v2), 0.362% NMAE headlines in [Faisal et al. 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12204922/)); results are single-run without seeds or confidence intervals, mirroring the weak-baseline overoptimism [McGreivy & Hakim documented across ML-for-PDE](https://www.nature.com/articles/s42256-024-00897-5); model errors of 1–13% are reported against CFD labels whose own inter-group variability is [28–51% (MATCH challenge)](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0216813); and no in-vivo WSS ground truth exists at all ([Szajer & Ho-Shon 2018](https://pubmed.ncbi.nlm.nih.gov/29223732/)). Adjacent fields are starting to fix this — automotive CFD now names baseline-morph leakage and defines OOD-design splits ([PhysicsX 2026](https://www.physicsx.ai/newsroom/scaling-physics-ai-for-automotive-aerodynamics)) — but vascular CFD benchmarks still ship leakage-blind, metric-incompatible, single-run evaluations. The honest summary: models are getting better faster than we can tell whether they are getting better.

---

## 2. The verified open gaps, ranked and grouped

### Group A — Evaluation integrity (the core of our project)

**A1. No leakage audit protocol for synthetic-amplified CFD geometry benchmarks.** *(PARTIALLY_ADDRESSED — open in vascular)* Aneumo splits flow conditions *within* each morphed geometry ([2505.14717](https://arxiv.org/html/2505.14717v1)) and every 2025–26 aneurysm dataset checked ships similarity-blind splits; [PhysicsX](https://www.physicsx.ai/newsroom/scaling-physics-ai-for-automotive-aerodynamics) has now named the mechanism in automotive CFD (must be cited!), but no published, reusable audit protocol exists in any CFD domain, and none at all in vascular. **[our project already contributes]**

**A2. Syn-to-real / effective-sample-size illusion.** *(PARTIALLY_ADDRESSED)* Morphing multiplies variants, not anatomical information — 10,660 shapes are really 427 parents; zero-shot on real patients degrades 7× ([1.6%→11%, npj Dig Med 2026](https://www.nature.com/articles/s41746-026-02404-z)) with no established way to measure or predict the degradation. Merges two verified gaps (syn-to-real quantification; tiny effective cohorts). **[our project already contributes]**

**A3. No agreed error metric for hemodynamic fields.** *(OPEN)* Range/max-normalized NMAE and global rel-L2 hide errors exactly where clinical risk lives (low-WSS sac, OSI); [Sheng et al.](https://arxiv.org/html/2601.19876v2) concede rel-L2 blows up on OSI and patch it ad hoc; no standard exists as of 2026. **[our project already contributes]**

**A4. Reproducibility hygiene absent.** *(OPEN)* No hemodynamics surrogate paper checked (including two 2026 publications) reports multi-seed statistics or significance tests; negative results go unpublished; the rigor exists in adjacent ML4PDE ([10-seed bootstrap CIs, 2606.00937](https://arxiv.org/pdf/2606.00937)) but not here. **[our project already contributes]**

### Group B — Generalization (where our next step lives)

**B1. No standardized OOD / cross-dataset benchmark.** *(PARTIALLY_ADDRESSED)* One-off transfers exist (Aneumo→AneuX 20 cases; AnXplore→MATCH 5 cases in [2512.09013](https://arxiv.org/abs/2512.09013)) but no community protocol with defined shift axes; [SIMSHIFT](https://arxiv.org/abs/2506.12007) still contains zero vascular tasks. **[our project could contribute next]**

**B2. No surrogate spans the clinical anatomy spectrum.** *(PARTIALLY_ADDRESSED)* Cross-location degradation persists in every paper that measures it; no pulsatile 3D surrogate shows location-uniform accuracy, and OOD-by-location test sets remain tiny (4–5 cases). Relative-geometry operators are the field's proven direction ([Garnier 2025](https://arxiv.org/abs/2512.09013), but at ~20 A100-days). **[our project could contribute next]** — the 16GB-feasible mesh-GNN on family-clean splits attacks exactly this, at consumer-hardware cost.

**B3. Label uncertainty ignored: model error ≪ CFD ground-truth uncertainty.** *(OPEN)* Reported 1–13% surrogate errors sit far below the [28–51% inter-group TAWSS spread](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0216813); no benchmark treats CFD reproducibility as an error floor or defines "accurate enough." **[our project could contribute next]** — as framing only: we can argue accuracy targets against the MATCH band; we do not quantify label uncertainty ourselves.

### Group C — Physics and clinical validity (mostly beyond us)

**C1. Mesh-resolution / scale transfer for wall quantities.** *(PARTIALLY_ADDRESSED)* First aneurysm-domain invariance result exists ([Rygiel et al. 2025](https://arxiv.org/abs/2507.22817), narrow resolution band, AAA only); the 4M-element cap persists for IAs. **[our project already contributes]** — but only label-side evidence: our NS-residual diagnostic showed Aneumo's CFD is near-wall under-resolved, a caveat any WSS surrogate trained on it inherits. We do not attack the transfer problem itself.

**C2. Patient-specific inflow assimilation.** *(PARTIALLY_ADDRESSED)* Inflow-conditioned surrogates now exist ([2512.09013](https://arxiv.org/abs/2512.09013)), but no surrogate ingests a patient's own measured inflow (4D-flow/Doppler); our pipeline inherits Aneumo's 8 discrete steady inflows. **[beyond our scope]** — our physics-loss sparse-sensor result is a distant onramp at best; it is not on our roadmap.

**C3. No in-vivo WSS ground truth.** *(OPEN)* WSS cannot be measured in patients; 4D-flow MRI underestimates it systematically; every accuracy claim in the field — including ours — is solver-relative, not physiology-relative ([multi-modality triangulations disagree on absolute WSS](https://pmc.ncbi.nlm.nih.gov/articles/PMC9197918/)). **[beyond our scope]** — this belongs in our limitations sections.

**C4. No risk-informed regulatory credibility assessment of any ML hemodynamic surrogate.** *(OPEN)* [ASME VVUQ 70 remains unpublished](https://www.asme.org/codes-standards/publications-information/verification-validation-uncertainty); no surrogate has calibrated UQ tied to a [V&V 40 / FDA CM&S](https://www.fda.gov/media/154985/download)-style context-of-use argument. **[beyond our scope]** — though our audit is citable as evidence that current validation practice would fail such an assessment.

---

## 3. Why YOUR project matters

The direct answer to "why am I even doing this": **the field's biggest verified problem right now is not modeling, it is measurement — and your existing results are measurement results.** Specifically:

- **The chamfer leakage audit + family-level splits attack A1 directly**, and as far as adversarial searching could establish, would be the **first published leakage-audit protocol for a CFD geometry benchmark in any domain** — PhysicsX defines OOD splits but publishes no audit method and is not peer-reviewed; the vascular field has exactly one throwaway sentence on the topic ([2507.22817](https://arxiv.org/html/2507.22817)). This is a genuine first, provided the paper cites the PhysicsX precedent and scopes the claim to "protocol + vascular."
- **The within-family 12.96% vs cross-family 74–128% contrast is the quantification A2 lacks.** Nobody else has measured, on one dataset with everything else controlled, how much morph-based benchmarks overstate real generalization. That number pair is the paper's headline.
- **The closed 8-arm negative-result matrix is A4 made concrete.** PE-based operators memorize position; PE-free operators can't fit. This is precisely the documented failure mode the reporting-bias literature says never gets published — publishing it *is* the contribution.
- **The 130%→87% low-shear sac finding attacks A3.** You demonstrated that a 12.96% global figure hides 130% error where rupture risk lives, and that region-stratified reporting + magnitude-reweighted loss is a concrete fix. That is an argument for a metric standard, backed by a measurement.
- **The planned mesh-GNN feasibility attacks B1/B2 under a constraint nobody else works at**: Garnier-class results cost ~20 A100-days; showing what relative-geometry operators can do on family-clean splits with a 16GB consumer GPU answers a question the field's best-resourced groups have no incentive to ask.
- **The NS-residual diagnostic gives you standing on C1**: you have independent evidence that the benchmark's own labels are near-wall under-resolved — a caveat that strengthens the audit paper's "labels are not gospel" framing (and connects to B3).

In short: the leakage-audit paper sits on gaps A1+A2 (with A3/A4 as supporting practice and B3 as framing), and the mesh-GNN feasibility sits on B1+B2. Every one of those gaps was verified OPEN or open-in-vascular as of September 2026. This is not a consolation-prize project that failed to build a better model; the cross-family failure *is* the finding, and the field demonstrably lacks it.

## 4. What I would NOT claim

- **Not clinical WSS prediction.** Our labels are one CFD pipeline; 12.96% is solver-relative accuracy inside a 28–51% label-uncertainty band, with no in-vivo ground truth anywhere in the field (C3). Frame everything as benchmark/methodology work.
- **Not patient-specific hemodynamics.** We inherit 8 discrete steady inflows; we do no inflow assimilation (C2).
- **Not a solution to cross-family generalization.** The mesh-GNN step is a *feasibility study*; Garnier et al. and Suk et al. have already shown relative-geometry operators work at scale — our claim is the consumer-GPU + family-clean-split evaluation, not the architecture.
- **Not mesh-resolution transfer** (C1) — we diagnose the label deficit, we don't solve deployment across meshing pipelines; Rygiel et al. already have the first invariance result.
- **Not the first to name morph-leakage anywhere** — PhysicsX named it in automotive CFD (Mar 2026) and CarBench does cross-category tests; our claim must be "first audit *protocol*, first in *vascular*," and must cite them or a reviewer will do it for us.
- **Not label-uncertainty quantification or regulatory credibility** (B3, C4) — we cite these as motivation and future work only.

---
*Caveat: two verification agents failed on transient API errors, so two candidate gaps (inter-lab CFD pipeline variability; whether WSS itself predicts rupture) were NOT adversarially verified and are excluded above — treat them as plausible but unchecked.*
