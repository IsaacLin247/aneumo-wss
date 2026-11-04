# Hemodynamics evidence review

Search and verification date: **17 September 2026**. This is a selective, critical narrative review of primary research, not a systematic review or proof that no competing paper exists. The accompanying BibTeX contains 24 selected sources. Each numbered source note is deliberately under 200 words. Full-text access below means the indicated sections were inspected, not that every supplementary item was independently reproduced. Abstract-only evidence is explicitly labeled. Publication status was checked against publisher/proceedings, PubMed, institutional author records, arXiv and Crossref metadata; author formatting follows those records.

## Synthesis and defensible project boundary

The strongest coherent question is: **Can a verified, goal-oriented correction identify and reduce low-shear endpoint errors in aneurysm flow surrogates on unseen parent anatomies and changed boundary conditions, at lower total cost than conventional CFD?** This is an inference from the combined literature, not a finding established by any one source. The contribution must be the effective correction/error decision and its evidence. Generic WSS prediction, physics residual losses, active CFD selection, low-shear uncertainty quantification, shape interpolation, and sparse-data reconstruction already have direct precedents.

A normalized low-shear area curve is a useful computational target, not a clinical risk score: for predeclared sac surface S and parent reference region P, define w(x)=|tau_w(x)|/mean_P|tau_w| and A(c)=area{x in S:w(x)<c}/area(S). Study a preregistered range of c rather than optimizing a threshold on the test set. Its area weighting, reference region and segmentation are part of the measurement definition. Report the unnormalized curve or physical-WSS summaries too: normalization may conceal scale errors and denominator uncertainty. No universal low-WSS clinical cutoff is established by this review.

The numerical experiment must separate four errors: surrogate approximation relative to its training solver, discretization/traction extraction error, uncertain geometry/BC inputs, and physiological model discrepancy. A correct comparison never combines these into one alleged irreducible floor. Classical dual-weighted residual/adjoint correction should be implemented first and compared against the same verified CFD solver with coarse-to-fine refinement and surrogate warm starts. A learned adjoint/correction is worthwhile only if its amortized cost and out-of-parent accuracy beat those controls. A residual is a feature, not automatically a calibrated error certificate.

For the proposed endpoint, the hard threshold makes the functional nonsmooth. A smooth surrogate may enable differentiation, but its smoothing bias must be measured against the actual area curve. Mass conservation, tangential traction, viscosity units, surface integration, parent normalization and an analytic Poiseuille check precede training. The FEM WSS study below makes clear that a velocity fit or visually plausible wall map does not verify WSS. A wall-only WSS predictor also does not supply the full velocity/pressure state needed for a Navier–Stokes residual and conventional adjoint; the correction architecture must state how that state is obtained.

## Dataset provenance and surrogate generalization

### 1. Li2025Aneumo — large synthetic family dataset

**Source/status:** [arXiv v1, 2025](https://arxiv.org/html/2505.14717v1); preprint, no later journal status verified. **Access:** full text; dataset construction and benchmark appendix “Evaluation settings.”

The inspected version describes 427 original geometries, 10,660 synthetic geometries and eight steady mass-flow settings, giving 85,280 simulations. Synthetic nonrigid deformations provide controlled related shapes, not observed longitudinal growth. Grouping all descendants and flow settings of an original anatomy is necessary when asking about new-parent generalization. The paper's several benchmark settings must be assessed separately; the family structure alone does not establish that every published test leaked. A current repository search snippet advertises 95,940 WSS cases, which differs from this paper version. This review did not independently download that complete release: record version, manifest and checksums before claiming field availability. **Exclusion:** neither scale nor random deformation makes a first longitudinal dataset or temporal prediction study.

### 2. Ding2025AneuGFlow — synthetic cerebral anatomy and pulsatile subset

**Source/status:** [NeurIPS 2025 final paper](https://papers.neurips.cc/paper_files/paper/2025/file/e2b8ff0035bc9f572a7deefbcbea85bc-Paper-Datasets_and_Benchmarks_Track.pdf), DOI 10.52202/085713-5152. **Access:** full-text dataset construction/description, especially Sections 2–3 and benchmark abstract.

The authors provide 14,000 steady and 200 pulsatile cases, generated from a model trained on 109 MCA bifurcation anatomies, with sac and parent-vessel variation. Surface correspondence is constructed by subdivision and WSS interpolation; it is not solver-native traction at every released point. Their reported 4.67% relative L2 result concerns normalized WSS patterns and must not be quoted as absolute WSS accuracy. This is a useful candidate for an external synthetic/solver distribution, but MCA-only generative provenance, interpolation and shared training-source distributions limit claims of clinical independence. **Exclusion:** geometry-conditioned WSS, extensive synthetic shape variation, and standardized correspondence are established. A new dataset must add controlled uncertainty, verified endpoint errors or another explicit missing dimension.

### 3. Goetz2024AnXplore — controlled FSI comparison

**Source/status:** [published full text](https://doi.org/10.3389/fbioe.2024.1433811), Frontiers in Bioengineering and Biotechnology 12:1433811 (2024). **Access:** Methods, dataset construction and CFD/FSI results.

AnXplore models 101 IntrA-derived aneurysm sacs on a shared idealized toroidal parent artery, with fluid and fluid–structure simulations. Consequently it contains real sac variation but not 101 independently observed complete vascular trees. It can support a controlled check of anatomy and wall-model sensitivity, with careful harmonization of fluid properties and boundary conditions. The study uses its own mesh and finite-element choices; labels from it cannot be presumed interchangeable with another solver. **Exclusion:** it is not a direct validation of patient-specific growth or of generalization to arbitrary cerebral vasculatures. Its stronger role is a deliberately different controlled test setting.

### 4. Rygiel2025WSS — direct external longitudinal surrogate precedent

**Source/status:** [arXiv v1](https://arxiv.org/html/2507.22817v1), 2025; preprint status retained. **Access:** Sections 2.1–2.2, 3.5 and Discussion.

A geometric-algebra transformer estimates transient WSS in abdominal aortic aneurysms. Training/validation uses 100 patients; the separate longitudinal dataset contains 29 patients and 118 scans, with up to seven scans per patient over up to ten years. Evaluations address morphology, boundary-condition conditioning, topology, mesh resolution and consistency across remodeling. This is substantial prior art for longitudinal evaluation, although aortic and cerebral domains differ. Reconstructing hemodynamics on observed follow-up geometries does not predict future aneurysm growth. **Exclusion:** “first longitudinal WSS surrogate,” “first evaluation across remodeling,” and generic mesh/BC generalization claims are unavailable. A cerebral project should define a new endpoint correction or scientific question rather than rely on anatomy alone.

### 5. Rygiel2026Active — active CFD labeling already exists

**Source/status:** [author institution publication record](https://pure.amsterdamumc.nl/en/publications/active-learning-for-deep-learning-based-hemodynamic-parameter-est/), DOI 10.1007/978-3-032-17734-6_11; STACOM 2025, proceedings published 2026, LNCS 16459:108–118; [2025 preprint](https://arxiv.org/abs/2503.03453). **Access:** abstract and bibliographic record; not a full methods audit.

The study selects CFD labels through geometric variation, ensemble uncertainty and physical consistency, evaluated for velocity estimation in synthetic coronary bifurcations. It reports reductions of up to 50% in required samples for its setting. This is sufficient to rule out novelty based merely on “query CFD using uncertainty or residuals.” It does not establish a calibrated error decision for a cerebral low-shear endpoint. **Required comparator:** random labeling and these acquisition families under identical simulation/training budgets. A more specific new claim could be endpoint-targeted correction/allocation with measurable cost savings, but novelty requires comparison with the broader numerical-method literature too.

## Verification and uncertainty in reference hemodynamics

### 6. Brunatova2025WSS — numerical WSS evaluation is itself a research issue

**Source/status:** [published DOI](https://doi.org/10.1002/cnm.70086); [full-text preprint](https://arxiv.org/html/2501.02987v1); IJNMBE 41(9):e70086 (2025). **Access:** Theory/WSS evaluation, Methods, Results and Limitations.

This compares stabilized P1/P1 and Taylor–Hood P2/P1 elements, projection spaces and a boundary-flux WSS evaluation on analytic benchmarks and two aneurysm geometries. Convergence and robustness depend on the combination of geometry, discretization and traction extraction. Boundary-flux recovery is not universally superior: pressure sensitivity appears in image-based cases. Projecting discontinuous stresses into continuous spaces can introduce artifacts. P2/P1 gives stronger mesh robustness for mean WSS and LSA in the aneurysm examples. **Implication:** independently verify the endpoint on mesh refinements and native traction, not only interpolated velocity. **Exclusion:** lower neural-model error against a numerically fragile target is not established physical improvement.

### 7. Evju2017Resolution — global correlation can hide per-case error

**Source/status:** [published full text](https://doi.org/10.1371/journal.pone.0177566), PLOS ONE 12(6):e0177566 (2017). **Access:** Methods, Results and Discussion.

A resolution study across 38 MCA aneurysms evaluates the robustness of standard hemodynamic metrics. Several aggregate quantities correlate strongly between resolutions, while individual differences and more complex flow indicators deserve separate scrutiny. High correlation is not equivalent to small absolute endpoint error. **Implication:** use paired per-parent error distributions, agreement plots and endpoint-specific convergence, not only pooled node correlations or rank agreement. The study does not establish that any arbitrary mesh is adequate, nor that steady flow is sufficient for all objectives. A new correction study should use a declared high-resolution reference with its own residual uncertainty reported.

### 8. ValenSendstad2018Challenge — pipeline variability, not an error floor

**Source/status:** [published full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC6290689/), Cardiovascular Engineering and Technology 9:544–564 (2018), DOI 10.1007/s13239-018-00374-2. **Access:** Challenge design, centralized analysis, Results, Caveats.

Twenty-six teams submitted 28 solutions for five MCA cases, with freedom over segmentation, boundary conditions and solver setup. The resulting WSS dispersion demonstrates real between-workflow variability; normalization reduced some differences without eliminating disagreement in all metrics. The challenge does not provide a known physical truth and its spread is not a universal lower bound on error. It is therefore inappropriate to compare a neural test error to this spread and declare the model “within CFD uncertainty.” **Implication:** test and report uncertainty sources separately and evaluate normalization explicitly. **Exclusion:** blanket claims of clinically sufficient accuracy from challenge-level percentages are unsupported.

### 9. Voss2019MATCH — segmentation affects flow with common simulation conditions

**Source/status:** [published full text](https://doi.org/10.1371/journal.pone.0216813), PLOS ONE 14(5):e0216813 (2019). **Access:** Sections 2–4.

MATCH recruited 26 groups to segment three image datasets containing five aneurysms. Seventy-three transient simulations were then run with consistent conditions, more directly isolating segmentation effects than a challenge allowing all pipeline choices to vary. Geometry differences propagated into parent flow, neck inflow and WSS. The reported magnitude depends on the individual cases and pipeline. **Implication:** smooth random vertex noise is not automatically a faithful segmentation uncertainty model; perturbations should be tied to plausible lumen reconstruction differences and preserve anatomical validity. **Exclusion:** controlled segmentation variability is established prior art, and its results must not be generalized into a universal uncertainty floor.

### 10. Voss2025Workflow — normalized outputs retain workflow dependence

**Source/status:** [publisher DOI](https://doi.org/10.1016/j.compbiomed.2025.110018); [PubMed](https://pubmed.ncbi.nlm.nih.gov/40107023/), Computers in Biology and Medicine 190:110018 (2025). **Access:** abstract and publisher section snippets only.

The study examines eight workflow factors in four cases, including image reconstruction/segmentation, smoothing, rheology, boundary conditions, ostium and parent-vessel definition. Its abstract reports consequential uncertainty in normalized WSS and low-shear measures too. Thus selecting a parent reference region is an experimental choice, not a harmless postprocessing detail. A useful project should fix a reproducible default and include a sensitivity analysis. Because full methods were not accessible here, this review does not endorse a detailed ranking of individual uncertainty contributors or reproduce numerical effect sizes. **Exclusion:** normalization does not establish robustness to all plausible workflow changes.

### 11. Jansen2014Inflow — measured and generalized inflows differ

**Source/status:** [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/24651816/), AJNR 35(8):1543–1548 (2014), DOI 10.3174/ajnr.A3901. **Access:** abstract; publisher full-text access unsuccessful.

Thirty-six cases compare generalized inflows against patient-specific phase-contrast-MRI measurements. WSS and qualitative flow results can change with the boundary-condition choice. Geometry alone therefore does not identify an individual's actual hemodynamics. **Implication:** distinguish a conditional surrogate, given geometry and explicitly prescribed BCs, from a personalized prediction inferred without measured flow. Hold out flow settings separately from parent anatomies and evaluate their combination. The study motivates BC stress tests but does not justify assigning an arbitrary population-wide distribution to missing flow rates.

### 12. Chnafa2018Outflow — outlet strategy and model extent interact

**Source/status:** DOI [10.3174/ajnr.A5484](https://doi.org/10.3174/ajnr.A5484), AJNR 39(2):337–343 (2018). **Access:** abstract and publisher excerpts; no complete methods audit.

The paper compares outflow approaches, including zero pressure and flow-splitting strategies informed by vascular branching. The downstream truncation and choice of outflow treatment can interact. **Implication:** testing only inlet magnitude leaves another important conditioning variable unexamined. A limited but honest experiment can define one fixed outlet model and test plausible perturbations; it should not describe those values as measured physiology. This paper is a rationale for explicit outlet assumptions rather than a universal endorsement of one strategy across all anatomies.

### 13. Geers2014Steady — steady flow supports a bounded claim

**Source/status:** [PubMed abstract](https://pubmed.ncbi.nlm.nih.gov/24262847/), Journal of Biomechanics 47(1):178–185 (2014), DOI 10.1016/j.jbiomech.2013.09.033; author thesis chapter also located. **Access:** abstract and author chapter excerpts.

In twenty aneurysm cases, steady simulations at appropriate representative flow approximate selected time-averaged WSS measures reasonably well in that setting. This does not establish equality for every geometry or flow regime. A steady dataset cannot provide oscillatory shear index, phase-specific dynamics or arbitrary waveform-dependent endpoints. **Implication:** begin with a clearly defined steady endpoint if reference generation and verification require it, then use a small pulsatile subset to bound transfer. Do not call steady WSS “TAWSS” without an explicit approximation and validation.

### 14. Fleeter2020Multifidelity — low-shear UQ and computational allocation precedent

**Source/status:** [published manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC7182133/), [arXiv full text](https://arxiv.org/html/1908.04875v2), CMAME 365:113030 (2020), DOI 10.1016/j.cma.2020.113030. **Access:** Methods, Results, especially Section 5.4/Figure 12.

Multilevel multifidelity estimators combine 3D simulations across resolutions with 1D/0D models to reduce the cost of estimating uncertain hemodynamic outputs. The aorto-femoral examples explicitly include the percentage of wall area below a WSS threshold, alongside local TAWSS, flow and pressure quantities. Local quantities depend more on high-fidelity solves. This is direct prior art against “first low-shear UQ with selective expensive CFD.” Its target is statistical estimation over uncertain inputs, not necessarily a learned per-anatomy correction with abstention under parent/BC shift. **Required distinction:** compare objectives and total cost, and separate confidence in a Monte Carlo estimator from a patient/case-specific predictive interval.

## Morphology, longitudinal evidence and endpoint interpretation

### 15. Boussel2008Growth — small longitudinal correlation, not a risk rule

**Source/status:** [published full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC2661849/), Stroke 39(11):2997–3002 (2008), DOI 10.1161/STROKEAHA.108.521617. **Access:** Methods, Results and Discussion.

Seven aneurysms with serial imaging support an association between local enlargement and regions of low baseline WSS. This gives biological motivation for studying spatially resolved low-shear endpoints, but the cohort is small and observational. It does not establish that low WSS is the only relevant pathway, a transferable threshold, causal sufficiency, or prospective risk prediction performance. **Implication:** a computational project can improve the reliability of a hemodynamic descriptor without claiming to predict rupture or future growth. Actual longitudinal evaluation requires observed follow-up anatomy and suitable comparison cases.

### 16. Karnam2025Growth — competing flow-associated growth patterns

**Source/status:** [published manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC12129684/), Journal of Neurosurgery 142(6):1741–1750 (2025), DOI 10.3171/2024.9.JNS241208. **Access:** full-text indexed Methods, Results and Discussion; publisher metadata verified.

The authors analyze 67 growing aneurysms from 61 patients, identifying 88 growth regions. High-flow impingement and low/oscillatory flow patterns are both associated with regional growth, with anatomical differences. The data support competing hypotheses rather than the claim that one scalar low-WSS measure universally determines progression. The growing-only design also cannot directly estimate the probability that an unselected aneurysm will grow. **Implication:** evaluate low-shear reliability as a focused numerical question and acknowledge complementary high-shear/unsteady descriptors. **Exclusion:** a synthetic shape interpolation study cannot replace this type of longitudinal observation or establish a biological growth mechanism.

### 17. MacDonald2023Morphing — synthetic shape sensitivity is established

**Source/status:** [author manuscript](https://demacdo.github.io/files/macdonald_2023_morphing_2023-08-11.pdf), DOI 10.1016/j.cmpb.2023.107762, Computer Methods and Programs in Biomedicine 241:107762 (2023). **Access:** abstract and author/publisher method/results excerpts; not a complete supplementary audit.

Unsupervised interpolation between three source ACA aneurysms creates controlled geometry sequences. Hemodynamic complexity can change nontrivially even along smooth shape variation; average WSS and low-shear measures are comparatively robust and related to simpler morphological descriptors. **Implication:** use size, shape and simple flow scaling as baselines for scalar endpoints. **Exclusion:** “first controlled shape-to-WSS response,” “first synthetic progression,” or novelty based only on interpolating morphology is unavailable. Ordered deformation is not elapsed biological time, and nonlinear changes in a surrogate do not by themselves establish real flow transitions.

### 18. DInverno2025Mesh — published synthetic scaling surrogate

**Source/status:** [published DOI](https://doi.org/10.1016/j.cam.2025.116727), Journal of Computational and Applied Mathematics 470:116727 (2025); [preprint full text](https://arxiv.org/html/2410.03802v3). **Access:** geometry/scaling Methods, Results and limitations.

Mesh-informed reduced models are evaluated on scaled states derived from a single thoracic aortic aneurysm, including WSS/OSI-related outputs. This is a published 2025 paper, not merely an unresolved 2024 preprint. The observed geometry and imposed scale factors do not constitute a learned model of actual future growth. **Exclusion:** surrogate prediction under synthetic aneurysm enlargement is already established. A new project must improve the scientific question, validation or numerical method; increasing case count alone does not prove novelty. The paper title's rupture-risk language should not be imported as evidence of validated clinical risk prediction.

## Inverse reconstruction: adjacent but higher-risk project branch

### 19. Arzani2021NearWall — sparse velocity to WSS with PINNs

**Source/status:** DOI [10.1063/5.0055600](https://doi.org/10.1063/5.0055600), Physics of Fluids 33(7):071905 (2021); [preprint](https://arxiv.org/abs/2104.08249). **Access:** abstract and author manuscript excerpts, including sparse-data examples.

The study infers near-wall flow/WSS from sparse interior velocity information using physics-informed neural networks, with unknown inlet/outlet information in controlled aneurysm/stenosis examples. It directly precedes the generic proposal to recover WSS from sparse velocity samples using PINNs. The controlled numerical demonstrations do not establish robustness to actual clinical MRI observation operators, uncertain segmented walls or unrestricted unseen anatomy. **Implication:** a new inverse project would need an explicit measurement model, hard-constraint or classical inverse baseline, uncertainty tests and a new acquisition/recoverability result. Random CFD points plus Gaussian noise alone are a simulation study, not clinical data assimilation validation.

### 20. Sautory2024Denoising — unsupervised flow enhancement already extends to WSS

**Source/status:** [PubMed](https://pubmed.ncbi.nlm.nih.gov/38529728/), [author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC12768327/), Journal of Biomechanical Engineering 146(9):091006 (2024), DOI 10.1115/1.4065165. **Access:** abstract and indexed full-text methods/results excerpts.

A physics-informed framework denoises and increases resolution in vascular flow data, with generated three-dimensional geometries and WSS assessment. This precedes a general combination of geometry conditioning, noisy velocity reconstruction and wall-shear estimation. Noise models and geometric variation remain part of the experimental scope; reported CFD-based reconstruction quality does not establish clinical wall-traction ground truth. **Exclusion:** adding super-resolution or an autoencoder to a PINN is not sufficient differentiation. A useful new result would target a verified endpoint and explicitly measure failure under geometry/BC or observation mismatch.

### 21. Gormezano2026Bayesian — direct WSS reconstruction with quantified uncertainty

**Source/status:** [arXiv v1 full text](https://arxiv.org/html/2607.20224v1), first submitted 22 July 2026; preprint. **Access:** Sections 2.1.2, 2.5, 3.2–3.3 and Discussion.

Bayesian finite-element regression uses physics priors, exact no-slip constraints, a nonlinear MAP solve and a Laplace approximation to propagate uncertainty to WSS. The likelihood supports point samples and voxel-averaged observations; demonstrations use three patient-derived geometries. This is extremely close prior art for generic “uncertainty-aware WSS reconstruction from sparse measurements.” The favorable synthetic coverage results are conditional on the assumed geometry and observation/noise model, not universal clinical calibration. **Potential gap:** simultaneous geometry/BC mismatch and endpoint-directed acquisition with explicit recoverability limits. That would require defining what can be learned from observations, rather than merely reporting one optimizer's failure.

### 22. Elhadidy2026Concentration — inverse method choice can dominate WSS recovery

**Source/status:** [arXiv v2 full text](https://arxiv.org/html/2606.06313v2), first submitted 4 June 2026; preprint. **Access:** Results Sections 3.1–3.2 and Discussion.

The paper reconstructs WSS from concentration measurements, comparing PINNs with differentiable-physics approaches on a backward-facing step and coronary geometry. Sampling location and inverse formulation materially affect recovery. A case where a PINN fails while an adjoint-based constrained approach succeeds is not proof that the observations are intrinsically uninformative. **Implication:** any recoverability claim needs hard-constraint/classical inverse baselines, optimizer checks and ideally local sensitivity or posterior analysis. **Exclusion:** a PINN-versus-sparse-data benchmark alone does not establish an information-theoretic limit or novel sensor-selection principle.

### 23. Radisic2026Reconstruction — in-vitro aneurysm MRI and explicit WSS limitation

**Source/status:** [arXiv v1 full text](https://arxiv.org/html/2607.11576v1), first submitted 13 July 2026; preprint. **Access:** Sections 3.1, 3.2 and 4.1 limitations.

A PINN reconstructs flow indicators using an FDA nozzle benchmark and a patient-derived in-vitro aneurysm model with 4D-flow MRI. The authors explicitly acknowledge missing aneurysm WSS ground truth, high variability, uncertain BCs, quasi-steady assumptions and limited evidence for in-vivo noise robustness. This is stronger measurement-based precedent than purely random CFD sample tests, yet not a definitive validation of reconstructed WSS. **Exclusion:** being the first to combine aneurysm 4D-flow MRI and physics-informed WSS reconstruction is unavailable. An inverse alternative needs a sharper validated acquisition/error question and access to suitable measurement data.

### 24. Kontogiannis2023PICS — actual PC-MRI observation modeling

**Source/status:** [author manuscript](https://mpj1001.user.srcf.net/papers/IEEE_Kont_Juniper_2022.pdf), DOI 10.1109/TIP.2022.3228172, IEEE Transactions on Image Processing 32:281–294 (2023; early access 2022). **Access:** abstract and author manuscript methods excerpts.

Physics-informed compressed sensing formulates an inverse Navier–Stokes problem for PC-MRI, with geometry/flow/BC inference and a measurement model closer to acquisition than arbitrary velocity point sampling. Its validation setting is not a broad aneurysm cohort. **Implication:** distinguish unknown physical state, uncertain domain, observation operator and measurement noise in any inverse proposal. The relevant baseline is not merely an unconstrained interpolator. **Exclusion:** jointly estimating geometry or BCs while imposing fluid equations is established in adjacent flow-imaging work.

## Decisive experiments and stopping conditions (proposed, not literature findings)

1. **Verify the reference before a new model.** Analytic channel/pipe traction; at least three mesh levels on representative aneurysms; consistent viscosity and mass-flow units; area-weighted endpoint integration; native and transferred traction agreement; mass balance; parent/sac definitions fixed. The expensive-reference subset should include difficult low-shear cases, not just visually easy flows.
2. **Fix the primary estimand and cost.** A low-shear area curve error, an error tolerance and the probability of accepting an inaccurate case should be declared before test evaluation. Count solver, adjoint, feature extraction, training and rejected-case fallback cost. Report both cold-start and amortized deployment cost.
3. **Split at parent anatomy.** Train/validate/test parents are disjoint for the main claim. Separate tests distinguish known-parent BC interpolation, new-parent generalization, BC shift and their combination. Descendants are clustered in uncertainty intervals; mesh nodes are not independent replicates. This design does not retrospectively assert that every Aneumo benchmark leaked.
4. **Run the classical correction pilot first.** Compare raw surrogate; calibrated empirical error predictor; unweighted residual; classical goal-weighted correction; coarse CFD; CFD with surrogate warm start; and full converged CFD. Estimate signed endpoint error and effectivity, not just correlation with error. For smooth approximations, report sensitivity to smoothing width and bias relative to the hard-threshold curve.
5. **Add the learned component only if justified.** If exact adjoints already fit the practical budget, a learned adjoint must save cost without worsening shift failures. If threshold instability dominates and cannot be bounded, switch to a smoother but scientifically interpretable endpoint. If a morphology baseline matches the endpoint, narrow claims to numerical efficiency or choose a richer justified target.
6. **Stress the assumptions separately.** Perturb inlet/outlet conditions, plausible segmentation, parent normalization region, mesh/traction scheme, and a limited pulsatile/FSI subset. A probability guarantee from exchangeable calibration does not automatically survive these shifts; present empirical conditional performance and failure detection honestly.
7. **Reserve an external test.** AneuG-Flow or AnXplore may supply a controlled different distribution, but physiology, solver and geometry provenance must be harmonized and the remaining differences stated. Cross-dataset failure is interpretable only when label definitions and units are compatible.

## Novelty claim that could survive review

A cautious candidate is: “A verified method for diagnosing and correcting a defined aneurysm low-shear endpoint, with demonstrated savings against strong CFD and numerical-error baselines across held-out parent anatomies and prescribed BC shifts.” This is an objective to establish, not a priority claim already proved. The differentiator must survive the classical goal-oriented, multifidelity and error-estimation literature covered by the companion methods review. This evidence rules out broad priority claims about neural WSS, synthetic growth, physics losses, active learning, sparse reconstruction or uncertainty-aware hemodynamics.
