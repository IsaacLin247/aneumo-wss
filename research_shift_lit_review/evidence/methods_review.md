# Adversarial methods literature review: measurement-level WSS reliability

Prepared 17 September 2026. Search horizon: material publicly accessible by that date. This is a targeted critical review, not an exhaustive systematic review. Search-result summaries were discovery aids; conclusions below use primary author manuscripts, arXiv, official conference proceedings, or publisher pages. The bibliography distinguishes journal/conference work from preprints. An absence of a retrieved exact match cannot prove novelty.

## Decision for the project

The proposed generic combination of neural operator, learned adjoint, residual correction, conformal calibration, and selective CFD is **not independently novel**. Almost every component and several combinations already exist. A potentially publishable project needs a sharply defined failure mode and a validated remedy: **solver-consistent estimation and correction of the entire normalized aneurysm-sac shear-threshold curve under new anatomy and boundary conditions**, with explicit separation of numerical traction error, surrogate error, threshold sensitivity, and normalization uncertainty.

The strongest defensible question is: *Which errors survive good bulk-flow/field scores yet distort sac-level low-shear measurements, and can a wall-aware estimator plus limited numerical correction recover these measurements with a better total accuracy–cost tradeoff than strong existing methods?* The contribution is conditional on experiments establishing both the mechanism and the tradeoff. A new name for a chain of known techniques is insufficient.

Treat the learned threshold-conditioned adjoint as a conditional second-stage extension. First implement and benchmark a conventional discrete adjoint and a conventional primal Newton correction. With many thresholds, **one primal correction updates every endpoint**, whereas separate adjoints generally require several right-hand sides. This can erase the assumed benefit of a learned adjoint. Shared matrix factorizations, block solves, reduced adjoint bases, and direct signed-endpoint-error regression are mandatory inexpensive competitors.

## Verified primary-source evidence map

### 1. Roth, Schröder and Wick (2022): neural adjoints are established

- Citation key: `roth2022adjoint`; journal article, *SN Applied Sciences* 4, 62; DOI **10.1007/s42452-022-04938-9**. [Publisher full text](https://link.springer.com/article/10.1007/s42452-022-04938-9); author preprint arXiv:2102.12450.
- Evidence: publisher abstract, Sections 2–4; full text available. The primal is a Galerkin finite-element solve; a feedforward neural network solves the adjoint in strong form for dual-weighted-residual (DWR) estimation. Linear and nonlinear stationary equations and goals are considered.
- Collision: neither “first neural adjoint for a posteriori error” nor “replace the expensive adjoint with a neural network” is tenable.
- Remaining distinction: an amortized operator across aneurysm anatomies and a continuous family of normalized wall-shear threshold functionals is a different task, but task specificity alone does not demonstrate method-level novelty.

### 2. Minakowski and Richter (2023): DWR validates neural PDE approximations

- Citation key: `minakowski2023deepritz`; *Journal of Computational and Applied Mathematics* 421, 114845; DOI **10.1016/j.cam.2022.114845**. [Publisher](https://www.sciencedirect.com/science/article/pii/S0377042722004435), arXiv:2107.11035.
- Evidence: accessible publisher abstract/introduction and section descriptions; Section 3 derives a posteriori estimation; Section 5 evaluates Laplace and Stokes examples and training stopping criteria. The introduction explicitly distinguishes a useful estimator from a guaranteed upper bound.
- Consequence: empirical effectivity near one does not justify describing a learned WSS estimator as a certificate. A DWR estimate can fail through poor linearization, an inaccurate adjoint, omitted boundary terms, or inconsistent discretization. Establish effectivity and failure detection empirically; reserve formal bounds for assumptions actually proved.

### 3. Cao et al. (2023): neural residual correction and downstream error sensitivity

- Citation key: `cao2023residual`; Lianghao Cao, Thomas O'Leary-Roseberry, Prashant K. Jha, J. Tinsley Oden, Omar Ghattas; *JCP* 486, 112104; DOI **10.1016/j.jcp.2023.112104**. [Full author manuscript](https://arxiv.org/html/2210.03008).
- Evidence: Sections 3.3, 4.1–4.4 and 5; full text read selectively. The paper analyzes propagation of operator error into Bayesian inverse problems, then corrects a neural prediction by solving a linearized variational residual equation. It connects correction with goal-oriented estimation and discusses total computational costs. Examples use nonlinear reaction–diffusion and hyperelasticity.
- Collision: one-step Newton/residual correction, downstream sensitivity to small surrogate error, and amortized computational savings already have substantive prior art.
- Project use: reproduce the linear correction baseline before proposing a new learned corrector. Do not transfer its local quadratic convergence result unconditionally to poor aneurysm predictions or nonsmooth low-shear-area goals.

### 4. Jha (2024): practical corrector framework is already published

- Citation key: `jha2024corrector`; *CMAME* 419, 116595; DOI **10.1016/j.cma.2023.116595**. [Author full text](https://prashjha.github.io/publication/jha-2023-corrector/jha-2023-corrector.pdf), arXiv:2306.12047.
- Evidence: Sections 2.1, 3.1 and numerical examples. Residual correction uses the PDE tangent at the predicted state and improves neural surrogates in nonlinear reaction–diffusion and topology optimization. The method is external to the neural architecture.
- Collision: “architecture-independent physics correction of a neural operator” is established. The author's current research page also describes accept/correct/enrich/full-solve gating as an active research direction; this is a primary author statement, **not evidence of a peer-reviewed gating algorithm**.
- Remaining distinction: traction-consistent corrections and their effects on thresholded wall measurements on independently held-out anatomies are not established by these examples.

### 5. Wallwork et al. (2022), E2N: learning local goal-error indicators is established

- Citation key: `wallwork2022e2n`; author preprint arXiv:**2207.11233**, v1; journal status not established. [Full text](https://arxiv.org/html/2207.11233v1).
- Evidence: Sections 3.1–3.4 and 4. Error-estimation networks map local physics, geometry, coarse primal/adjoint fields, and coarse DWR features to enriched local indicators. The target is tidal-turbine power output; learned estimation avoids constructing enriched spaces and is tested in adaptive meshes.
- Critical detail: the approach still uses coarse adjoint features; it is not a fully adjoint-free surrogate. It explicitly explains why a coarse Galerkin residual summed against a same-space adjoint vanishes despite nonzero local contributions.
- Collision: learned local error maps, trained DWR indicators, and network-guided goal-oriented mesh refinement are not new. A WSS study must distinguish inference residual error from discretization error.

### 6. Chakraborty et al. (2025): multigoal PINN adjoints are established

- Citation key: `chakraborty2025multigoal`; Ayan Chakraborty, Thomas Wick, Timon Rabczuk, Xiaoying Zhuang; *Machine Learning for Computational Science and Engineering* 1, 13; DOI **10.1007/s44379-025-00012-4**. [Publisher full text](https://link.springer.com/article/10.1007/s44379-025-00012-4).
- Evidence: Sections 3.1–3.3 and numerical examples, including incompressible Navier–Stokes. Both primal and adjoint are approximated by neural networks; several target functionals can be combined with weights to reduce the number of adjoint problems.
- Collision: neural multigoal DWR, complex-domain PINN goal estimation, and combining multiple goals into one adjoint cannot support novelty claims.
- Distinction to test: estimating an entire threshold curve across geometries with an amortized goal-conditioned operator differs from per-problem PINNs, but must be compared against conventional multigoal techniques. Do not assume a single weighted combination controls each constituent endpoint without cancellation/weight analysis.

### 7. Cao et al. (2025), Spectral-Refiner: functional residual refinement of flow operators

- Citation key: `cao2025spectral`; Shuhao Cao, Francesco Brarda, Rui Peng Li, Yuanzhe Xi; **ICLR 2025** proceedings. [Official full paper](https://proceedings.iclr.cc/paper_files/paper/2025/file/972eea97af7fe9a7588f5af136edef0c-Paper-Conference.pdf); arXiv:2405.17211.
- Evidence: abstract and method/contribution discussion. Spatiotemporal Fourier operators are refined through a functional a posteriori estimator using a negative Sobolev norm, with spectral structure and solver support.
- Collision: high-accuracy physics refinement and a posteriori residual norms for Navier–Stokes neural operators are established.
- Applicability limit: its spectral/periodic benchmark setting does not directly furnish a curved-wall traction estimator for patient meshes. Use it as methodological context, not an unmodified baseline that fits a different data representation.

### 8. Roy, Nayak and Goswami (2026), ANCHOR: adaptive solver fallback already exists

- Citation key: `roy2026anchor`; arXiv:**2512.19643v2**, revised 14 June 2026, first submitted December 2025; preprint. [Full text](https://arxiv.org/html/2512.19643).
- Evidence: Sections 2.1–2.3, 3 and abstract. An exponential moving average of normalized PDE residuals triggers temporary numerical-solver interventions during neural-operator rollout. Evaluations include several nonlinear PDEs and 2D Navier–Stokes.
- Collision: residual alarms, instance-dependent hybrid neural/numerical inference, and adaptive corrective solver calls are established at least as preprint prior art.
- Limitations: Section 2.2's threshold policy is tailored to dissipating dynamics; the monitored quantity is global relative field error, not sac traction or low-shear area. It does not establish a universal tolerance guarantee for steady aneurysm endpoints.

### 9. Qiu, Dahmen and Chen (2025): small arbitrary residual is not an error guarantee

- Citation key: `qiu2025variational`; arXiv:**2512.21319v1**, 24 December 2025; preprint. [Full text](https://arxiv.org/html/2512.21319).
- Evidence: Sections 3–5, Section 7, and norm-equivalence appendices. A conforming reduced basis neural operator and first-order-system least-squares objectives yield error-equivalent PDE norms for stationary diffusion and linear elasticity; variational lifting treats boundary conditions.
- Collision: operator learning with computable a posteriori error and structure-conforming residuals is already active work.
- Project lesson: collocation residual MSE from independently scaled coordinates is not automatically meaningful. Use a declared discrete residual, physically consistent units/normalization, explicit constraints, and a norm whose relevance is tested. This paper's elliptic guarantees do not certify nonlinear Navier–Stokes boundary stress.

### 10. Ma et al. (2024): calibrated neural-operator uncertainty is established

- Citation key: `ma2024conformal`; **TMLR, August 2024**, authors **Ziqi Ma, David Pitt, Kamyar Azizzadenesheli, Anima Anandkumar**. [Final paper](https://openreview.net/pdf/976d5b309c8175e4a6be5889eea5d2d9cd361676.pdf), [author institution metadata](https://research.nvidia.com/labs/lpr/publication/ma2024calibrated/).
- Evidence: final first-page/abstract and early full manuscript arXiv:2402.01960v2 Sections 2–3. The functional coverage target concerns expected covered domain fraction, with finite-sample calibration and Darcy/car-pressure experiments.
- Bibliographic caution: the early arXiv version lists three authors; the final version adds David Pitt. Cite final journal metadata.
- Consequence: neither conformal calibration of neural operators nor spatially adaptive residual intervals is new. Expected spatial coverage is different from every-point coverage, every-patient coverage, or coverage conditional on a selected acceptable subset.

### 11. Jia et al. (2026): direct WSS + Transolver + conformal collision

- Citation key: `jia2026conformal`; arXiv:**2607.17297v1**, 19 July 2026; preprint. [Full text](https://arxiv.org/html/2607.17297).
- Evidence: Sections 3.3–3.5, 5.3–5.5. GeoTransolver and Transolver predict car-surface pressure/WSS; learned residual scales and point/case-wise calibration trade interval width against empirical reliability.
- Crucial limitations: the case statistic uses a within-case 90th percentile, not a maximum, so its case-wise language must not be read as simultaneous coverage of all wall points. Section 5.5 explicitly excludes automatic OOD guarantees. This paper prioritizes uncertain surfaces for subsequent CFD; that framing is also prior art.
- Reimplementation caution: Section 3.3 clips the conformal quantile index to the available sample size. For genuinely too-small independent calibration sets, the valid generic fallback is an infinite interval/abstention, not silently treating the maximum as sufficient.

### 12. Brunel et al. (2026): excursion-set uncertainty and active sampling are established

- Citation key: `brunel2026excursion`; arXiv:**2605.29516v2**, 14 September 2026. [Full text](https://arxiv.org/html/2605.29516v2).
- Evidence: Sections 2–4 and 5.3. PCA/GP functional surrogates estimate excursion-set confidence regions under uncertain inputs; active sampling targets uncertainty in those regions. One example treats hypersonic surface-pressure fields.
- Status: the arXiv record and Crossref now list *CMAME* 463 (2027), 119349, DOI **10.1016/j.cma.2026.119349**. Crossref gives January 2027 publication and no online publication date; this review uses the verifiably available September 2026 preprint instead of asserting a September journal publication.
- Collision: thresholded surface-field uncertainty, excursion-region metrics, and targeted simulator acquisition are not novel. Aneurysm-specific traction/threshold error diagnosis and solver correction would need to supply the distinction.

### 13. Govoeyi and Richter (2026): recent goal-directed neural sampling

- Citation key: `govoeyi2026sampling`; arXiv:**2604.01835v1**, 2 April 2026; preprint. [Primary abstract](https://arxiv.org/abs/2604.01835).
- Evidence level: abstract only; arXiv HTML unavailable. It describes neural DWR error estimates that guide functional-oriented sampling for Laplace PINN/Deep Ritz formulations.
- Limited inference: functional-directed PINN sampling has explicit recent precedent. Do not rely on this source for details of cost, theorem assumptions, or aneurysm transfer until the PDF is read.

## Proposed technical formulation and what it would actually establish

These equations are an analysis of the proposed experiment, not a claim that the underlying identities are new.

Let `w=(u,p)` be a discrete velocity/pressure state on a fixed patient mesh and let `R_h(w;b)=0` represent the complete solver residual, including the same boundary conditions, stabilization and pressure convention as the reference. Let `T_h(w)` denote the **same discrete wall-traction evaluation used by that solver**. For Newtonian flow, the continuum target is tangential stress `(I−nnᵀ) μ(∇u+∇uᵀ)n`, but a reliable discrete evaluation may use a weak boundary-flux construction. A stress head predicted separately by a network is not automatically this functional of the predicted velocity.

Define `q(w,x)=|T_h(w,x)|/m_parent(w)` with a fixed, anatomically defined parent-vessel region and a strictly positive normalization mean. Define the sac-area threshold curve

`L(c;w) = (1/A_sac) ∫_sac 1{q(w,x)<c} dA`.

Use area quadrature, not an unweighted vertex fraction. Keep anatomy masks fixed for the central surrogate-error experiment; separately vary segmentation and branch truncation to measure model/input sensitivity. For pulsatile data, state whether `q` uses TAWSS (the time average of stress magnitude) or a specific instantaneous phase. A steady solution cannot establish oscillatory-shear or cycle-averaged behavior.

The hard indicator has zero or undefined classical pointwise derivatives on a finite mesh, so do not blindly backpropagate through it. For an adjoint, introduce a smooth threshold function `H_epsilon(c−q)`, define `J_{c,epsilon}`, and evaluate all scientific headline results against the **hard** `L`. Measure smoothing bias as epsilon changes and compare it with the target endpoint tolerance. The normalization derivative matters:

`δq = δ|T|/m_parent − |T| δm_parent/m_parent²`.

If the parent denominator is itself a predicted quantity, holding it fixed in the adjoint changes the goal being estimated. Stress-vector magnitude also needs care near zero; any regularization must be declared and tested. Spatial redistribution can leave the entire histogram/threshold curve unchanged, so retain at least one spatial endpoint such as region overlap or location of low-shear areas. Do not sell a good CDF as a good field.

At a surrogate state `w_hat`, set `A=∂R_h/∂w(w_hat)` and solve

`A δw = −R_h(w_hat)` (primal correction),

or `Aᵀ z_{c,epsilon} = ∇_w J_{c,epsilon}(w_hat)` (adjoint).

The first-order signed goal error is `eta_{c,epsilon}=−zᵀR_h(w_hat)=∇Jᵀδw`. This is a local approximation. At large surrogate errors a damped Newton step, trust region, or full solve may be needed; the equality between the two linear algebra expressions is not a proof that either equals the true nonlinear goal error.

Disentangle three questions:

1. **Surrogate-versus-discrete-solver error:** compare `J(w_h*)−J(w_hat)` on one mesh. A nonzero residual can inform this error.
2. **Discretization error:** compare a converged coarse solution with a refined reference. If the primal is fully converged and the same test space is used, the algebraic residual vanishes; an enriched/reconstructed space or a separate mesh-error procedure is needed.
3. **Physical/input model error:** imperfect geometry, unknown flow, Newtonian/rigid-wall assumptions, and segmentation. Neither solver convergence nor DWR estimates this automatically.

A total trustworthy-measurement claim needs all relevant contributions or a precise declared scope. “Agreement with one CFD dataset” is a narrower claim than physical accuracy.

## Threshold sensitivity: a useful mechanism, not a new theorem by itself

For uniform normalized-shear error `||q−q_hat||_infinity≤delta`, the set-inclusion argument yields

`L_hat(c−delta) ≤ L(c) ≤ L_hat(c+delta)`.

More generally, if a **simultaneous** field envelope `ell(x)≤q(x)≤r(x)` holds, then the fraction of sac area with `r<c` is a lower bound on `L(c)` and the fraction with `ell<c` is an upper bound. Pointwise 90% intervals do not supply this simultaneous premise. Cases with a large amount of surface near a threshold can have wide endpoint intervals despite moderate field errors. These statements follow directly from monotonicity/set inclusion; the potentially new result is whether a measured near-threshold area statistic plus traction diagnostics predicts endpoint failure on aneurysm data more effectively than standard scores, and enables a faster remedy.

If using the entire threshold curve, predeclare the threshold range and a curve error such as `sup_c |L_hat(c)−L_ref(c)|`. Avoid selecting only favorable thresholds after seeing results. Conformalizing this scalar case-level error is straightforward prior methodology. It is an essential baseline, not sufficient novelty. Marginal coverage after calibration does not imply error control among only the predictions accepted by an adaptive gate; the selection rule must be calibrated/evaluated at its intended unit.

## Minimum convincing study

### Preregistered hypotheses

- H1: across independent anatomies, global velocity/WSS field error and pooled uncertainty omit clinically used measurement errors that are associated with traction inconsistency and mass near shear thresholds. “Clinically used” does not imply clinically validated decision thresholds.
- H2: solver-consistent signed endpoint correction or a threshold-conditioned learned approximation improves fixed-scope endpoint accuracy and failure ranking beyond equally expensive learned error regressors and residual-norm baselines.
- H3: after accounting for all online corrections, the complete workflow beats coarse CFD, a conventional primal Newton correction, and a neural-initialized converged solver at a predeclared endpoint tolerance.

### Baselines and ablations

Include unchanged surrogate; retrieval/interpolation; deep ensemble or comparable uncertainty estimate; direct case-level curve-error conformal calibration; full-wall residual-scale calibration; residual norms; direct signed-error regression; conventional discrete adjoint; one damped primal Newton correction; shared-factorization/block multigoal adjoints; converged CFD warm-started from the neural prediction; and coarse CFD with documented wall stress. Compare methods on the same state/mesh/BC inputs whenever possible.

Ablate independent stress head versus solver-derived stress, with/without parent-normalization derivative, threshold smoothing scale, ordinary field-error versus endpoint-error gate, threshold-only versus traction-only versus combined diagnostics, correction alone versus calibration alone, and multiple anatomy splits. If learned adjoints do not beat an inexpensive scalar error regressor or a reused classical solve, do not center the paper on their sophistication.

### Reference and split requirements

Use unrelated anatomy groups, not CFD samples or surface vertices, as the split and statistical unit. All morphs, flow variants, masks, and mesh levels belonging to a common anatomy parent stay together. Use independent calibration groups and an untouched test set. Investigate genuinely shifted anatomy/BC cases separately from exchangeable held-out cases; do not extrapolate conformal guarantees to the shifted panel.

Require a mesh-convergence check of **each headline wall endpoint**, boundary conditions with correct physical units, parent/sac masks, and stable WSS quadrature. An initial 8–12-anatomy panel is a feasibility pilot, not enough to certify tail failure probabilities. With zero observed failures among n independent accepted anatomy cases, even the ordinary one-sided 95% binomial upper bound is `1−0.05^(1/n)`; approximately 59 independent cases with zero failures are needed to push that upper bound below 5%. Correlated variants do not count as additional independent cases. A small study can still publish a careful mechanism and numerical-method result with uncertainty honestly reported.

### Reported outputs

Report distributions of absolute sac-mean/curve error; raw and corrected errors per anatomy; spatial low-shear overlap where relevant; signed estimator effectivity away from near-zero true error; detection precision/recall or risk–coverage curves; interval width/coverage; frequency and expense of fallback; number of forward/adjoint solves and linear iterations; CPU/GPU wall time including projection, residual/traction evaluation, calibration inference and correction; and an offline/online break-even query count. Label exploratory analyses. Do not claim a GPU inference speedup while omitting CPU mesh and solver costs.

## Three-week gate and realistic publication contribution

Week 1: establish a discrete residual/traction pair and manufactured/pipe verification; reproduce wall-stress references and derivative checks on a small geometry panel. Week 2: compute conventional primal and adjoint corrections for sac mean and a small threshold set; measure smoothing bias and cost. Week 3: test held-out anatomies, compare simple endpoint-error predictors, and decide whether a learned adjoint is justified.

Proceed with the proposed method only if conventional corrections work, threshold sensitivity explains a reproducible failure, and there is remaining online cost worth amortizing. Otherwise select a narrower numerical reliability study: a reproducible evaluation framework plus a validated explanation of wall/threshold error and a simple effective correction. This can be scientifically stronger than a marginal architecture innovation, but venue acceptance and novelty remain contingent on results and a final literature update before submission.

### Claims explicitly excluded

- First use of neural networks for adjoints, DWR, or multigoal error estimation.
- First residual-based neural-operator corrector or adaptive neural/solver handoff.
- First conformal neural operator, WSS uncertainty, or threshold/excursion-set uncertainty.
- Guaranteed patient-specific or OOD safety based only on marginal calibration.
- Biological aneurysm growth prediction from synthetic geometry morphs.
- A newly proved threshold-area bracketing theorem when the result is elementary set inclusion.
- Novelty established merely because an exact title/keyword match was not found.

## Additional primary leads passed to the hemodynamics review

Gao, Zhu and Wang (2020), *A bi-fidelity surrogate modeling approach for uncertainty propagation in three-dimensional hemodynamic simulations*, DOI 10.1016/j.cma.2020.113047, combines hemodynamic low/high fidelity modeling with an empirical error estimator and WSS uncertainty. *Multilevel and multifidelity uncertainty quantification for cardiovascular hemodynamics* (PMC7182133) includes a low-WSS surface-area threshold output. These independently rule out broad novelty in hemodynamic multifidelity uncertainty; their domain details belong in the hemodynamics evidence review.

Chen and Fidkowski's author-hosted 2020 SciTech paper, *Output-Based Error Estimation and Mesh Adaptation Using Convolutional Neural Networks: Application to a Scalar Advection-Diffusion Problem*, is another prior learned-output-error lead. Search discovery exposed its abstract, but full retrieval failed in this review; it is not relied on for an otherwise unsupported technical claim and is omitted from the verified bibliography.

The Jha research-page statement about adaptive gating was checked at https://prashjha.github.io/research/reliable-scientific-ai/; it is tracked as research context rather than a published result.
