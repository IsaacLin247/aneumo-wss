# A falsifiable PIDON project: boundary response across kinetic regimes

**Status: proposed research protocol, not an implemented method or an established novelty claim.** This blueprint is the first-ranked direction in [the review](REVIEW.md). The shock-response alternative and its own baseline gate are specified in [the methods appendix](evidence/methods.md). No model training, reference-solver convergence study or optimization experiment was run during this review.

## The research question and the possible contribution

Can a physics-informed DeepONet learn the response of a transport system to both a changing incoming angular function and a changing scattering law, with useful boundary accuracy as the mean-free-path scale becomes small, at lower amortized cost than the best reduced classical response model?

The possible new result is **a collision-conditioned representation/encoder and training principle whose family-level error remains controlled in the singular limit, including the boundary response**. It must do more than place known bulk and layer networks next to each other. One acceptable outcome would be a nontrivial approximation or training bound that exposes finite-sensor error and improves an accuracy/complexity tradeoff that existing decompositions cannot attain. Another would be a comparably strong algorithmic result that demonstrably resolves a family-dependent training obstruction. Neither result has yet been derived.

Use the descriptive working title **“Physics-informed operator learning of boundary-sensitive kinetic transport.”** Avoid naming a new architecture or claiming “the first” until its distinction from the closest methods is established.

## A tractable starting class

Let (x\in(0,1)), (v\in[-1,1]), and consider the nondimensional stationary slab problem

\[
\varepsilon v\partial_x f=Q_k f-\varepsilon^2\sigma_a(x)f+\varepsilon^2q(x,v),
\qquad
(Q_k f)(v)=\int_{-1}^{1}k(v,v')[f(v')-f(v)]\,dv'.
\]

Impose incoming data (f(0,v)=g_L(v)) for (v>0), and (f(1,v)=g_R(v)) for (v<0). Initially fix the absorption/source functions and keep the kernel spatially uniform. Assume a declared bounded regularity class for the incoming functions and reciprocal collision kernels, with positivity and a collision spectral gap bounded below. Precise well-posedness and normalization should be checked against the selected transport reference before experiments are frozen.

The scale parameter ε compares free transport with scattering. The first objective is a controlled class spanning order-one ε and a diffusion regime, not arbitrary collision operators. Kernel families approaching zero spectral gap, unbounded angular oscillation or singular grazing behavior lie outside a uniform theorem unless separately analyzed.

The operator inputs are **functions** (g_L,g_R,k), together with ε. Useful outputs include density (\rho=\frac12\int f\,dv), outgoing trace on (\Gamma_+=\{(0,v):v<0\}\cup\{(1,v):v>0\}), and weighted outgoing flux. Do not conflate physical flux with flux rescaled by ε; choose and label the quantity appropriate to each estimate. An absolute error uniform in ε does not imply a uniform relative error when the true observable tends to zero.

The first theorem could target a density norm plus a boundary trace norm weighted by \(|v|\), rather than pointwise error at every grazing direction. Constants may depend on the kernel gap, regularity and domain. They should not silently diverge as ε tends to zero over the stated problem class.

## The architectural hypothesis

For fixed coefficients and zero source, transport is linear in incoming data. Preserve this exactly with a **linear incoming-function branch**, a **nonlinear collision-kernel branch**, and coordinate trunks for bulk and boundary response. With a fixed nonzero source, use an explicit affine/source component. Bulk coordinates use (x); possible layer coordinates use (x/\varepsilon) and ((1-x)/\varepsilon), with compatible matching. Multiple branches and a physically motivated reconstruction still retain PIDON as the central function-to-function learner.

The unresolved design problem is how the kernel branch selects or generates a response representation without relying on an unnecessarily large fixed angular basis or losing uniform conditioning. Candidate constructions must be written explicitly and compared before one is selected. A kernel-conditioned angular basis is only a hypothesis: classical reduced bases, learned spectral subspaces and principal-part boundary decompositions are direct prior art.

Physics training would involve an appropriately scaled bulk equation, boundary/layer equations or their weak forms, incoming conditions and bulk–layer matching. Losses should be derived from a stability estimate when possible; arbitrary weights are not the contribution. Positivity, linearity and particle balance are physical checks. A high-capacity network that violates them should not be credited simply for a lower aggregate error.

The desired analysis has the schematic form

\[
\sup_{\varepsilon\in(0,1],\,(g,k)\in\mathcal A}
\|\mathcal G_\varepsilon(g,k)-\widehat{\mathcal G}_{\varepsilon,\theta}(E_mg,E_nk)\|_Y
\le C_{\mathcal A}\bigl(e_{\rm encode}+e_{\rm approximation}+e_{\rm physics}+e_{\rm matching}+e_{\rm sampling}\bigr).
\]

**This is a research target, not a proved inequality.** The norms, exponents and terms must come from an actual derivation. A finite collocation residual cannot simply replace a continuous residual without a sampling/generalization argument. Likewise, finite sensors cannot identify unrestricted functions. The needed new content could lie in a useful encoder/representation rate uniform in ε, or in how the coupled family avoids an identified approximation/training obstruction. Copying an existing per-instance bound and replacing “PINN” with “DeepONet” is insufficient.

## Exact prior-art obligations

| Existing work | What it already supplies | What must be compared or distinguished |
|---|---|---|
| [APCON](https://arxiv.org/abs/2306.15891) | AP physics-informed DeepONet; an inflow example with fixed incoming values | Extend its baseline fairly to the same inflow/kernel family rather than infer failure from an untested scope |
| [AP-MIONet](https://arxiv.org/abs/2407.14921) | Multiscale kinetic learning with multiple inputs; inspected examples periodic | Its physics/scaling mechanisms may transfer; it is a real comparator |
| [Lu/Wang/Xu](https://arxiv.org/abs/2110.07037) | Uniformly stable micro–macro PINN and boundary-layer treatment | Existing continuous stability and boundary correctors are not new |
| [PVD-ONet](https://arxiv.org/abs/2507.21437) | Multiple DeepONets with matched asymptotic structure | A bulk/layer architecture by itself is preempted |
| [Lemou/Méhats](https://arxiv.org/abs/1202.1994) | Boundary-AP classical schemes | Compare the right boundary limit and computational cost |
| [Adaptive angular compression](https://arxiv.org/abs/2408.08783) | Reduced transport representation with error estimates | Neural compression must earn an advantage over adaptive classical compression |
| [Principal-part boundary-map learning](https://arxiv.org/abs/2606.25952) | Analytic operator plus learned correction, preserving input linearity | Analytic physics plus a linear branch is not sufficient novelty |
| [GMsFEM-NO](https://openreview.net/pdf/5cf511ad013fb9dae0fa7a32760c53359e302003.pdf) | Learned spectral subspaces/projector-aware structure | A collision-conditioned basis requires a distinct approximation/training result |

## Baselines that could end the project quickly

1. **Accurate discrete-ordinate/boundary-AP reference**, verified by angular/spatial refinement and limiting-case checks. Use an independent implementation or analytic benchmark on a subset to detect shared solver bias. A naive fine-grid solver alone is not a fair timing baseline.
2. **Fixed-kernel response matrix.** Solve for a basis of incoming functions once and apply it to every new incoming profile. It should be highly competitive; this is a positive control for the cost analysis, not a baseline to handicap.
3. **Varying-kernel compressed/interpolated responses.** Compare reduced basis/POD, appropriate coefficient interpolation and a simple supervised emulator of the response matrix. If the effective family is low dimensional, these may resolve the whole task.
4. **Existing corrected PIDON combination.** Implement a modest physics-informed multi-input bulk/layer network using published boundary correction and matching principles. This is the main neural null hypothesis.
5. **The proposed new construction**, only after the preceding tests identify what it needs to repair. Match output queries, input encoding, tolerances and total compute. Report any supervision/data-generation advantage separately from architecture gains.

Do not intentionally choose a pathological random kernel family merely to defeat classical interpolation. Use interpretable admissible scattering families, then clearly label additional stress tests. If a scalar anisotropy parameter suffices for the practical task, a high-dimensional branch is not justified by calling it a function.

## An endpoint that means more than lower field MSE

Use repeated illumination-design tasks across varying scattering media. Inputs must obey nonnegativity, a fixed incoming-energy budget and a declared bandwidth/smoothness constraint. A possible objective is matching a target absorption/deposition profile while penalizing outgoing loss. For each unseen medium, rank a common candidate set or optimize within the same feasible function space, and re-evaluate the selected profile with the converged reference.

Report reference-evaluated objective regret, design misranking, constraint violations, density error and boundary-response error. Fixed-kernel quadratic design may reduce to an inexpensive classical quadratic program once its response is cached; include that solution. The proposed advantage must arise in the operator-family response cost/accuracy, not from making the optimization baseline artificially difficult.

This is a numerical transport-design result. Experimental material, fusion, biomedical or reactor claims require additional validation. A second physical application should be selected only after the first exposes a shared mathematical mechanism; a decorative application does not strengthen a weak method.

## Splits, metrics and cost accounting

Freeze the family-generation rules and random seeds before tuning. Group all mesh/angular resolutions, ε values and close perturbations of one kernel/illumination parent. Use separate tests for: interpolation within the stated class; held-out kernel and angular-profile construction families; and scale extrapolation. A model can succeed at one and fail at the others. For a clean ε extrapolation experiment, specify whether its base functions were seen during training; do not mix that experiment with a claim of simultaneous family transfer.

Reference error must be below the proposed model tolerance. Report median, high-quantile and worst observed error over whole input functions, with failures visible. Use physically normalized absolute error for near-zero flux; avoid denominator artifacts. Inspect sensor refinement and examples where unsensed angular structure changes the response. During final evaluation, uncertainty estimates should resample independent family units, not individual grid points.

Include data generation, reference-basis construction, training, hyperparameter searches, kernel adaptation, inference and corrective solves. Plot total cost for a range of query counts and numbers of repeated queries per kernel. A large fixed-kernel workload favors caching; many new kernels with fewer repeated inputs is a different workload. Neither may be substituted silently for the other. Four GPUs should be used for independent baselines/seeds before scaling network size.

**Provisional decision rules to freeze after solver calibration and before model tuning:** choose one observable tolerance tied to reference convergence and the intended design task; select an actual repeated-query workload; require the proposed method to meet that tolerance and improve the chosen cost or high-quantile error target against the best simple competitor. For an initial screen, a factor-of-two improvement is a reasonable proposed materiality threshold, not a scientific standard or a result. If a smaller gain is judged meaningful, justify and lock that choice before observing comparative outcomes. A statistical difference without practical task improvement is not a pass.

## First ten working days

| Days | Work | Concrete decision evidence |
|---|---|---|
| 1–2 | Specify the physical kernel/inflow class; reproduce a slab reference and limiting boundary behavior | Convergence table; well-posed input definition; meaningful output and tolerance |
| 3–4 | Build fixed-kernel response matrices; measure rank and interpolation/compression across kernels | Does a classical method already meet the task at low cost? If yes, stop this formulation |
| 5–6 | Train the simplest corrected PIDON on a small family; test the boundary observable and sensor resolution | Is there a reproducible failure beyond missing boundary conditions or inadequate input encoding? |
| 7–8 | Write one explicit new representation/training construction and an analysis sketch; run the smallest decisive ablation | Does it address the demonstrated obstruction, or merely add capacity/loss terms? |
| 9–10 | Repeat the key comparison across independent families/seeds; evaluate actual design ranking and total cost | Select this thesis, revise its scope, or reject it with retained evidence |

The timetable is a **decision budget**, not a promise that a new theorem or state-of-the-art implementation can be completed in ten days. If most time is consumed building a trustworthy reference, reassess feasibility before more ambitious training. The shock alternative's analytic two-shock/Cut-DeepONet test can run alongside the cheapest classical transport checks, but do not launch two full research programs.

## Stop and promotion rules

Stop if cached/reduced responses meet the endpoint more cheaply over the intended workload; if an existing corrected PIDON already solves the problem; if the only gain comes from adding the correct boundary condition; if branch sensing makes the target ambiguous; if a claimed uniform bound hides diverging constants; or if the proposed contribution is only a new architecture name for established matching.

Promote only when there is a reproducible unmet capability, an explicit PIDON construction that explains its improvement, a credible distinction from the direct combination of prior methods, and a useful solver-verified endpoint. The next stage would then test broader admissible kernels, additional physical regimes, stronger reference codes and a proof or complexity result appropriate to the claim. That evidence, rather than the topic label, determines whether this can become a field-advancing project.
