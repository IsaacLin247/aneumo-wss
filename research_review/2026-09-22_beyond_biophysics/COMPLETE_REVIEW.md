<a id="part-1"></a>

# Beyond biophysics, while retaining physics-informed DeepONets

**Research decision review · literature cutoff 22 September 2026**

**Recommendation:** investigate a **physics-informed DeepONet for boundary-sensitive kinetic transport across scattering regimes**, with **generalized shock-response learning** as a competing, higher-risk thesis. Commit to neither until the strongest simple baseline has been tested. These are specific research hypotheses with a route to a substantive contribution; neither is an established new algorithm.

This review broadens the previous biophysics search. It does not conclude that biophysics contains no novel problems. The more defensible conclusion is that the earlier application ideas did not yet establish the combination of novelty, information availability and scientific significance needed for this project. Moving to a new field does not automatically solve that problem: many attractive PIDON applications in energy, climate, fluids and quantum physics already exist.

The useful change is to seek a **missing capability shared by physical systems**, then use a consequential application to test it. Here the leading capabilities are reliable transport response near boundaries in a singular limit, and reliable design response when discontinuities move and interact. Both can be investigated with public mathematics, code and simulations. They also allow branch/trunk operator learning to remain central.

Resources used in the assessment: four H100 GPUs, mentors Sifan Wang and Lu Lu, a February 2027 research target, no wet lab, no experimental collaborator and no unpublished biological data. The hardware makes bounded numerical investigations feasible; mathematical scope and evidence quality remain the main constraints. This review is not a completed experiment or a prediction of an award or journal acceptance.

## What was searched and what counts as PIDON

The new review screens **24 application routes and eight overlapping methodological bottlenecks**. It follows promising candidates into classical numerical analysis, recent competing neural methods, public data provenance, family-level evaluation and cheap falsifiers. It cannot literally exhaust every possible scientific problem. The [search protocol](#part-8), [annotated sources](#part-9) and four evidence appendices make that boundary inspectable.

Here PIDON means a **physics-informed DeepONet**: branches encode input functions such as incoming illumination, a scattering law, an initial field or a boundary-control history; a trunk is queried at space/time or another physical coordinate; training enforces the governing equations and conditions across that function family. [The foundational formulation](https://pmc.ncbi.nlm.nih.gov/articles/PMC8480920/) supports this distinction. Multiple branches, nonlinear reconstruction or physically motivated coordinate changes are compatible with the objective when the function-to-function operator is still the central learned object. A standalone PINN for one PDE instance, an incidental neural correction, or an FNO substituted as the final method would not fulfill the requested direction. FNOs remain necessary comparators.

An existing physical ingredient does not invalidate all future research. A new joint construction, approximation result, training principle or experimentally useful capability can be original even when its ingredients have history. The comparison must be against their strongest practicable combination. Conversely, absence of an identical title is not evidence of novelty, and an application with a large societal burden does not automatically make its surrogate scientifically important.

## The application landscape

“Reject generic formulation” means that the obvious project statement is already occupied, not that the field is solved. “Conditional” means a precise method question merits a short test. Access limitations and full citations are in the linked evidence files.

| # | Application route | Important outcome | Why the obvious PIDON project is insufficient | Decision for this project |
|---|---|---|---|---|
| 1 | Flooding and wet/dry flow | Inundation connections, arrival and overtopping | Multiple 2026 PI-DeepONet shallow-water papers; inherited conservation/positivity alone is not new | Conditional shared-flux method; fourth in final shortlist |
| 2 | CO2 storage | Plume migration and trapping under uncertain media | U-/hybrid DeepONet already covers multiphase reservoirs; SPE11 submissions share benchmark geometry | Reject generic plume surrogate |
| 3 | Mineral reactions/contaminants | Breakthrough and precipitation transitions | Porous/PRT-DeepONet, AP operators and chemistry reuse already exist | Conditional changing-equilibrium-manifold question; fifth |
| 4 | Seismic inversion | Source/structure inference under model mismatch | Travel-time/location operators and major synthetic inversion benchmarks exist | Defer without a sharper wave/inverse method |
| 5 | Tsunami/wave reconstruction | Runup, arrival and gauge-to-field reconstruction | DeepONet gauge-to-field work and sensitivity-constrained tsunami inversion already exist | Potential validation, not separate novelty |
| 6 | Ice and grounding lines | Instability response and melt effects | Multifidelity DeepONet glacier prediction exists; model ensembles are not observed glacier populations | Defer |
| 7 | Atmospheric closure | Stable coupled climate response | Public online climate-ML benchmarks and constrained closures are mature | Defer generic profile operator |
| 8 | Soil/infiltration | Water movement under changing rain | Time-varying-boundary Richards PI-DeepONet already exists | Reject generic formulation |
| 9 | Battery electrochemistry | Charging decisions and degradation | PI-DeepONet current histories, parameter inference and experiment design exist | Reject generic charging/SOH PIDON |
| 10 | Battery thermal runaway | Onset and propagation | A 2026 physics-informed latent ensemble DeepONet already addresses prognosis | Defer until new event principle and suitable observations |
| 11 | Electrochemical interfaces | Deposition instability and ionic response | DeepM&Mnet, thermodynamic DeepONet and phase-field operators overlap | Reserve as later transfer setting |
| 12 | Kinetic transport/plasma closure | Wall response and information retained after forcing | AP and collision-conserving DeepONets exist, but exact boundary-family/phase-memory questions remain | First and third shortlisted questions |
| 13 | Fusion transport/equilibrium | Heat transport and confinement response | TORAX, learned closures and PIDON equilibrium precedents; large data are not automatically diverse | Defer broad fusion model |
| 14 | Phase change/manufacturing | Melt duration, distortion and process ranking | Temperature/process DeepONets and free-boundary operators exist | Useful public experimental anchor; no method yet |
| 15 | Plasticity/hysteresis | Response to unseen loading histories | Sequential/recurrent operators and consistent constitutive tangents have precedents | Reject generic memory/thermodynamic-loss proposal |
| 16 | Fracture and defects | Nucleation, branching and competing paths | Energy-based/variational DeepONets already study cracks | Defer: target ambiguity and large method burden |
| 17 | Power systems | Correct stability/control decisions | PI-DeepONet components and time-domain grid simulation already exist | Potential event-method validation |
| 18 | HJ reachability/control | Useful conservative reachable sets | Neural reachability and certification proposals already exist | Defer without new monotone/certified construction |
| 19 | Electromagnetics/photonics | Resonance and inverse-design performance | Wave/Helmholtz PIDONs; spectral subspace learning is also established | Defer generic wave or mode prediction |
| 20 | Boundary maps/inverse imaging | Stable response/inference under varied excitation | Analytic-leading-part plus learned boundary corrections and DeepONet inversion exist | Mandatory prior-art test for first candidate |
| 21 | Combustion | Ignition/extinction, chemistry and online closure | Closure, chemistry and radiative PIDONs have direct 2024 precedents | Defer generic chemistry acceleration |
| 22 | Compressible aerodynamics | Solver-verified shock-sensitive design | Shock alignment and DeepONet inverse design already exist | Second shortlisted methodological question |
| 23 | Quantum dynamics/control | Phase-faithful response and pulse planning | Physics-trained driven dynamics and FNO control already exist | Defer generic quantum PIDON |
| 24 | Astrophysical spectra | Fast reliable spectral inference | A 2026 physics-informed operator already predicts Kerr spectra | Reject generic black-hole spectrum project |

Details: [environment](#part-4), [energy/materials](#part-5), [other domains](#part-6). The [methods audit](#part-7) separately covers moving shocks, free boundaries, bifurcation, memory/contact, resonance, mixed constraints, singular limits and inverse sensitivities. These categories overlap; adding them does not produce 32 independent fields.

Several strong negative findings are unusually direct: [battery experiment-design PI-DeepONet](https://doi.org/10.1016/j.est.2025.117055), [power-component PI-DeepONet](https://arxiv.org/abs/2511.05216), [quantum pulse design](https://arxiv.org/abs/2608.03702), and [parameter-dependent black-hole spectra](https://arxiv.org/abs/2604.23625). Moving from aneurysms to one of those labels would not itself establish a fresh contribution.

## Final five and a resolved ranking

This is an expert judgment about research priority under the stated constraints, not a numerical estimate of success probability. Domain appendices rank within their specialties; this table resolves those local rankings. An independent comparison is preserved in [the assessment](#part-3).

| Rank | Exact methodological question | Why it could matter | What has to be new | Most dangerous simple competitor | Current action |
|---|---|---|---|---|---|
| **1** | Boundary-sensitive kinetic PIDON jointly varying angular inflow and scattering law through the diffusion limit | Correct transmitted/reflected flux and deposited-energy decisions when boundary layers dominate the response | A useful family encoding/approximation/training result with error controlled uniformly in the scale parameter, including boundary observables | Cached/interpolated response matrices and boundary-AP reduced solvers | **GO for a bounded falsification study; no project endorsement yet** |
| **2** | PIDON with consistent generalized input response across generic shock interactions | Reliable optimization when a small control change moves or merges a front | Learn a consistent primal/response representation across changing event sequences, with a meaningful observable-derivative result | Correctly differentiated Cut-DeepONet plus existing shock calculus and sensitivity training | **Competing gate; higher upside and higher completion risk** |
| **3** | PIDON compression preserving kinetic phase information required by later forcing | Avoid a model that predicts damping but cannot reproduce a later echo | A quantified representation/compression principle beyond a memory branch or shifted coordinates | Spectral/Hermite or characteristic-coordinate reduction and recent non-Markov neural closure | Reserve; physically striking but larger theory/prior-art risk |
| **4** | Positive, well-balanced, locally conservative PIDON across wet/dry interfaces | Accurate flood connectivity and arrival without spurious water or equilibrium motion | New interaction between operator representation and admissible moving-support approximation, beyond inherited FV properties | Hydrostatic finite volume plus reconstruction and conservative learned fluxes | Reserve; clearer application than novelty |
| **5** | PIDON across stiffness and changing mineral equilibrium sets | Correct precipitation/dissolution and breakthrough as phases appear | A real operator result for changing equilibrium manifolds, not AP losses plus chemistry | Reaktoro on-demand reuse, PHREEQC and equilibrium projection | Defer unless a concrete obstruction appears |

There is no unqualified GO in this table. That is the honest outcome of a literature review before method derivation and experiments. The positive recommendation is to spend the next bounded research effort on the first two questions, rather than spend another month enumerating attractive application names. Existing literature defines the burden of proof; it does not prove these hypotheses impossible.

## First choice: a PIDON that gets the boundary response right across transport regimes

In plain terms, radiation or particles may travel relatively freely in one material and scatter repeatedly in another. Under strong scattering, a diffusion model often describes the interior, but a thin region near the boundary determines how incoming energy enters and leaves. An interior prediction can look accurate while a boundary measurement or design ranking is wrong. The proposed project asks whether one physics-informed operator can learn that response across **both changing illumination functions and changing scattering laws**, without losing reliability as the boundary layer becomes thin.

The functional inputs would be incoming angular distributions and a collision/scattering kernel. The trunk would query position and, where needed, direction, using bulk and appropriately scaled boundary coordinates. Outputs would include bulk density and outgoing weighted flux/trace. The first model should be a well-posed linear slab transport problem with a declared smoothness class and a collision spectral gap bounded away from zero. Unrestricted nonlinear Boltzmann, curved grazing boundaries and plasma-wall chemistry would turn it into several projects.

The question is narrower than “AP-DeepONet.” [APCON](https://arxiv.org/abs/2306.15891) and [AP-MIONet](https://arxiv.org/abs/2407.14921) already learn multiscale kinetic systems. In the inspected examples, APCON's inflow test fixes its incoming values, while AP-MIONet uses periodic spatial boundaries. Those scope limits are not evidence that the methods necessarily fail on the proposed family. [Lu, Wang and Xu](https://arxiv.org/abs/2110.07037) already handle boundary-corrected, uniformly stable PINNs, and [PVD-ONet](https://arxiv.org/abs/2507.21437) already learns matched asymptotic pieces. A PINN-to-DeepONet conversion would be weak.

**The possible contribution is a joint operator-family result:** a collision-conditioned representation or input encoder for which sensing, approximation and physical training errors control useful bulk and outgoing-boundary observables uniformly as the scale parameter tends to zero. The result must reveal something not obtained just by substituting a new network into an old stability bound. It could be an approximation/complexity advantage, a training stability result for the joint family, or a principled reduction that remains accurate where simpler response compression breaks. A theorem is not obligatory for every good paper, but this proposal particularly benefits from one because its distinguishing claim is about a limit and a family of functions.

The major threat is classical linearity. At fixed scattering law, the inflow-to-response map is linear; a cached matrix may be faster and more accurate than a neural network. Changing the law does not defeat interpolation or reduced bases. [Boundary-AP schemes](https://arxiv.org/abs/1202.1994), [adaptive angular compression](https://arxiv.org/abs/2408.08783), and [learned analytic-plus-boundary corrections](https://arxiv.org/abs/2606.25952) must be compared. A project that wins only against repeatedly solving a needlessly expensive full problem is not sufficient.

A consequential computational endpoint is **design ranking**: under a fixed total incoming-energy budget, choose an illumination profile that changes energy deposition in a designated region or a specified outgoing response. Re-evaluate every chosen design with an independent converged transport solver. The profile constraints must make the task physically meaningful; a trivial linear optimization whose response coefficients are already cached offers no neural advantage. A second endpoint could be repeated inverse estimation of scattering response, with identifiability checked separately. Success would establish a reusable transport methodology, not fusion control or experimentally validated medical dosing.

The [project blueprint](#part-2) specifies the equation class, architectural hypothesis, exact baselines, splits, metrics, first ten working days and stop rules. This is the clearest currently bounded thesis compatible with the available resources. Its novelty remains to be earned.

## Second choice: a PIDON whose design gradients remain correct around shocks

A simulator used for optimization must predict how an output changes when an input changes. Good field prediction does not guarantee this. For a moving shock, changing a control shifts the discontinuity; differentiating only smooth values away from it misses part of the response.

An elementary illustration is (u_a(x)=\mathbf 1_{x<a}) on ([0,1]), so (J(a)=\int u_a(x)dx=a). Let a surrogate place the front at (a+\delta\sin(a/\delta^2)), with both fronts inside the interval. Its field error in (L^1) is at most \(\delta\), but its predicted derivative is

\[
\widehat J'(a)=1+\delta^{-1}\cos(a/\delta^2).
\]

Arbitrarily good field accuracy can therefore accompany arbitrarily bad derivatives. This is an illustrative mathematical counterexample, not a new discovery, a trained-network result or proof that a particular published method fails.

The proposed question is whether a PIDON can represent the regular variation of the field together with interface displacement, compose that response through generic pairwise interactions, and produce derivatives of a class of smooth integral observables consistent with its own forward map. Initial/control functions belong in the branch, coordinates in the trunk, and the differentiated weak equations and jump conditions guide training. The method appendix gives the measure-valued derivative explicitly.

The novelty boundary is severe. [Cut-DeepONet](https://arxiv.org/abs/2605.19823) already predicts input-dependent moving discontinuities. [SCNO](https://arxiv.org/abs/2608.29888) already includes sensitivity-constrained DeepONet and inverse problems. [Bressan–Shen](https://www.math.ntnu.no/conservation/2006/022.pdf) already derives generalized variations through shock interactions. Correctly integrating Cut-DeepONet's regional fields with moving limits and differentiating those integrals can already recover the missing front term. That direct combination must be the null hypothesis.

The meaningful remaining target is a learned, consistent response across varying event sequences without relying on one fixed shock-count template or dense sensitivity labels, with useful observable-derivative control. It is not “add a gradient loss” or “learn the classical collision rule.” Derivatives may not exist at simultaneous events, births or event-order changes; a first theorem should cover separated transverse interactions and report excluded cases rather than hide them.

Begin with analytic two-shock merger families, then a meaningful fully wet shallow-water boundary-control problem or compressible-flow design problem. Measure incorrect descent directions and solver-verified attained objectives, not only state error. Dry-front control should be a later extension, since it adds degeneracy. This route has a strong story and broader possible payoff, but learning variable event structure consistently is a substantially larger risk than the first candidate's slab formulation.

## Why the remaining three are reserves

**Kinetic phase memory:** a distribution can appear relaxed in low-order measurements while retaining fine-scale information that affects its response to a later pulse. A plasma echo is a sharp computational test of that distinction. But [July 2026 non-Markov neural kinetic closure](https://arxiv.org/abs/2607.29364) is close prior art. A memory branch or a new test case is insufficient; the project needs a response-preserving compression principle that beats spectral/characteristic-coordinate alternatives. The energy appendix specifies a functional forcing operator and holdouts.

**Wet/dry flux learning:** positivity, mass conservation and equilibrium preservation matter, but [classical hydrostatic reconstruction](https://publications.imp.fu-berlin.de/478/1/file_2004_siam.pdf) already supplies those properties. A neural finite-volume decoder may simply inherit them while losing the cost advantage. Accurate topology or arrival is also not implied by positivity. A new approximation/stability interaction with clear inundation improvement would be needed.

**Reactive phase appearance:** a model that handles fast reactions yet chooses the wrong mineral assemblage can give wrong transport. However, AP operators, complementarity/proximal methods and chemistry reuse already provide strong ingredients. The unresolved thesis would concern changing equilibrium manifolds at the operator-family level. Its modeling burden is too large to promote before a simple PHREEQC/Reaktoro comparison shows a real unmet need.

## Avoiding the original failure modes

Family leakage follows the physical generation process, not the dataset filename. For transport, keep all scale-parameter versions, discretizations and illumination perturbations of one kernel/illumination parent together. For shocks, keep all observations and perturbations of one initial/control function together. Separate interpolation in a declared function class from new waveform/kernel generators; those are different claims. A new random seed in one low-dimensional generator is not automatically a new physical family.

Public does not mean independent or sufficient. The environmental audit verified 77 SPE11 archives but they represent submissions from 18 groups on shared benchmark geometries, not 77 independent reservoirs. The energy review located a large fusion scan, but its parameterized simulations are not independent experimental tokamaks. NIST manufacturing measurements provide a useful external anchor, but their observable, calibration and input histories still have to match the question. Counts, array sizes and visual diversity do not resolve these issues.

Finite sensing deserves its own check. If two allowed input functions have identical branch sensor values but different physically relevant responses, no architecture can infer which input occurred. Choose a regularity class and adequate encoder, expose the discretization error, and test sensor refinement. This directly prevents another project from confusing missing information with insufficient model capacity.

The comparison must also count offline cost. For a workload of \(N\) queries,

\[
C_{\rm PIDON}(N)=C_{\rm reference\ data}+C_{\rm training}+C_{\rm adaptation}+N C_{\rm inference/correction}.
\]

Compare that with the optimized classical alternative, including its setup/cache and per-query cost. Quote a break-even workload only when the denominator is positive and the actual task could plausibly use that many queries. Compare identical outputs and tolerances, with hardware differences made explicit. A CPU/GPU mismatch or an uncounted correction solve can manufacture an apparent speedup.

## What would meet the intended standard

A strong result would establish an identifiable failure of existing methods, a substantive PIDON construction that addresses it, reproducible improvement on a consequential endpoint, and evidence for the declared scope. A mathematical theorem, a strong many-query result and transfer to a second well-chosen equation/physical regime would make the generality case stronger. Adding five superficial applications would not substitute for that evidence.

A computational-only project can make an important numerical or machine-learning contribution. It should claim a computational advance unless independent measurements support a physical discovery. There is currently no basis for calling any candidate Nature-ready, predicting STS/ISEF/Davidson selection, or promising a prestigious publication. Those outcomes are not interchangeable research specifications. The relevant present decision is whether the central result would still be interesting after removing the application name and the GPU speedup headline.

Proposed sequence: use late September/early October for the two bounded baseline gates; select one only after a real obstruction and plausible new construction survive. October–November should establish the method and first serious endpoint; December should test family transfer and the strongest competing method; January should freeze the evaluation and prepare a reproducible manuscript; February is a target for a defensible research artifact, not a guaranteed publication decision. These are execution recommendations, not evidence that the milestones are feasible before the gates run. Competition-specific deadlines remain separate.

The literature review is complete at its stated scope. What remains unresolved is empirical and mathematical: whether the proposed construction improves on the closest combined baseline. **My first research choice is the kinetic boundary-family PIDON; I would promote the shock-response thesis only if its simple baseline test exposes a stronger, tractable gap.**


<a id="part-2"></a>

# A falsifiable PIDON project: boundary response across kinetic regimes

**Status: proposed research protocol, not an implemented method or an established novelty claim.** This blueprint is the first-ranked direction in [the review](#part-1). The shock-response alternative and its own baseline gate are specified in [the methods appendix](#part-7). No model training, reference-solver convergence study or optimization experiment was run during this review.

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


<a id="part-3"></a>

# Independent assessment of the three leading PIDON theses

22 September 2026. Independent reading of `methods.md`, `energy_materials.md`, and `environment.md`; this is a comparative judgment, not another priority search. No additional literature search was needed. The claims below inherit those files' source-access limits.

**Recommendation: audit the boundary-uniform kinetic operator first; retain shock sensitivity as the higher-risk competitor; place wet/dry flux learning third. None is presently a demonstrated new algorithm or a justified Nature-level project.** This ranking concerns the probability of obtaining a substantive, defensible contribution by February 2027 with the available mentors and hardware. Shock sensitivity has the more striking possible methodological payoff; flooding has the most immediately recognizable societal application. Those advantages do not remove their central technical obstacles.

## 1. Boundary-uniform kinetic PIDON: strongest conditional project

**Minimal substantive principle.** Learn a collision-law-conditioned representation of the *linear inflow-to-response operator*, with branch inputs comprising angular inflow and collision kernel and trunks resolving bulk and boundary response. Establish a useful joint approximation/training guarantee for macroscopic output and weighted outgoing trace as epsilon approaches zero. Its contribution can legitimately combine existing boundary correctors, operator factorization, and physics training: the necessary new result is that their interaction controls operator-family error, including finite input sensing, at useful cost. Every ingredient need not be unprecedented.

The baseline literature already contains uniformly stable boundary-corrected PINNs, matched-asymptotic DeepONets, and boundary-AP numerical schemes. A theorem obtained simply by substituting a DeepONet residual into an existing stability estimate is probably too incremental unless it resolves a real family-encoding or approximation obstruction. See the [boundary-corrected PINN](https://arxiv.org/abs/2110.07037), [PVD-ONet](https://arxiv.org/abs/2507.21437), and [classical boundary-AP scheme](https://arxiv.org/abs/1202.1994).

**Strongest simple killer.** For fixed kernel, compute the response matrix once. For varying kernels, interpolate or compress those matrices and compare against reduced-basis/angular-compression methods. If this meets the desired wall-flux tolerance and amortized workload more cheaply, a neural surrogate has not earned its place. Compare identical queried observables, not a neural scalar against a solver's entire distribution.

**Hidden feasibility constraints.** Finite point sensors cannot uniformly encode arbitrary angular functions: an inflow perturbation can vanish at every sensor and still change the response. Specify regularity, resolution, and encoding error. Constants cannot be uniform over collision kernels whose spectral gap vanishes. Neither an unrestricted positive-kernel family nor ever more coefficients is automatically a scientifically meaningful challenge. Choose physically interpretable scattering classes. Also, flux may vanish in a limit; an epsilon-uniform absolute or appropriately scaled estimate does not imply uniformly small relative error.

**Scientific test.** Across held-out scattering and illumination families, correctly rank boundary illumination designs by deposited energy or transmitted/reflected flux, using an independently converged transport reference. The boundary response must affect the decision; improved plots alone do not. This can support a serious computational-methods paper without biological or laboratory validation. It does not establish fusion-wall physics.

**One-week decision.** First measure response-matrix rank, interpolation failure, and corrected-PIDON failure. Retain only if one explicit collision-conditioned encoding/training construction fixes a reproducible failure that these baselines retain, with a plausible uniform bound. Four H100s make the numerical gate realistic; the mentor-supported analysis is the scarce resource.

## 2. Shock generalized-sensitivity PIDON: higher upside, lower completion probability

**Minimal substantive principle.** A single function-conditioned primal/response representation whose learned moving interfaces and changing interaction sequence produce *consistent derivatives of that same learned forward map* for a class of smooth integral observables. Train through weak conservation and event compatibility, then generalize beyond a fixed shock-count template. An independent sensitivity head with attractive optimization results is insufficient: it may not differentiate any consistent forward operator.

**Strongest simple killer.** Integrate the [Cut-DeepONet](https://arxiv.org/abs/2605.19823) regional solution with correctly moving integration limits, differentiate it, and add ordinary sensitivity supervision. The boundary-motion contribution then appears without a new tangent architecture. Classical shock-interaction calculus already exists ([Bressan–Shen](https://www.math.ntnu.no/conservation/2006/022.pdf)). Match front-position accuracy before crediting a new response method; otherwise the purported sensitivity advance may be ordinary state improvement.

**Hidden infeasibility.** The target derivative may not exist at event-order changes, simultaneous collisions, or births. Restrict the first claim to stable separated transverse interactions and explicitly report excluded cases. Learning a variable event graph without dense front labels is a substantial research problem itself. Extending Burgers success to fully wet shallow water adds multiple characteristic families; adding dry fronts would introduce a third project. Finite sensing also limits the initial-function class.

**Scientific test.** Repeated boundary-release optimization for hydraulic bores, with whole control functions and bathymetry families held out. Re-evaluate every proposed update using an independent solver; report wrong descent directions, attained objective, constraints, and total cost. This supports computational control methodology, not operational flood protection. If the practical workload uses one objective and a few solves, a classical generalized adjoint may be preferable.

**One-week decision.** An analytic two-shock merger family plus correctly differentiated Cut/shift baseline is enough to expose the central issue. A single shock is not. Promote above kinetics only if this simple combination demonstrably fails for a specific representation/training reason and a concrete integrable response construction addresses it. Do not promote merely because its research question sounds more novel.

## 3. Wet/dry positive well-balanced flux PIDON: consequential, currently least differentiated

**Minimal substantive principle.** Function-conditioned integrated face fluxes queried through a DeepONet trunk, with a shared conservative update and a demonstrable accuracy/stability advantage across changing wet/dry connectivity. An interaction result linking the representation to consistent shoreline dynamics could be substantive even though conservation, positivity, and well balancing are classical.

**Strongest simple killer.** A hydrostatic-reconstruction finite-volume decoder can supply the advertised structural guarantees; [Audusse et al.](https://publications.imp.fu-berlin.de/478/1/file_2004_siam.pdf) already provide the foundational machinery. Compare a matched-cost coarse solver with reconstruction and a learned-flux baseline. If the neural decoder is effectively running a solver, or the only contribution is three inherited guarantees, reject the thesis.

**Hidden infeasibility.** Positivity and lake-at-rest preservation do not ensure correct inundation topology or arrival times. Near flat thresholds, tiny height errors can create false connections; an unconditional uniform shoreline bound is unrealistic. A projection can be nonlocal and expensive. Momentum/source balance and entropy remain necessary beyond the mass budget.

**One-week decision.** Emergent-island equilibrium, dry dam break, and oscillating-basin cases with held-out terrain families suffice for the gate. Retain only with a specific failure of strong classical/learned-flux baselines and a new construction that fixes a meaningful inundation endpoint at competitive total cost.

## Commitment criterion

Do not spend the remaining months developing all three. Freeze an application tolerance and workload, run the two strongest baseline gates, then choose one. If neither reveals a reproducible unmet need, all three are too weak **as currently specified**. The replacement criterion is concrete: an existing PIDON must fail a physically meaningful operator-family task despite correct physics and adequate resolution; a simple classical reduction must also fail the relevant accuracy/cost target; and a proposed new branch–trunk learning construction must explain why it repairs that failure. A fresh application name, larger network, or broader parameter sweep is not a substitute.


<a id="part-4"></a>

# Environmental and geophysical PIDON routes — adversarial review

Checked 2026-09-22. This review keeps physics-informed DeepONet central: a branch encodes input **functions**, a trunk queries coordinates, and physical constraints shape the learned operator. A standard simulator with an incidental neural correction, a generic FNO project, or an ordinary PINN solving one instance would not satisfy the requested direction. Thirty-five primary sources are registered in `sources_environment.json`; access limits are stated per source. No experiment below has been run by this review.

**Verdict:** environmental importance and public reference problems are strong, but changing domains does not remove saturation. I would permit a short methods gate for **wet/dry balance-law operators**, followed by a substantially riskier **phase-appearance reactive-transport operator** only if a precise mathematical distinction survives mentor review. Neither is yet an established novel method. Most attractive application slogans already have direct PIDON papers, including several published in 2026. Neither conditional program currently justifies a Nature-level claim.

## Eight-route comparison

| Route | What already exists | Public evidence and actual independence unit | Verdict |
|---|---|---|---|
| Flooding and wet/dry interfaces | 2026 PI-DeepONet handles rainfall, nonuniform terrain and wet/dry cases [ENV01]; PI-SWE-DeepONet studies Sacramento River OOD behavior [ENV02]; August 2026 WRR already studies 2D SWE operator learning [ENV03]. | Zenodo five-case code/data deposit; HydroShare archive; analytic SWASHES. Split entire terrain/catchment families and forcing shapes, not pixels or shifted copies of one hydrograph. | **Conditional H1:** preserve the balance law and admissibility across a moving boundary, with a real methodological result. “PIDON flood forecasting” is taken. |
| CO2 multiphase storage | U-DeepONet already models pressure/saturation; September 2026 hybrid DeepONet covers 3D multiphase reservoir flow [ENV13–14]. | SPE11: 18 contributing groups and 77 archives, sharing benchmark geometries across scales. FluidFlower offers physical injection experiments, mostly a shared apparatus [ENV15–17]. | Reject generic plume surrogate or architecture hybrid. Solver agreement is not physical ground truth; one common geometry is not 77 independent reservoirs. |
| Mineral reactions and contaminant transport | Porous-DeepONet; geometry-aware PRT-DeepONet covers sorption and Monod kinetics; AP-DeepONets, AP-MIONet and stiff-chemistry AMORE already exist [ENV18–22]. | PHREEQC supplies open equilibrium/kinetic/transport reference examples. Inputs and chemistry can be varied reproducibly; experimental claims require an additional verified dataset. | **Conditional H2:** singular reaction limit with mineral appearance/disappearance. Merely adding conservation, positivity, or an AP loss is preempted. |
| Seismic propagation/inversion | GlobalTomo includes physics-ML and FWI baselines; eikonal PI-Fourier-DeepONet and PhysLoc-DeepONet already cover travel time and limited-data localization [ENV25–27]. | Public synthetic Earth models; source locations/receivers from the same Earth must stay together. PhysLoc uses ToC2ME real microseismic data, but a new inverse target still needs its observation-model audit. | Reject generic fast FWI/sparse-source PIDON. High-frequency wave accuracy, unmodeled attenuation and inverse ambiguity make a new validated method difficult by February. |
| Tsunami/wave reconstruction | Wave2D-DeepONet already maps one gauge history to spatiotemporal waves over variable bathymetry [ENV28]; ENV01 also includes runup. | NOAA analytical/laboratory/field benchmarks, including Monai Valley [ENV29]. Different gauges of one event are not independent events. | Useful **external validation of H1**, not a separate novelty claim. A gauge-to-field map is generally conditional on known bathymetry/source assumptions. |
| Ice dynamics, grounding lines, fracture | Multifidelity DeepONet already models Humboldt glacier [ENV30]. Fracture/phase-field neural operators are additionally crowded in the mechanics literature. | MISMIP+ includes buttressing and melt perturbations across 15 model participants, not 15 observed glaciers [ENV31]. | Defer. Grounding-line movement is important, but fixed-bed surrogate results do not establish correct instability thresholds, calving or sea-level projections. |
| Atmospheric subgrid/weather closure | ClimSim-Online has 5.7 billion simulated column pairs and an online framework; constrained learned convection already has multiyear coupled tests [ENV32–33]. | Public data/code, but columns/timestamps are correlated within weather states and simulation climates. Hold out years, climate forcing regimes and model configurations. | Defer. Branch vertical profiles plus trunk pressure is a valid PIDON; replacing a U-Net by it is not a contribution. Offline accuracy cannot establish climate stability. |
| Unsaturated soil and infiltration | August 2025 PI-DeepONet already learns water movement under time-varying infiltration boundaries [ENV34]. | Richards reference solutions and public hydrological observations can support tests, but rainfall, soil law and sensor observation processes must match. | Reject generic Richards PIDON. Root's additional ICLR 2026 local-subspace prior also narrows multiscale/high-contrast solver proposals. |

## H1: a conservative and well-balanced operator at moving wet/dry boundaries

**Scientific question.** Can an amortized operator predict where and when water crosses a barrier without inventing water, erasing a shallow connection, or generating flow from a resting lake? Those failures change inundation boundaries and arrival times even when average depth RMSE looks good. The broader object is a balance-law operator with moving admissible support, shared by coastal inundation and overland flow. Broader transfer must be demonstrated, not assumed from a shared PDE label.

**Formal target.** Let the input function tuple be

\[
a=(b(x),n(x),h_0(x),q_0(x),r(x,t),q_{\partial}(s,t)),\qquad
\mathcal G:a\mapsto (h,q)(x,t),
\]

with bed elevation, roughness, initial depth/discharge, rainfall and boundary hydrographs. Multiple branches encode these sampled functions; the trunk receives space-time coordinates or oriented face-time queries. The constraints are mass balance, shallow-water momentum balance with bed/friction sources, nonnegative depth, appropriate wet/dry discharge behavior, and lake-at-rest equilibrium \(q=0,\ h=(H-b)_+\) under compatible zero forcing. Momentum need not be globally conserved over a sloping bed. Velocity relative error at exactly dry cells is not a valid performance target.

**Concrete method to investigate, not an established invention.** Have the branch–trunk operator represent shared **time-integrated face fluxes and source contributions**, from which control-volume states are reconstructed, instead of independently predicting incompatible cell values. Build lake-at-rest hydrostatic cancellation into the representation; train weak momentum balance and an admissibility/entropy condition. A proposed constraint layer must control nonnegative water budgets using shared face fluxes. Enforcing positivity by clipping each cell independently would destroy conservation; suppressing residuals wherever the model predicts dry conditions can reward false dryness. A linear branch–trunk output may need nonlinear reconstruction to resolve moving fronts, but that ingredient itself is already known.

The methodological deliverable would have to be a **family-level consistency/stability result and a practically useful approximation advantage**, not a longer list of loss terms. For example, establish exact discrete mass accounting and equilibrium preservation for every branch input, conditions under which positivity holds, and convergence toward the intended admissible weak solution as representation/quadrature are refined. Any shoreline-error bound needs explicit front nondegeneracy assumptions; flat contacts and topology changes make unconditional front-location bounds implausible. If guaranteeing these properties requires ordinary sequential finite-volume work at the original resolution, the supposed amortization benefit may disappear.

**Closest-prior-art boundary.** Audusse et al. already achieved well-balancing, positivity and an entropy property by hydrostatic reconstruction in 2004 [ENV06]. Weak/entropy PINNs already exist [ENV10]. Shift-DeepONet already addresses the linear-reconstruction obstacle for discontinuities [ENV11]. A May 2026 flood preprint already uses hydrostatic reconstruction between coarse and fine scales [ENV12]. More directly threatening, HypNO learns on a space-time finite-volume graph with upwinding/entropy [ENV08], and geometry-aware DeepONet already learns finite-volume gradient reconstruction with entropy/TVD penalties [ENV09]. Thus neither learned fluxes, hydrostatic reconstruction, weak residuals nor shifting the trunk is independently new. H1 survives only if their interaction reveals a specific unresolved operator-approximation problem and the proposed solution materially improves on the strongest combination of existing methods. **Novelty is unestablished.**

**References and fair experiment.** Begin with SWASHES lake-at-rest with emergent topography, wet/dry dam breaks and oscillating basins [ENV07]. Generate variable-function families with an independently verified conservative solver such as a hydrostatic-reconstruction finite-volume implementation; compare two resolutions/solvers to bound reference error. Then use the public ENV01/02 examples and a NOAA laboratory case. Laboratory waves are validation measurements, not a large independent training set. Test unseen terrain classes, disconnected depressions, narrow barriers and waveform families; hold all remeshings, gauges and shifted events of a terrain/source parent in one split. Test pure equilibrium and near-equilibrium cases separately from shocks.

Required baselines: optimized classical finite volume at matched error; coarse finite volume plus reconstruction; POD/reduced-basis with transported snapshots where applicable; standard PI-DeepONet; shift/nonlinear DeepONet; an implementation faithful to the nearest conservative learned-flux method. Include data generation, training, corrective projection and query cost. Report the number of scenario queries needed to amortize offline cost, and compare CPU/CPU and GPU/GPU where supported rather than quoting only CPU-solver/GPU-network ratios.

**Meaningful endpoints.** Inundation extent and false wet connections, shoreline/arrival error, peak depth at held-out gauges, domain and local volume budgets, spurious equilibrium discharge, and error near first overtopping. Normalize errors using declared physical scales rather than the number of dry pixels. Choose numerical tolerances using solver convergence and experimental uncertainty; do not invent universal flood-safety thresholds.

**One-week falsifier.** Days 1–2: reproduce the published small 1D cases and build analytic equilibrium/wet-dry tests. Days 3–4: train a modest standard PIDON and the simplest hydrostatic/weak-constraint baseline over varying bed and inflow functions. Days 5–6: test a shared-flux prototype on withheld front/terrain families, checking whether its constraint projection costs as much as solving. Day 7: stop unless it yields a repeatable gain in front/arrival error at matched cost **beyond** the inexpensive classical and conservative-operator alternatives. Stop earlier if it only works after labeling each terrain or if novelty reduces to a new loss weight. Four H100s are sufficient for this bounded audit; they do not make large terrain diversification or a proof automatic.

## H2: equilibrium-limit PIDON with changing mineral phase assemblages

**Formal target.** A branch receives spatial initial component totals, flow/permeability functions, injected concentration histories, and reaction time-scale parameters. The trunk queries \((x,t)\). Outputs are aqueous species and mineral amounts. A representative family obeys

\[
\partial_t(\phi c)+\nabla\!\cdot J(c)=N R_\varepsilon(c,m),\qquad
B N=0,
\]

with element-balance matrix \(B\). As selected reactions become fast, the solution approaches a chemical equilibrium problem whose active mineral set changes. For a reversible equilibrium mineral, nonnegative amount and saturation affinity satisfy a complementarity condition; kinetic minerals obey their kinetic law and should not be incorrectly forced to equilibrate. Initial layers and transport fronts must be distinguished from the equilibrium limit.

**Conditional method question.** Can a PIDON trained over functional injections and media learn the transport-to-equilibrium response uniformly across stiffness and mineral appearance/disappearance, without either an exploding residual scale or a fixed active-set assumption? A possible construction would predict element-conserving coordinates plus an active-set-compatible chemical correction, training both transport balance and the correct limiting equations. The candidate novelty must be an analysis/algorithm for **changing equilibrium manifolds under operator learning**, not “AP plus chemistry.” AP-DeepONet/AP-MIONet already address singular limits [ENV20–21]; AMORE already constrains chemistry outputs [ENV22]; proximal solution operators already handle variational inequalities [ENV23]. Their applicability must be tested rather than dismissed because their original examples differ.

**Why this might matter.** Precipitation/dissolution can change mobile contaminant concentration, mineralized carbon and permeability. Wrong phase appearance can create a qualitatively wrong breakthrough prediction despite a small average species error. However, uncertainty in reaction rates/thermodynamic databases is a separate scientific limitation. A numerical surrogate cannot establish a new geochemical mechanism merely by imitating PHREEQC.

**Baseline and validation design.** Start with a published PHREEQC advective/dispersion example with mineral equilibria, varied inlet pulses and initial mineral inventories [ENV24]. Add one genuinely kinetic problem to distinguish finite-rate dynamics from the fast limit. Compare adaptive stiff integration with equilibrium projection, PHREEQC, and Reaktoro's on-demand learning: the latter already preserves mass and reuses previous equilibrium calculations with adaptive full-solver calls [ENV35]. Also compare PRT/Porous-DeepONet and AP-MIONet-style losses [ENV18–21]. Split inlet waveform families, initial mineral-assemblage families and spatial heterogeneity parents; sample holdouts in log reaction time scale and active-set transition regions. Do not randomly split neighboring grid cells or call repeated states along one transport trajectory independent chemistry samples.

Endpoints: component mass imbalance, negative species/mineral counts, equilibrium-affinity violations, mineral-front location, mobile contaminant breakthrough integral/time, and total wall-clock cost including the chemistry correction. Public synthetic references suffice for a computational methods paper; experimental claims remain unavailable until independent measurements are identified and audited.

**One-week falsifier.** Reproduce one PHREEQC example, generate a small crossed set of inlet histories and mineral inventories, and measure how often simple on-demand equilibrium reuse already solves the expensive chemistry. Compare a standard and limiting-equation PIDON across reaction scales before developing anything elaborate. Stop if the proposed gain vanishes against Reaktoro reuse/adaptive integration, if the mineral correction simply runs the original solver at every query, or if a fixed active-set model performs equally well on all actually available tests. This is higher risk than H1: the needed new principle and broadly useful benchmark have not yet been established.

## Data audit and temporal limitations

`environment_data_manifest.json` records independently queried API inventories:

- Flood ENV05: **5 ZIP files, 1,380,029,775 bytes**. Only Case1/Case2 were downloaded and inspected in memory; they contain 1D steady Python/MATLAB/model files. The 2D archives were not decoded.
- HydroShare ENV04: **1 HydroNet.zip, 1,446,326,126 bytes**; metadata only.
- SPE11 ENV16: **77 ZIP files, 28,229,298,449 bytes**; manifest only. Do not confuse these with independent reservoirs or a ground-truth ensemble.
- A July 2026 [tsunami-surrogate deposit](https://zenodo.org/records/20974604), encountered during the novelty search, has **22 files, 61,235,441,882 bytes**. Its description already includes strict bathymetry holdouts, distribution shifts and multiple reference solvers. Only metadata was verified; its provenance/model-ready arrays remain unaudited, and it is not the primary validation basis proposed here.

Searches returned an October 2026 Journal of Hydrology hydrograph-to-field paper and a November 2026 trapping-index paper. Their issue dates exceed the cutoff; online publication before 2026-09-22 was not verified, so they are excluded from the counted evidence and cannot support a priority claim. Search-result recency labels were not treated as publication dates.

The current review has screened eight routes and pursued two exact conditional questions. It has not proven either novel, audited every cited implementation, or exhausted environmental science. The strongest claim supported now is that these two gates are more defensible than another generic environmental PIDON application.


<a id="part-5"></a>

# Energy, materials, and kinetic transport: adversarial PIDON direction review

Review cutoff: **2026-09-22**. Resources: four H100 GPUs, Lu Lu/Sifan Wang mentorship, approximately February 2027 target, public data/simulation only. PIDON means physics-informed **branch/trunk DeepONet operator learning**, not a generic neural PDE solver. Search breadth does not establish novelty. Publisher abstracts were inspected where full text was unavailable; claims in those papers have not been reproduced. The companion source registry records access and publication status.

**Assessment:** This search does not establish a ready-to-claim novel algorithm. It does identify two precise, computationally accessible theses worth a short falsification gate: (A) learning boundary response uniformly across the kinetic–diffusive transition while jointly varying angular inflow and collision law; (B) learning kinetic response without erasing phase-mixed information needed by later forcing. A is more immediately compatible with a focused mathematical PIDON contribution; B has a more striking physical stress test but greater modeling and prior-art risk. Neither warrants a major-journal prediction. Materials and batteries have excellent scientific importance but their obvious PIDON formulations are already directly occupied.

## Eight route assessments

### 1. Battery electrochemistry, degradation, and fast charging

**Important endpoint:** charging protocols that limit degradation or lithium plating while meeting a charging-time target. A defensible functional operator would consume a current history, temperature boundary history, spatial electrode properties, and an initial electrochemical state, returning internal states and terminal response. Merely using a scalar cycle count as a trunk coordinate is a much weaker operator problem.

**Closest art and classical attack:** [Zheng et al. 2022](https://arxiv.org/abs/2205.03508) already compose electrode physics-informed DeepONets and a voltage network, consume current curves, and infer diffusivity. [Brendel et al. 2025](https://www.sciencedirect.com/science/article/pii/S2352152X25017682) use parametrized PI-DeepONets for current-profile design of experiments and Fisher information in the single-particle model. [An August 2026 IEEE Sensors paper](https://ieeexplore.ieee.org/abstract/document/11657341/) already combines DeepONet, neural-ODE degradation, pretraining, and loss balancing for state of health. The [SPMe asymptotic derivation](https://arxiv.org/abs/1905.12553) and [SPMe with side reactions](https://arxiv.org/abs/2206.05078) are essential cheap physical competitors. PyBaMM makes reduced and full models readily accessible. A [2025 parameter-embedded neural-operator preprint](https://arxiv.org/abs/2508.08087) further challenges dynamic-load generalization; it is a comparator, not permission to replace PIDON with FNO.

**Public evidence and limits:** the [Severson/Attia 2019 experiment](https://petermattia.com/papers/Severson%2C%20Attia%20et%20al.%20-%202019%20-%20Data-driven%20prediction%20of%20battery%20cycle%20life%20before%20capacity%20degradation.pdf) publishes cycling data under different charging policies. It does not observe every internal degradation mechanism or arbitrary counterfactual protocols. Battery Archive's [metadata](https://www.batteryarchive.org/metadata.html) distinguishes square-wave cycles and application duty cycles, but its [FAQ](https://batteryarchive.org/faq.html) directs bulk-download requests to email; do not assume every advertised corpus is immediately downloadable without contacting someone. This review did not download the MATR manifest.

**Leakage unit:** entire cell, manufacturing/test batch, and charging-protocol family, with all cycles and diagnostic windows grouped. Chemistry transfer is a separate, harder claim. **Cheap falsifier:** reproduce a cell/protocol-held-out SPMe fit and simple degradation model; if uncertainty about physical parameters dominates differences between solvers, improved operator interpolation will not solve the endpoint. **Decision:** do not select generic battery PIDON, SOH forecasting, or differentiable charging optimization as the methodological thesis. A plating-onset or irreversible-memory claim would require a separate public-observation/identifiability audit.

### 2. Battery thermal runaway

**Important endpoint:** onset time, heat-release distribution, and propagation under a specified abuse/thermal protocol. This matters beyond merely fitting a temperature curve. However, [Jeong et al. 2026](https://www.sciencedirect.com/science/article/abs/pii/S2590116826000330) already propose a physics-informed latent ensemble DeepONet trained with synthetic data for real-time runaway prognosis.

The [Battery Failure Databank](https://nrel.sitefinity.cloud/transportation/battery-failure) is a concrete public experimental lead: hundreds of commercial-cell abuse tests; cell model/format, trigger type, heat partition between casing/ejecta, masses, heating power, and trigger duration. Many tests link radiographic videos. This is **not verified here as a dense, synchronized surface-temperature/input-history corpus** suitable for training the proposed prognosis operator. [A 2024 Nature Communications study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11437010/) already learns heat-release variability from that databank. Cell-level randomness and omitted abuse details limit identifiability.

**Competitors:** calibrated lumped Arrhenius/reaction heat balances, finite-volume thermal networks, hierarchical cell-design/trigger statistical models, the existing latent ensemble DeepONet. **Split:** manufacturer/model family and abuse mechanism; no fragments of the same abuse test across splits. **Falsifier:** check whether the public manifest actually supplies histories, then whether a calibrated low-dimensional thermal model already predicts the retained endpoint within experimental variation. **Decision:** compelling engineering problem, weak new-PIDON case unless a new learning principle for near-threshold event response is developed and tested; adding uncertainty or an event-weighted loss alone is insufficient. Simulated onset certification cannot be presented as a real-cell safety guarantee.

### 3. Electrochemical interfaces and deposition

**Important endpoint:** how surface chemistry, ionic correlations, and forcing alter capacitance or deposition instability. This is a genuinely multiscale problem, but the direct operator opportunities are crowded. [DeepM&Mnet](https://www.sciencedirect.com/science/article/abs/pii/S0021999121001911) already combines operator networks for electroconvection and sparse observations. A [July 2026 explicit-solvent thermodynamic DeepONet](https://www.sciencedirect.com/science/article/abs/pii/S0009250926005373) predicts electric-double-layer densities within a classical density-functional model. [Phase-Field DeepONet](https://arxiv.org/abs/2302.13368) already trains through free-energy minimizing movements for Allen–Cahn/Cahn–Hilliard pattern formation.

**Competitors:** Poisson–Nernst–Planck/Stokes solvers, density-functional equilibrium calculations, stability analysis, adaptive phase-field solvers, and classical reduced models. **Public-data limitation:** these papers establish computational reference systems; this review did not verify a public experimental corpus jointly varying surface chemistry and functional drive while resolving interface dynamics. Synthetic truth remains conditional on the assumed closure. **Split:** electrolyte/surface-chemistry family and initial roughness generator, not crops from one evolving interface. **Falsifier:** show a scientifically consequential failure of established continuum/phase-field reduction that a learned operator can repair using observable information. **Decision:** reserve; no independently justified method gap identified. An interface-focused second application could later establish breadth for a successful kinetic boundary methodology, but should not be claimed in advance.

### 4. Kinetic transport, plasma closure, and boundary layers

**Important endpoints:** wall flux, energy deposition, loss of kinetic information in fluid limits, and response to subsequent forcing. The strongest direct DeepONet competitors include [APCON](https://arxiv.org/html/2306.15891v2), [AP-MIONet](https://arxiv.org/html/2407.14921v1), and [collision-invariant DeepONets](https://arxiv.org/abs/2402.16613). Conservation, asymptotic-preserving bulk loss, collision-operator approximation, and multiple functional branches are therefore existing ideas. [Xiao 2025](https://xiaotianbai.com/documents/publications/xiao2025-differentiable.pdf) also embeds learned kinetic collision response in differentiable simulation.

Exact boundary-scope audit: APCON's inflow example fixes incoming values at 1 and 1/2 and learns the initial-distribution-to-solution map; it does not demonstrate a family of angular inflow laws. AP-MIONet explicitly uses periodic spatial boundaries in all its numerical examples. These observations identify untested scope, **not proof that the methods fail**. The candidate A below asks whether a substantive operator-family method can close that scope. Candidate B faces especially close [July 2026 non-Markov neural closure](https://arxiv.org/html/2607.29364v1), as well as [2025 heat-flux operator closure](https://arxiv.org/abs/2503.11090).

**Public reference:** [Gkeyll](https://github.com/gkeyllorg/gkeyll) supplies open kinetic simulation infrastructure; targeted 1D1V tests are feasible without a plasma laboratory. Their success would demonstrate numerical/physical-model progress, not experimental fusion control. **Split:** complete initial-distribution families, full forcing protocols, scattering-law families, and independent discretizations. **Decision:** retain narrowly specified candidates A/B for a falsification gate.

### 5. Fusion core transport, equilibrium, and edge turbulence

**Important endpoint:** physically reliable prediction of heat/particle transport and confinement response across plasma conditions. [TORAX](https://arxiv.org/abs/2406.06718) and its [public code](https://github.com/google-deepmind/torax) already provide a fast, differentiable transport simulator with established learned transport closures. Equilibrium/separatrix reconstruction has a [2024 neural-operator precedent](https://www.sciencedirect.com/science/article/pii/S0920379624000474); a [2025 IAEA conference contribution](https://conferences.iaea.org/event/392/papers/36296/files/13411-Yuhang%20Luo-FEC.pdf) specifically uses physics-informed DeepONet for equilibrium reconstruction. Treat the latter as conference evidence, not an independently verified journal result.

A concrete [2026 Gkeyll TCV Miller-geometry scan](https://zenodo.org/records/20146930) contains 256 simulations varying elongation, triangularity, and heating power. The repository describes approximately **75 TB** of outputs hosted on NERSC, with distribution functions, moments, geometry, and diagnostics; only the small metadata/README listing was inspected. This is a valuable numerical corpus, but not 256 experimentally independent tokamaks, and four GPUs do not remove storage/I/O constraints.

**Competitors:** TORAX plus QLKNN, reduced transport/stability models, published gyrokinetic solvers, lower-dimensional interpolation over this three-parameter scan. **Split:** entire simulation and held-out parameter regions; the geometry parameterization defines the family boundary. **Falsifier:** test whether interpolation of integral fluxes already saturates the corpus, and whether the proposed PIDON improves a held-out physical response beyond the existing closure. **Decision:** do not start with a broad fusion foundation model. Dataset access alone is not a methodological opportunity. Core transport may be a later transfer setting for a validated kinetic-method contribution.

### 6. Phase change and additive manufacturing

**Important endpoint:** melt-pool geometry, solidification time, residual strain/distortion, and sensitivity to scan-path changes. The branch can naturally consume a laser path/power history and material fields; a coordinate trunk predicts temperature, liquid fraction, and stress. But [multi-track PI-DeepONet temperature prediction](https://arxiv.org/abs/2502.01820), [advanced DeepONets for materials processing](https://doi.org/10.1016/j.addma.2024.104266), and [DeepONet-based graph prediction of printing distortion](https://www.sciencedirect.com/science/article/pii/S2214860425004282) already occupy those straightforward formulations. [Free-boundary neural operators](https://www.nature.com/articles/s42256-026-01233-9) and [DeepONet moving-boundary Bayesian inversion](https://www.sciencedirect.com/science/article/pii/S0045782526002616) further threaten generic interface tracking and inversion claims.

**Public experiment:** [NIST AM Bench 2022](https://www.nist.gov/ambench/am-bench-2022-challenge-problems-and-measurement-results) provides specific challenge definitions and results. [MDS2-2711](https://data.nist.gov/od/id/mds2-2711) is a public residual-strain/stress/part-deflection record for IN718 builds. The [AMB2022-03 description](https://www.nist.gov/document/amb2022-03-measurement-and-challenge-descriptions-version-101) specifies thermography processing and repeated cases. Apparent temperature is not automatically true material temperature; emissivity and optical-path effects must enter any comparison. Some NIST links remain pending review, so available protocols must be checked individually.

**Competitors:** calibrated Rosenthal-type heat-source approximation, reduced thermal models, enthalpy finite-volume/finite-element solvers, and thermo-mechanical reduced bases. **Split:** complete build/scan-path family/material, never neighboring camera pixels or tracks from the same build. **Falsifier:** compare process-decision ranking or melt duration against these baselines on the exact public cases before expensive 3D training. **Decision:** strongest experimental anchoring among the materials routes, but not presently the strongest method novelty. Useful second testbed only if a general event/front learning principle survives a separate prior-art search.

### 7. Hysteretic constitutive behavior and plasticity

**Important endpoint:** reliable stress response under unseen loading paths, cyclic dissipation, ratcheting, and accumulated damage. History functions are legitimate branch inputs. However, [June 2026 sequential DeepONets](https://www.sciencedirect.com/science/article/pii/S0749641926000835) explicitly address plastic/thermoviscoplastic transient histories; their data-availability statement says on request. [Material-response-informed DeepONet](https://arxiv.org/abs/2401.09977) uses material response and microstructure for crystal plasticity. [Bi-fidelity DeepONet](https://www.sciencedirect.com/science/article/pii/S0307904X24003317) already handles uncertain degrading/pinching hysteresis. [Magnetic-hysteresis neural operators](https://research.tue.nl/files/344270290/jndcxtxwtsrkhqmkvydbcmzfzvfcfjwy.pdf) include a variant called rate-independent FNO that removes the time-coordinate input and tests changes in sampling rate. That threatens a simple sampling-rate-robustness claim; the inspected evidence does not establish invariance under arbitrary nonlinear time reparameterization. An [August 2026 SSRN preprint](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7268218) replaces constitutive return mapping with DeepONet and derives consistent tangents.

**Competitors:** return mapping with internal variables, Preisach/Prandtl–Ishlinskii/Bouc–Wen models where appropriate, POD/hyper-reduced crystal plasticity, and recurrent thermodynamic networks. **Information limit:** equal macroscopic strain histories need not identify microstructural state; a causal history encoder cannot remove unspecified initial damage or texture. **Split:** entire material/microstructure realization plus complete loading-path grammar; randomized windows from one cycle leak state. **Falsifier:** fit a low-dimensional internal-variable model and test nonproportional load/reversal histories. If it is already adequate, PIDON adds complexity. **Decision:** viable computation, high methodological crowding; do not select generic memory, thermodynamic loss, or return-mapping replacement.

### 8. Fracture, defects, and topology change

**Important endpoint:** crack nucleation load, branching, path competition, and failure under variable geometry/loading. [Variational DeepONet fracture](https://arxiv.org/abs/2108.06905) already uses energy-based physics and initial crack information. [A 2025 DeepONet study](https://www.sciencedirect.com/science/article/pii/S0045782525002567) studies nucleation/propagation, different trunk architectures, and branching cases. [Hydraulic-fracture En-DeepONet](https://www.sciencedirect.com/science/article/pii/S0045782525000222) extends the territory to coupled flow. [Discrete-particle crack prediction](https://arxiv.org/abs/2506.01976) is another competitor. Generic topology-aware prediction therefore needs a much sharper claim.

**Competitors:** adaptive phase-field FEM, energy minimization with irreversibility, cohesive-zone/XFEM and reduced methods; solver tolerances and metastable minimizers themselves affect labels. [Manav et al.](https://arxiv.org/abs/2404.13154) discuss the difficulty of energy-based neural fracture optimization. **Public evidence limitation:** no independent raw experimental fracture corpus with all boundary/loading histories and defect fields was verified here. Simulation-only work must say which fracture model is truth. **Split:** parent specimen/defect construction, complete crack trajectory, material family. **Falsifier:** quantify competing solver solutions and loading-threshold variation before proposing a deterministic learned path. **Decision:** substantial science but hazardous five-month thesis unless a demonstrated operator representational obstruction, not simply hard visuals, motivates the method.

## Candidate A: collision-law-conditioned boundary response PIDON

**Precise hypothesis, not an established invention:** a branch/trunk learner exploiting linearity in incoming data and nonlinear dependence on collision law can approximate a family of kinetic boundary responses with a demonstrably useful error/cost tradeoff, uniformly through the diffusive limit, including outgoing flux. It should be formulated first for a well-posed slab transport class with reciprocal, positive, uniformly gapped collision kernels. Do not start with unrestricted nonlinear Boltzmann equations or curved grazing boundaries.

For the stationary equation

\[
\varepsilon v\partial_x f=Q_k f-\varepsilon^2 a(x)f+\varepsilon^2s(x,v),\qquad f|_{\Gamma_-}=g,
\]

learn

\[
\mathcal G_\varepsilon:(g(\cdot),k(\cdot,\cdot),a(\cdot),s(\cdot,\cdot))
\mapsto (\rho(x),j(x),f|_{\Gamma_+},f_{\rm layer}(x/\varepsilon,v)).
\]

Initially fix absorption/source if necessary to keep the analysis tractable. A potential architecture retains a linear branch in angular inflow, a nonlinear collision-kernel branch, and bulk/layer trunks with matched traces. The **research contribution must go beyond assembling those existing parts**: identify a collision-conditioned representation/encoder or training objective for which sensor and angular-quadrature errors, physics residuals, and boundary matching control the macro field and a weighted outgoing trace with constants independent of epsilon over a stated kernel class. A nontrivial proof must expose dependence on the collision spectral gap, angular regularity, and grazing directions. An integral-flux or weighted-trace theorem is more defensible initially than uniform pointwise accuracy everywhere.

**Exact prior-art delta and risk:** [Lu/Wang/Xu 2021/2022](https://arxiv.org/abs/2110.07037) already combine uniformly stable micro–macro PINNs with anisotropic-inflow boundary correctors. [PVD-ONet](https://arxiv.org/abs/2507.21437), revised April 2026, already combines multiple DeepONets with Prandtl/Van Dyke matching on singularly perturbed problems. [Bai/Chen/Wu 2025](https://arxiv.org/abs/2511.04991) provide uniform-error, structure-preserving neural surrogates for periodic transport. None of the inspected papers establishes the specific joint angular-inflow/collision-law operator-family result above; this is a bounded search observation, not a priority claim. A PINN-to-DeepONet conversion or an epsilon-weighted residual would not close the gap convincingly.

**Classical cost challenge:** [Lemou/Méhats 2011](https://arxiv.org/abs/1012.2976) and [2012](https://arxiv.org/abs/1202.1994) already handle incoming boundary data in boundary-AP micro–macro schemes. Fixed-kernel half-space response is linear in inflow, so precompute a response matrix/Chandrasekhar map and apply it cheaply; ML may lose completely. Varying the full collision law invalidates a single cached matrix, but does not defeat interpolation, reduced bases, or [adaptive angular compression with error estimates](https://arxiv.org/abs/2408.08783). The PIDON must beat these, not only a repeatedly refined full kinetic solve. [2026 neutron-transport DeepONet](https://www.tandfonline.com/doi/full/10.1080/00295639.2025.2586955) already varies source distributions and scattering cross sections, so scalar scattering variation alone is too weak.

**Enabled result:** repeated transport/inverse-design queries with reliable wall flux as bulk transport becomes diffusive; demonstrate an actual boundary-design ranking or parameter-estimation improvement over a bulk-accurate surrogate. This is initially radiative/neutron/phonon-style transport methodology, not automatically a validated plasma-wall model. [Public LWX code](https://github.com/woodssss/PINN-for-multiscale-RTE) permits a reproducible baseline. No wet-lab evidence is required for a strong numerical-analysis contribution, but experimental claims remain absent.

**Clean split:** hold out whole scattering-kernel families and angular illumination families, with independently generated test inputs; all epsilon versions of one base kernel/inflow pair belong to one family group. Separately test epsilon extrapolation with fixed families to isolate the singular limit. Do not claim kernel-family transfer from merely new coefficients of one fixed Legendre expansion.

**Seven-day falsifier:** day 1–2 build accurate discrete-ordinate/half-space response operators and quantify their singular values and cached/interpolated cost for the intended class; day 3 compare APCON-style and LWX/PVD-corrected PIDON on genuinely anisotropic inflow; day 4–5 evaluate the simplest linear-response/kernel-interpolation competitor; day 6–7 articulate and test a proposed uniform encoder/training property. Stop if existing corrected PIDON already meets the target, if cached/reduced classical responses meet the endpoint more cheaply including amortized setup, or if all improvement comes from adding correct boundary conditions rather than a new learning principle. Retain if a reproducible accuracy/rank/cost obstruction is found and the new operator construction addresses it. Four H100s are ample for the initial slab gate; they do not substitute for the theorem.

## Candidate B: retain kinetic phase memory for future forcing

**Precise hypothesis:** a PIDON with a physically justified representation of unresolved phase information can generalize driven kinetic response across pulse compositions and delays without introducing false dissipation. Use the Vlasov–Poisson model with controlled electric forcing and optional collisions:

\[
\mathcal H:(f_0(x,v),E_{\rm drive}(x,t),\nu)\longmapsto(f(x,v,t),E(x,t),q(x,t)).
\]

Functional initial-distribution and drive branches are essential. A moving/characteristic-coordinate trunk and analytically handled free streaming could be useful ingredients, but are not themselves a novelty claim; Shift-DeepONet and transport-aligned approximations must be compared. To make a true method thesis, derive a representation or compression rule that preserves the part of phase mixing recoverable by a later drive, with a quantified rank/error advantage over an ordinary separated trunk. Establish which initial conditions and forcing classes permit it. A reduced-moment history alone may not determine a unique future, so do not promise arbitrary hidden-state reconstruction.

**Closest art:** the [July 2026 Burles/Camporeale/Pezzi preprint](https://arxiv.org/html/2607.29364v1) already trains a non-Markov FNO heat-flux closure online for nonlinear Landau damping. Its authors explicitly explain dependence of the effective flux on the fluid discretization and training distribution and leave solver-independent portability open. Their inspected HTML contains no plasma-echo test. This makes controlled echo/solver-transfer a useful falsification target, not proof of a novel architecture. The [2025 multi-moment heat-flux paper](https://arxiv.org/abs/2503.11090) is another close comparator. Replacing those networks with DeepONet, adding a memory branch, or adding an energy constraint is insufficient.

**Endpoint and baselines:** echo time/amplitude, energy exchange, and recovery under unseen pulse delays/wavenumbers; compare resolved Vlasov solvers, Hermite/spectral truncations, Landau-fluid/Padé closures, explicit history models, the existing online neural closure, ordinary PIDON and shifted/transport-coordinate PIDON. Separate collisionless fine-scale reversibility from collisional dissipation. Good decay curves alone do not establish retained kinetic information.

**Data, splits, feasibility:** public Gkeyll or independently verified semi-Lagrangian references can generate full forcing families in 1D1V. Hold out pulse grammar, initial-distribution construction, delay/wavenumber ranges, and entire trajectories; test on a second solver/resolution. A 2–3 day classical pilot should produce a converged echo and show a baseline's information loss; a one-week PIDON gate then tests whether a simple moving-coordinate trunk already solves it. If so, the candidate reduces to a benchmark/application unless a new quantitative learning principle remains. Feasible as computational plasma research, but nonlinear high-dimensional extension before February is a high-risk expansion.

## Selection rule

Start with candidate A's cheap response-caching and boundary-transfer tests if the user wants an actionable PIDON thesis immediately. Keep B as an independent competitor until the first obstruction is demonstrated. NIST manufacturing has the clearest route to a later public experimental stress test, but should not be added merely to decorate a numerical paper. An original method may legitimately build on classical asymptotics; the required distinction is a substantive operator-family result with evidence and a useful many-query task. This review has identified where to look for that result, not demonstrated it.


<a id="part-6"></a>

# Further routes: power, control, waves, combustion, quantum systems, and astrophysics

Cutoff: 22 September 2026. These eight application routes complement the environmental and energy/materials reviews. They are screening results, not demonstrations that an entire field lacks novelty. Primary-source abstracts, publisher excerpts, selected methods, and repositories were inspected; access depth is recorded in `sources_root.json`. No published performance result was reproduced. The recommendation concerns this user's five-month, public-data, physics-informed DeepONet project.

## 1. Power-system dynamics and stability

A natural operator takes an input voltage/current trajectory, disturbance history, component parameters and initial state, and returns machine trajectories. That formulation is already explicit in [Karampinis et al., November 2025](https://arxiv.org/abs/2511.05216); [PowerDeepONet](https://github.com/radiakos/PowerDeepONet) provides public implementation and configuration files. [September 2026 time-domain PI-DeepONet](https://doi.org/10.1016/j.egyai.2026.100838) also incorporates swing-equation physics and post-fault coupled simulation. Its data are described as available on request, which is weaker than a verified downloadable benchmark.

An interesting endpoint would be a correct stability-boundary or control decision after a disturbance, rather than trajectory MSE. But near-critical event prediction, component composability and differentiable simulation each require their own method advance. Changing network topology cannot be claimed from new operating points on one grid. Split whole grid/component configurations, fault mechanisms and control-waveform families; group all windows from one disturbance. Strong competitors are optimized DAE integration, reduced physical component models, continuation/stability analysis and the published PI-DeepONet. A small swing model may be too cheap for training to amortize at all.

**Decision:** defer a generic grid PIDON. It could become a consequential validation domain for a separately established event-response method. Published CPU-solver/GPU-batch timings do not by themselves establish a fair end-to-end advantage.

## 2. Hamilton–Jacobi reachability and autonomous control

The functional input could be a target/obstacle field or running-cost function; the trunk queries state and time to return a reachability value. [HJRNO, 2025](https://arxiv.org/abs/2504.19989) already learns reachability across obstacle and dynamics configurations. [A March 2026 preprint](https://arxiv.org/abs/2603.17022) claims learned under-approximations of safe sets and contingency-aware planning. Its guarantee was screened at abstract level, not independently proved here, and its described robot deployment is in Webots simulation.

A PIDON-specific numerical method preserving viscosity-solution ordering or producing useful certified sets might still be research, but “physics-informed safety operator” and “fast reachability across obstacles” are insufficient novelty claims. Compare monotone HJ solvers, zonotopes/interval or polynomial reachability where applicable, control barrier methods and existing neural reachability. Hold out whole obstacle grammars and dynamics families, not sampled points from the same map. A small average value error does not imply set inclusion or safe control. Certification cost and conservatism must count toward runtime and task success.

**Decision:** defer. This project would need a precise new monotonicity/certification mechanism, and neural verification expertise competes with the PDE-learning work for the available months. No such construction was established in this review.

## 3. Electromagnetics, photonics and resonant design

[An iScience 2026 PI-DeepONet](https://pmc.ncbi.nlm.nih.gov/articles/PMC12964304/) already treats two-dimensional time-domain wave propagation with variable media and sources. Its particular wave formulation should not be promoted to a universal full-Maxwell solver. The methods appendix adds a May 2026 geometry-conditioned Helmholtz PIDON. Straightforward source-to-field, geometry-to-field, Fourier-feature and physics-residual proposals therefore have direct precedents.

More useful endpoints include inverse-design ranking, resonance location/width and correct changes under geometry variation. Compare FEM/BEM, adjoint design, reduced bases and rational/Krylov response approximations. Eigenvectors can change sign or rotate inside degenerate eigenspaces, so supervised mode labels need careful definition. However, simply predicting an invariant subspace is also not an empty idea: [GMsFEM-NO, ICLR 2026](https://openreview.net/pdf/5cf511ad013fb9dae0fa7a32760c53359e302003.pdf) learns local spectral subspaces with projector-aware regularization in multiscale PDEs. Its setting differs from open resonators, but that difference alone does not create a new learning principle.

**Decision:** retain resonance/shape sensitivity as a possible later transfer problem, not an independently justified flagship. Near a true resonance pole, an unconditional uniform field-error promise is generally ill-posed without loss, spectral separation or a specified norm. A photonic-crystal POD–DeepONet search hit with a January 2027 issue date was excluded because earlier public availability was not verified.

## 4. Boundary maps and inverse imaging

Maps from boundary excitation functions to response functions fit DeepONet particularly well. Yet [June 2026 principal-part decomposition](https://arxiv.org/abs/2606.25952) already separates an analytic leading boundary operator from a learned geometry-dependent correction and preserves linearity in boundary data. [May 2026 DeepONet inversion of the Neumann-to-Dirichlet map](https://doi.org/10.1007/s10915-026-03300-0) also occupies a direct inverse formulation.

This is relevant to acoustic, electrical and transport interfaces. A new method would need a property such as an appropriate uniform boundary-trace error or stability result for a genuinely harder family, not merely “analytic physics plus learned residual.” Ill-posedness of the inverse map remains separate from forward surrogate accuracy. Compare boundary-element response matrices, low-rank/rational compression, classical regularized inversion and a simple linear-in-excitation model. At fixed geometry/coefficient, caching a response matrix may eliminate the supposed neural advantage. Hold out entire coefficient/geometry families and excitation bases; repeated excitations of one object are not independent objects.

**Decision:** use this as an explicit prior-art challenge to the proposed kinetic boundary PIDON. The kinetic singular limit and varying collision laws make a different mathematical question, but the architecture slogan is already known.

## 5. Combustion chemistry and turbulent closure

[PINN–DeepONet extraction of turbulent combustion closure](https://doi.org/10.1016/j.cma.2024.117163), [DeepONet chemistry acceleration](https://doi.org/10.1016/j.fuel.2024.131212), and [physics-informed radiative heat-transfer operators](https://www.sciencedirect.com/science/article/pii/S1540748924000920) all appeared in 2024. Moving coordinates/feature alignment also have [flexDeepONet precedent](https://arxiv.org/abs/2204.12670). New fuel, new flame configuration or a new loss weight alone does not establish the desired methodological contribution.

Legitimate functional inputs include mixture fields, inlet histories, radiation coefficients and turbulent-state profiles. Important endpoints are ignition/extinction decisions, species yield, energy release and stable use inside a reacting-flow solver. Compare stiff adaptive chemistry integrators, mechanism reduction/tabulation and established flamelet or reduced-chemistry models. A closure fitted to one filtering/discretization procedure may change when the solver changes. Hold out mechanism/fuel families, flame regimes and complete trajectories, and verify conserved elemental totals and physical species constraints. Public simulations can test a numerical method; they do not independently validate new reaction kinetics.

**Decision:** defer broad chemistry/closure PIDON. Stiff limits and event-sensitive response remain potential shared-method settings, but the present review did not establish a combustion-specific learning gap.

## 6. Compressible aerodynamics and shock design

[May 2026 shock-centered micro-nozzle operators](https://arxiv.org/abs/2605.12723) already combine shock registration, low-rank structure and a DeepONet variant. [May 2026 Bayesian inverse design in CFD](https://arxiv.org/abs/2605.26059) uses DeepONet for nozzle inference. The methods audit additionally establishes moving-discontinuity architectures and classical generalized shock derivatives. Thus “shock-aware inverse design with PIDON” is not an adequate project title or novelty statement.

The remaining question is narrower: whether the learned *response to a control or geometry change* remains correct across generic shock interactions, and whether that response improves solver-verified design. This is the first shortlisted methodological thesis in the main review. It should initially use simple, independently converged conservation-law references, then a meaningful compressible-flow or hydraulic system. Compare finite-volume/Riemann solvers, shock-aware tangent/adjoint methods, transported reduced models, and correctly differentiated Cut-DeepONet. For geometry datasets, split base airfoil/nozzle constructions before shape perturbations or remeshing; a new mesh is not a new physical family.

**Decision:** conditional validation domain for the shock-response thesis. The independent value must survive a direct combination of published ingredients. A flow-field speedup without better design decisions does not satisfy the intended contribution.

## 7. Quantum dynamics and control

Two different meanings of “quantum DeepONet” must be separated. [Quantum DeepONet, Quantum 2025](https://quantum-journal.org/papers/q-2025-06-04-1761/) studies quantum computing for operator-network inference, with [public code](https://github.com/lu-group/quantum-deeponet). Four H100s are not quantum hardware, and simulated circuits do not establish end-to-end quantum advantage. By contrast, a classical PIDON can learn quantum physical dynamics on ordinary GPUs.

That second route is also active: [NOQS, March 2026](https://arxiv.org/abs/2603.25066) learns driven many-body evolution with self-supervised physics, while [August 2026 FNO quantum-control design](https://arxiv.org/abs/2608.03702) studies molecular pulse planning. [A 2024 physics-informed universal propagator](https://arxiv.org/abs/2402.02788) already treats dissipative quantum dynamics. A DeepONet replacement is not a new capability.

A legitimate branch would consume a driving protocol, potential/coupling function and initial-state representation; the trunk queries time or configuration. Norm/unitarity constraints alone are familiar, and an operator cannot evade exponential generic state complexity just because it is neural. Compare matrix-exponential/Krylov propagation, tensor networks where applicable, reduced control models and classical optimal control. Hold out pulse grammar and Hamiltonian families, not pieces of one waveform. Population prediction can hide lost phase information, so a later interference/control task must test what the state representation preserves.

**Decision:** defer generic quantum PIDON. A carefully derived response-preserving compression might matter, but the plasma echo candidate currently offers a simpler classical setting to falsify the information-loss mechanism without invoking a quantum-computing claim.

## 8. Astrophysical spectra and gravitational physics

[April 2026 physics-informed parameter-dependent spectral learning](https://arxiv.org/abs/2604.23625) already applies a branch/trunk-style network to Kerr black-hole quasinormal modes. “PIDON for black-hole spectra” is therefore directly occupied. A parameter-to-spectrum regression with only a few scalar parameters also needs justification against fast classical solvers and interpolation before being presented as a compelling operator-learning problem.

Possible consequential tasks include repeated inference or accurate mode response near degeneracy, but detector data introduce noise, waveform-model discrepancy and population selection beyond spectral approximation. Compare the established spectral/continued-fraction solver, interpolation and reduced waveform representations. Hold out parameter regions and physical model families as appropriate; noise realizations of one source are not independent sources. None of these comparisons was run here.

**Decision:** defer. The prestige of the physical setting is not evidence of a larger methodological gap. A focused numerical contribution could be legitimate, but this search did not establish a stronger exact PIDON thesis than the shortlisted shock and kinetic-response questions.

## Cross-cutting implication

Existing classical ingredients do **not** make all further research incremental. A new operator-family construction with a nontrivial approximation/stability result and a useful computational consequence can be original while building on known physics. The relevant comparison is the strongest practicable combination of prior methods. Conversely, finding no identical title does not establish an open problem. The main review ranks precise hypotheses under that standard rather than treating any of these fields as exhausted.


<a id="part-7"></a>

# PIDON methodology collision audit — 22 September 2026

Scope: nonbiological directions that retain a branch encoding an input function and a trunk queried in space/time, trained on a family of physically constrained solution maps. Four H100s, Wang/Lu mentorship, no private data or laboratory, February 2027. This is a literature and mathematical feasibility audit, not evidence of a new method. The old unsuccessful certified-bound prototype is not a candidate here.

**Finding:** most attractive generic proposals already have direct DeepONet precedents. The narrowest potentially worthwhile question found is whether a physics-informed branch–trunk operator can learn *physically correct changes in integral outputs across interacting shocks*, with consistent sensitivities under mesh refinement. Neither moving-shock architectures, derivative supervision, nor shock-interaction calculus is new. A project must beat their direct combination. No second methodological proposal currently has a better established novelty case.

## Collision matrix

The “remaining target” column states a possible unmet capability, not a literature-established open problem. Classical baseline names indicate what must be implemented or independently validated, not that their code was executed in this review.

| Bottleneck and consequential setting | Closest primary prior art | Proposal already ruled out | Possible remaining target; principal obstacle | Minimum classical and ML comparators |
|---|---|---|---|---|
| **1. Moving shocks and entropy solutions:** hydraulic bores, transport fronts, compressible flow | Shift-DeepONet gives nonlinear reconstruction and approximation separation (M01); φ-DeepONet gives interface-aware physics training (M02); **Cut-DeepONet predicts input-dependent discontinuity locations** (M03); flux-function PIDON already treats Buckley–Leverett families (M04). | “Make DeepONet shock-aware,” introduce shifted coordinates, a front-location head, a weak conservation loss, or learn arbitrary flux inputs. | Gradient consistency for integral outputs after generic shock interactions. Main obstacle: output accuracy does not imply derivative accuracy, but simply differentiating a good moving-interface model can already fix the issue. | Entropy-consistent finite volume/WENO; front tracking; generalized tangent/adjoint solver; Shift/Cut-DeepONet, DE-DeepONet and SC-DeepONet. |
| **2. Free boundaries and topology:** solidification, liquid infiltration, melting storage | FBNO learns geometry–field coupling with a diffeomorphic conjugate representation and physics losses (M05); moving-boundary Bayesian inversion with DeepONet already exists (M06). | Joint interface/field prediction; map to a reference domain; add Stefan conditions; use a surrogate for boundary inversion. | Topology changes beyond a fixed diffeomorphism, while maintaining phase volumes and correct shape derivatives. No sufficiently specific new mechanism found. Level-set/enthalpy solvers already change topology, and learned level sets alone are a representation choice. | Enthalpy finite volume/FEM, level-set and phase-field solvers with convergence checks; FBNO and Cut-DeepONet where applicable. |
| **3. Bifurcation and multistability:** buckling, thermal runaway, nonlinear resonators | Nature Machine Intelligence 2026 local-operator/Krylov system analysis already addresses equilibria, stability, and bifurcations, explicitly diagnoses misleading DeepONet spectra/branches (M07); Deflation-PINNs combines PINN/DeepONet with finitely many distinct solution branches (M08). | Train separate branches, add branch labels, use deflation, learn a time-stepper and run continuation, or claim multistable prediction itself new. | Uniformly reliable branch discovery/selection near degeneracies for function-valued inputs. The solution is set-valued without branch-selection history; no network can repair an undefined target. Proving completeness is much harder than plotting familiar branches. | Pseudo-arclength continuation, deflated Newton, Arnoldi/eigensolvers; local RandONet/Krylov, Deflation-PINNs, derivative-informed DeepONet. |
| **4. Nonsmooth contact/plasticity/history:** multiscale materials and cyclic structural response | Recurrent neural operators already learn internal variables with resolution independence and deploy inside FE simulations (M09); S-DeepONet predicts vector time histories (M10); a 2026 PIDON formability method encodes microstructure and multipath loading (M11); September 2026 causal material-operator preprint predicts entire loading paths (M12); RIFNO already targets rate-independent magnetic hysteresis (M13). | Add history/RNN/attention, latent internal states, thermodynamic penalties, or claim sampling-rate robustness new. | Exact complementarity, dissipation and causality together with useful semismooth tangents under arbitrary loading paths. But return mapping and generalized-standard-material models are strong, inexpensive baselines. A new name for their neural approximation is insufficient. | Return mapping with consistent algorithmic tangent, generalized standard materials, Preisach/Prandtl–Ishlinskii where appropriate; RNO, S-DeepONet, causal FNO and RIFNO. |
| **5. High-frequency waves/resonance:** acoustic/material inverse design | Geometry-to-scattered-field physics-informed DeepONet for nonparametric Helmholtz domains appears in May 2026 (M14); Fourier-DeepONet/enriched and frequency-feature approaches have extensive precedents; exact application collision review is in the root's companion work. | Fourier features, separate phase/amplitude, frequency conditioning, or geometry SDF in branch network. | Structure and derivatives near resonance multiplicity/pole motion rather than uniform field MSE. Radiation conditions, loss and resonance crossings make the resolvent ill-conditioned; a finite-rank interpolator cannot promise uniform accuracy near true poles. | FEM/BEM, rational Krylov/vector fitting, adjoint shape optimization; Helmholtz PIDON, appropriate rational/pole-based learned surrogates. |
| **6. Conservation and mixed constraints:** incompressible flow, electromagnetism, coupled transport | DeepONet GENERIC correction appeared in 2023 (M15); 2026 GENERIC-FNO explicitly includes DeepONet experiments and exact learned continuous-time degeneracy structure (M16); PG-VarMiON learns optimal Petrov–Galerkin structure with error analysis (M17); a Delft thesis already learns optimal tests with DeepONet (M18). | Add energy/mass penalties, project outputs, use potentials, learn test functions, or claim all mixed-physics constraints newly enabled. | A provably stable branch–trunk discretization for a *specified* saddle-point family with varying topology/parameter degeneracy. Need inf-sup constants and compatible boundary spaces, not only low divergence error. No new construction established here. | Compatible/mixed FEM, divergence-conforming methods, block preconditioners/DPG; PG-VarMiON, hard-constraint or projected neural operators. |
| **7. Stiff kinetic limits:** plasma, semiconductor transport, rarefied thermal design | APCON physics-informed DeepONets target the diffusion limit (M19); AP-MIONet handles high-field kinetic limits without explicit local equilibrium (M20); **August 2026 AP-adjoint UGKS** targets consistent cross-Knudsen sensitivities classically (M21). | Micro–macro decomposition, add limit residual, exact mass conservation, or “one operator across Knudsen numbers.” | A *uniformly dual-consistent* PIDON whose input-to-observable derivative tends to the limiting derivative, including initial/inflow layers. This is a conditional secondary question, not a selected project: standard AP architecture plus derivative matching may suffice, and classical AP adjoints are direct competition. | AP micro–macro/IMEX and UGKS plus AP adjoint; APCON/AP-MIONet plus derivative supervision. |
| **8. Inverse design sensitivities:** every domain above | DE-DeepONet explicitly matches solution-to-parameter derivatives (M22); SCNO 2026 includes SC-DeepONet, sampled solver Jacobians, inverse optimization and tsunami inversion (M23). Classical shock calculus M24–M27 is essential. | “Train a tangent/adjoint operator,” add a Sobolev/sensitivity loss, optimize through DeepONet, improve inverse stability, or introduce tsunami source inversion. | A new response representation/training principle for derivatives that are measures, or otherwise not representable by the usual pointwise Jacobian target. Must prove that this mathematical mismatch matters for an actual downstream decision and survives strongest direct-combination baselines. | Classical tangent/adjoint or derivative-free optimizer at matched total cost; DE-DeepONet, SC-DeepONet, differentiated Cut-DeepONet and their physics-informed combinations. |

## Exact shock-sensitivity collision audit

Do not justify this project by asserting that universal approximation excludes every discontinuous output. [DeepONet error theory from 2022](https://doi.org/10.1093/imatrm/tnac001) already treats scalar entropy-solution maps in L1, with local-average input encoders. A field can be discontinuous in space while its solution operator remains Lipschitz in an appropriate function norm. The issue here is representation efficiency and the topology of differentiation, not universal impossibility. M29.

[Shift-DeepONet, ICLR 2023](https://arxiv.org/abs/2210.01074) establishes that fixed linear reconstruction has unfavorable approximation behavior for moving discontinuities and introduces input-dependent shifting/scaling. Thus “DeepONet fails because it cannot move a shock efficiently” is an established premise, not a new observation. It also means retaining PIDON need not mean insisting on a fixed smooth trunk basis. M01.

[φ-DeepONet, April 2026 preprint](https://arxiv.org/html/2604.08076v1) uses discontinuous domain/interface embeddings, multiple branches, and physics/interface losses. Its interface setting differs from unknown evolving conservation-law shocks. [Cut-DeepONet, May 2026 preprint](https://arxiv.org/html/2605.19823v1) closes much of that distinction: a Cutting Net predicts input-dependent discontinuity locations and a lifted operator predicts smooth pieces. Its inspected experiments include a two-parameter single-shock Burgers family, linear advection, and cardiac sharp transitions. The paper does not establish shock-interaction sensitivities. But automatic differentiation of *piecewise integrals with learned moving limits*, rather than of a hard pointwise region selector, already supplies the missing front-displacement term. This is the simplest killer baseline. M02–M03.

[DE-DeepONet](https://arxiv.org/abs/2402.19242) supervises parameter derivatives with reduced input dimension. [SCNO, September 2026 preprint](https://arxiv.org/html/2608.29888v1) goes further in breadth: sampled Jacobian supervision across FNO/WNO/DeepONet, spatial input fields, inverse reconstruction and a nonlinear shallow-water tsunami application. Full HTML searches found no “shock” or “Burgers” discussion, but absence of those words is not proof its discretized sensitivities fail. It must be reproduced on the chosen nonsmooth regime. M22–M23.

[Herty et al., JCP 2021](https://arxiv.org/abs/2007.05330) already fixes black-box AD at shocks using shock-location evolution, modified shock tangents and AD, with Burgers and Euler examples. [Hüser's 2022 dissertation](https://publications.rwth-aachen.de/record/848707/files/848707.pdf) develops discrete generalized tangent/adjoint sensitivities; a [public Julia implementation](https://github.com/STCE-at-RWTH/DiscreteGeneralizedSensitivities.jl) demonstrates Burgers. [Herty and Zhou's 2024 preprint](https://arxiv.org/html/2412.04251v1) gives conservative tangent/interface treatment but explicitly assumes no interactions between discontinuities. The limitation of that one numerical paper is not the limit of the field. M24–M26, MD01.

Most critically, [Bressan and Shen, 2007](https://www.math.ntnu.no/conservation/2006/022.pdf) already treats pairwise shock interactions, changed outgoing shock count, boundary/source controls, and generalized cotangent transport. Equation 3.12 determines the perturbed collision time/location from the incoming shifts and speeds. Their assumptions exclude structurally unstable simultaneous interactions; the article explicitly discusses nonsmooth objectives. A learned collision rule cannot be advertised as new variational calculus. M27. The 1995 Bressan–Marson work provides the foundational calculus (M28).

## One conditional PIDON thesis worth falsifying

**Question:** Can a physics-informed branch–trunk representation of an entropy solution and its generalized response give accurate, mesh-consistent derivatives of *unseen smooth integral observables* across varying, generic pairwise shock interactions, using substantially fewer expensive solves than solver-supervised sensitivity operators?

This is not an accepted novelty claim. The unknown is whether a useful training/representation principle beyond Cut-DeepONet plus classical interaction calculus is necessary and can be demonstrated.

**Formal starting class.** Begin with a one-dimensional scalar conservation law

\[
u_t+\partial_x f(u)=0,\qquad u(0,x)=a(x),
\]

with convex known flux, bounded-variation input functions and entropy admissibility. The branch takes *a function* (e.g., cell averages of piecewise-smooth initial data), not merely one amplitude; the trunk queries space and time. For a perturbation direction h, represent a generalized tangent by regular variation v and front shifts ξ_j. Away from degenerate events, with jump convention [u]=u^+−u^−,

\[
D\mathcal S_t(a)[h]=v_h(x,t)\,dx-\sum_j [u]_j\xi_{j,h}(t)\,\delta_{s_j(t)}.
\]

For linear smooth observable J_w(a)=∫w(x)u(T,x;a)dx, the correct derivative contains both terms. For nonlinear observables ∫j(u,x)dx, the interface contribution involves the jump of j, **not** an arbitrary pointwise derivative multiplied by a Dirac distribution. The weak norm and observable regularity must be specified before making any theorem claim.

**Proposed learning target, not an already derived algorithm.** Learn smooth regional solution fields and an input-conditioned event representation with a changing number of active fronts. Pair this with a generalized response operator linear in h, trained on differentiated weak conservation, differentiated Rankine–Hugoniot conditions, initial response, entropy-admissible primal solutions, and classical collision compatibility. The response must be consistent with finite differences of the *same learned forward operator*, otherwise an independent tangent head can invent useful-looking but nonintegrable gradients. Input-direction linearity and primal–response consistency are required ablations, not optional embellishments.

The exact unresolved innovation would have to be a way to learn and compose these responses across varying event sequences **without fixed shock-count templates or dense front/sensitivity labels**, with an error result controlling derivatives of a class of observables. A theorem for noninteracting fixed-count fronts does not establish the advertised capability. A distributional training norm, an event representation and an interaction rule must work together; merely packaging known pieces is not yet sufficient.

**Strong impossibility boundary.** Do not promise a conventional derivative at all shock births, simultaneous collisions, grazing events, or changes of event ordering. A legitimate first theorem restricts to structurally stable, transverse pairwise events with separation assumptions. The model may need one-sided directional responses or explicit nondifferentiability detection on transition sets. This is a mathematical property of the target, not a network defect. “Across interactions” must not silently become “uniformly across every topology change.”

**Why a PIDON rather than one PINN?** The target is repeated optimization over many inlet/initial/control functions and many output weight functions. A single-instance PINN provides neither amortization over this family nor reusable response queries. Conversely, if the final task has only one fixed input and one functional, a classical adjoint is likely preferable. Whole-trajectory input families, independent optimization starts and different cost functionals must be held out.

**Consequential computational application.** After analytic Burgers tests, move to one-dimensional shallow-water boundary-release design or hydraulic-bore interaction over independently generated bathymetry. A useful endpoint is solver-re-evaluated reduction of an integrated downstream water-level cost under a release-volume constraint. This is a computational method validation, not evidence of operational flood protection. The public Clawpack/PyClaw ecosystem supplies reference conservation-law solvers, and GeoClaw examples supply later realistic geometries (MD03). Its bundled adjoint-based AMR is only for linear/autonomous or deep-ocean-linearized settings; it is **not** a ready-made nonlinear wet/dry control-gradient reference. Do not claim otherwise (MD02). Start fully wet; dry fronts introduce an additional degeneracy that should not be bundled into the first thesis.

An alternative is transport-front control across spatially distributed porous-medium inputs, but Diab et al.'s flux-function PIDON and the root's subsurface review are direct application collisions. Merely changing from Burgers to Buckley–Leverett does not add a contribution.

**One-week falsifier, before building a named architecture.**

1. Construct analytic single-shock and two-shock merger families with independent initial functions/perturbation directions. Compute derivatives of smooth weighted integrals by piecewise analytic integration and a front-tracking reference. Check decreasing finite-difference steps and multiple evaluation grids. Exclude interaction exactly at T from the smooth target; report it separately.
2. Implement state-only Cut/shift representation and differentiate integrals with moving limits correctly. Add ordinary SC/DE derivative supervision using the same labels/budget. Compare a physics-informed version with classical jump/collision equations. This direct combination is the null hypothesis.
3. Test whole held-out initial functions, event timings and smooth observable weights. Never split space-time points or perturbed siblings from one trajectory across train/test. Include out-of-generator functions and report their degradation separately from interpolation.
4. Measure observable derivative error, wrong descent directions and actual objective reduction after re-evaluating every proposed update with the independent reference solver. Keep forward-state error, front location, entropy/conservation errors, and total offline+online cost visible.
5. **Stop if** correctly differentiated Cut-DeepONet plus ordinary sensitivity training already removes the failure at reasonable budget; if the novel part is only a loss term; if gradients depend on quadrature/grid artifacts; if gains disappear after matching front accuracy; or if the classical generalized adjoint is cheaper over the intended workload. A one-shock demonstration alone passes no significance gate.

For a provisional numerical go/no-go, freeze before training a meaningful tolerance for the application, then require a material reduction in high-quantile derivative error and solver-evaluated optimization failure at matched total cost, over multiple seeds and held-out event families. Do not invent an attractive percentage after seeing results. An approximation theorem is useful only if its assumptions and constants describe the tested interaction regime.

## Secondary question retained only as a reserve

**Uniformly dual-consistent kinetic PIDON.** For ε→0 kinetic-to-diffusion problems, seek a bound on input-to-observable derivative error independent of ε after including the relevant initial/inflow layers, and commutation of learning/differentiation with the diffusion limit. The physically important case is repeated inverse design of thermal/particle transport across collision regimes. A branch receives initial/boundary/coefficient functions; trunks query x,v,t. Training would couple primal micro–macro and tangent/adjoint compatibility.

APCON/AP-MIONet already establish the architecture-level limit idea; DE/SC already establish derivative losses; the August 2026 AP-adjoint UGKS preprint already supplies a direct classical cross-regime sensitivity method. Therefore this is not yet a distinct algorithm, and it ranks below the shock falsifier. Within one week, ask whether an existing AP operator plus straightforward derivative supervision already attains uniform derivative behavior on a 1D linear transport problem with non-well-prepared inflow. If yes, reject the methodological claim. If failure is only a missing known boundary-layer corrector, adding that corrector is probably insufficient novelty. No data-access advantage can compensate for this collision.

## Access and limits

Sources are primary author manuscripts, publisher pages, institutional records and author repositories. Full HTML was inspected for Cut-DeepONet, φ-DeepONet, SCNO and Herty–Zhou; the Bressan–Shen primary full-text PDF was searched/read. Other access levels are recorded individually in sources_methods.json. A publisher access failure is not described as a full-text review. Public repositories were inspected at README/page level, not executed. Later-2026 results whose first public date could not be placed before 22 September were excluded. This broad search cannot prove the nonexistence of an exact competing paper; the conditional ideas require mentor review and a final citation-neighborhood/code audit before commitment.


<a id="part-8"></a>

# Search protocol and evidence limits

This review is dated **22 September 2026 in America/Chicago**. Searches continued into **23 September UTC** during the same local review session. The scientific priority cutoff remains **2026-09-22**: a later search timestamp does not admit a paper first made public after the cutoff.

The user requires physics-informed DeepONet operator learning. A qualifying proposed method retains a branch that encodes an input function, a trunk evaluated at output coordinates, and physical constraints on a family of solution maps. Ordinary single-instance PINNs, generic neural operators without a substantive DeepONet method, and a simulator with an incidental neural correction do not automatically satisfy that requirement. Competing FNOs, neural closures and classical methods remain essential comparison sources.

## Scope actually covered

The application inventory contains **24 routes**:

| Review stream | Application routes |
|---|---|
| Environment and geophysics: 8 | Flood wet/dry interfaces; CO2 multiphase storage; reactive transport and mineral phases; seismic propagation/inversion; tsunami/wave reconstruction; ice/grounding lines; atmospheric subgrid/weather closure; unsaturated infiltration. |
| Energy and materials: 8 | Battery electrochemistry/degradation/charging; battery thermal runaway; electrochemical interfaces/deposition; kinetic transport/plasma closure/boundary layers; fusion transport/equilibrium/turbulence; phase change/additive manufacturing; hysteretic constitutive behavior/plasticity; fracture/defects/topology change. |
| Root synthesis: 8 | Power grids; Hamilton–Jacobi reachability; electromagnetism/photonics; boundary inverse problems; combustion; aerodynamics; quantum dynamics/control; astrophysical spectra. |

Eight **cross-cutting methodological bottlenecks** were also screened: moving shocks/entropy; free boundaries/topology; bifurcation/multistability; nonsmooth contact/plasticity/history; high-frequency waves/resonance; conservation/mixed constraints; stiff kinetic/asymptotic limits; inverse-design sensitivities/adjoints. These overlap the applications above. **This is not 32 independent scientific fields**, a systematic census of every nonbiological application, or proof that every possible research direction was exhausted.

This protocol was assembled from the actual [environment search log](evidence/search_log_environment.md), [methods search log](evidence/search_log_methods.md), and [energy/materials report](#part-5), together with the root's eight-route coverage inventory. The detailed query records in those logs are stronger provenance than a generic account of what a literature review could have searched. The energy report documents exact primary-source comparisons and access checks; its separate search log/source registry are companion artifacts as they are assembled. Root-route coverage is reported by the root synthesis, not independently reconstructed from a nonexistent query log here.

## Search process

1. **Broad domain and architecture search.** Combine `DeepONet`, `physics-informed`, `operator`, the domain, and 2025/2026 variants. Examples actually logged include shallow-water wet/dry fronts, CO2 multiphase storage, seismic/tsunami inversion, plasticity history, Helmholtz, and asymptotic-preserving kinetics.
2. **Exact collision searches.** Follow promising ideas with narrower phrases such as shock sensitivity/generalized tangents, shock interactions, event-driven/hybrid operators, optimal Petrov–Galerkin tests, rate-independent operators, mineral complementarity and phase appearance. Search exact discovered titles to verify identity, date and publication status.
3. **Classical-method attack.** Search and inspect established tools that can invalidate the claimed need for learning: hydrostatic reconstruction, conservative finite volume, front tracking/generalized adjoints, AP boundary methods, chemical-equilibrium reuse, response matrices, reduced bases, return mapping and continuation.
4. **Data and reproducibility check.** Follow author repositories and official dataset records. Record what is actually observable, what is simulated, what was downloaded or only listed, and the unit that can be treated as independent. An accessible DOI or README does not establish that the needed training variables exist.
5. **Conditional hypothesis and falsifier.** State the precise function-to-function target, closest prior-art difference, essential baselines, meaningful downstream outcome, family-level split, and a cheap result that would stop the project. A gap in a paper's experiments is not proof that its method fails there.

Primary papers, author manuscripts, publisher records, institutional theses, official software documentation and author/data repositories support the conclusions. Reviews, automated summaries, search aggregators and social posts were discovery aids; they were not treated as scientific proof or sufficient priority evidence.

## Access depth and publication status

Source registries use an `access_level` field rather than treating all citations as equally reviewed. Read it literally:

| Evidence depth | What was verified | What it does not establish |
|---|---|---|
| Bibliographic record or repository metadata | Identity, date/status, declared contents or file inventory. | Correctness of the method, presence of every needed variable, or reproducibility. |
| Abstract/publisher preview | Authors' stated target, method and reported results. | Complete assumptions, implementation details or fair comparisons. |
| Selected primary full-text passages | Specific equations, experiments, limitations or data statements relevant to the collision. | An exhaustive independent paper audit. |
| Full manuscript/HTML inspected | Detailed targeted method and limitation comparison; strongest examples include Cut-DeepONet, SCNO and classical shock-interaction calculus. | Reproduction of reported results or correctness of every proof. |
| Artifact inspection | A README, API manifest, archive listing or selected source file was inspected; the extent is stated. | Training or execution unless explicitly reported. |

Recent preprints are included as **preprints**, including 2026 work that directly narrows novelty. Their existence matters for priority even before peer review; their performance claims remain unreplicated. Conference contributions and theses are labeled separately. Where an older arXiv version was inspected but later publication status was not checked, that limitation is preserved.

Date handling uses first verified public availability, not a search engine's relative “published” label or the journal issue month alone. For example, the Delft optimal-test-function thesis is from **2021**, despite recent crawl labels. Conversely, an October/November 2026 issue item was not accepted as pre-cutoff priority evidence without verified earlier online availability. A paper with a verified pre-cutoff online date can be included even if its assigned issue is later.

## What was checked computationally

This was a literature and artifact-access audit. **No new PIDON was trained; no proposed algorithm, scientific theorem, benchmark improvement, gradient-correctness claim or speedup was established.** Some public archives were downloaded/listed and selected code read. JSON source registries were parsed and checked for schema/identifier consistency. These checks are not model validation.

Concrete environmental access checks are recorded in [environment_data_manifest.json](evidence/environment_data_manifest.json): selected Zenodo flood archives were inspected; HydroShare and SPE11/DaRUS records were inventoried; a further tsunami benchmark deposit was checked at metadata level. The materials report distinguishes public NIST protocols from pending/uninspected links, on-request plasticity data, a metadata-only large Gkeyll simulation collection, and battery records that do not necessarily contain synchronized histories. No private-data or laboratory partner was assumed.

## Leakage, validity and comparison rules

- Group complete input-function realizations, trajectories, specimens, terrains, charging cells, microstructures, forcing protocols and their derived variants by parent. Pixels, windows, remeshings, gauges and perturbations of one parent are not independent test cases.
- Separate within-generator interpolation, held-out parameter regions, new input grammars, new physical families and second-solver tests. Do not rename one as another.
- Treat numerical truth as conditional on the PDE, closure and reference resolution. Inter-solver benchmark participants are not independent physical experiments.
- Compare against strong classical methods and the closest neural method, including their straightforward combination. Include data generation, training, correction/projection and inference in amortized cost.
- Judge state accuracy alongside the scientific quantity at stake: flux, onset, front position, event response, correct design gradient or solver-re-evaluated objective. A low mean field error does not establish the downstream claim.
- Choose tolerances and stop criteria before examining candidate results. No journal or award outcome is inferred from computational resources, mentors, breadth of search or a promising hypothesis.

## Interpretation

The evidence supports **ranked falsification priorities**, not certified novelty or a completed project. Methods, environment and energy reports provide local rankings within different scopes; the main review must make the final comparison explicit. A newly found gap may disappear under an exact code comparison, a stronger classical method, or a paper outside this bounded search. Retain that uncertainty when using this review to select a thesis.


<a id="part-9"></a>

# Annotated source register

Review cutoff: 22 September 2026. See [search protocol](#part-8) for scope and limitations.

**147 selected source records; 142 distinct exact URLs.** These are not counts of independent papers read in full. A work can have separate paper, code and dataset records or occur in more than one domain. Exact-URL deduplication does not merge versions, DOI redirects, author manuscripts or companion deposits. All records are retained below so their different uses remain visible.

Publication status and inspection depth are recorded per item. Abstract/indexed-excerpt screening establishes much less than method, proof, code or data reproduction. Reported results remain the authors' claims. Source records also include public code and data resources; these are not independent scientific papers.

The machine-readable combined records are in [sources.json](sources.json). Per-domain originals and search logs are in `evidence/`.

## Power, control, waves, combustion, quantum systems, and astrophysics

### BR01. [Learning the solution operator of parametric partial differential equations with physics-informed DeepONets](https://pmc.ncbi.nlm.nih.gov/articles/PMC8480920/)

- **Year/status:** 2021; peer-reviewed; Science Advances
- **Inspected:** primary article and official code inspected
- **Use in review:** Foundational branch/trunk physics-informed operator learning; a single-instance PINN is a different target.
- **Route:** PIDON definition

### BR02. [Locally Subspace-Informed Neural Operators for Efficient Multiscale PDE Solving](https://openreview.net/pdf/5cf511ad013fb9dae0fa7a32760c53359e302003.pdf)

- **Year/status:** 2026; ICLR 2026
- **Inspected:** primary PDF abstract and methods inspected
- **Use in review:** GMsFEM-NO learns local spectral subspaces using subspace alignment/projector regularization; high-contrast diffusion and Richards settings. Generic learned subspace/projector novelty is preempted.
- **Route:** multiscale methods/waves

### BR03. [Principal-Part Decomposition for Neural Operator Learning of Dirichlet-to-Neumann Maps](https://arxiv.org/abs/2606.25952)

- **Year/status:** 2026; preprint; 24 June 2026
- **Inspected:** primary abstract
- **Use in review:** Analytic leading boundary operator plus learned geometry-dependent correction, linear in boundary data, with approximation analysis. Direct challenge to a generic analytic-plus-learned boundary proposal.
- **Route:** boundary maps

### BR04. [Neural Operators for Power Systems: A Physics-Informed Framework for Modeling Power System Components](https://arxiv.org/abs/2511.05216)

- **Year/status:** 2025; preprint; 7 November 2025; page says submitted to PSCC2026
- **Inspected:** primary abstract; indexed author-text excerpts
- **Use in review:** Physics-informed DeepONet maps initial states and time-varying inputs to power-component trajectories. Performance claims not reproduced.
- **Route:** power systems

### BR05. [PowerDeepONet](https://github.com/radiakos/PowerDeepONet)

- **Year/status:** 2025; author code repository; inspected September 2026
- **Inspected:** repository README and file inventory
- **Use in review:** Public MIT-licensed reference implementation with physical-model data generation and configuration files; not executed.
- **Route:** power systems/code

### BR06. [Time-domain simulation based on physics-informed DeepONet](https://doi.org/10.1016/j.egyai.2026.100838)

- **Year/status:** 2026; Energy and AI 25; September 2026
- **Inspected:** publisher abstract and indexed method/data excerpts
- **Use in review:** Swing-equation physics and coupled post-fault simulation already use PIDON; data described as available on request.
- **Route:** power systems

### BR07. [HJRNO: Hamilton-Jacobi Reachability with Neural Operators](https://arxiv.org/abs/2504.19989)

- **Year/status:** 2025; preprint; April 2025; revised June 2025
- **Inspected:** primary abstract
- **Use in review:** Operator learning across obstacle and dynamics configurations for backward reachable tubes; generic learned reachability is occupied.
- **Route:** control/reachability

### BR08. [Contingency-Aware Planning via Certified Neural Hamilton-Jacobi Reachability](https://arxiv.org/abs/2603.17022)

- **Year/status:** 2026; preprint; 17 March 2026
- **Inspected:** primary abstract; proof not audited
- **Use in review:** Claims conservative learned reachable sets and contingency planning using FNO; demonstration described in Webots. A relevant certification prior, not an independently verified guarantee.
- **Route:** control/reachability

### BR09. [Physic-informed deep operator networks for modeling 2D time-domain electromagnetic wave propagation in various media](https://pmc.ncbi.nlm.nih.gov/articles/PMC12964304/)

- **Year/status:** 2026; iScience 29; March 2026; 115076
- **Inspected:** primary abstract and indexed equations/method excerpts
- **Use in review:** Variable-source/media wave prediction with PI-DeepONet already exists; do not infer universal full-Maxwell capability from its reduced formulation.
- **Route:** waves/electromagnetics

### BR10. [DeepONet for Inverting the Neumann-to-Dirichlet Operator in Electrical Impedance Tomography](https://doi.org/10.1007/s10915-026-03300-0)

- **Year/status:** 2026; Journal of Scientific Computing; May 2026
- **Inspected:** publisher abstract
- **Use in review:** Boundary-response-operator inversion already formulated with DeepONet; inverse ambiguity still requires separate analysis.
- **Route:** boundary inverse problems

### BR11. [A PINN-DeepONet framework for extracting turbulent combustion closure from multiscalar measurements](https://doi.org/10.1016/j.cma.2024.117163)

- **Year/status:** 2024; Computer Methods in Applied Mechanics and Engineering; 117163
- **Inspected:** publisher abstract and indexed method excerpts
- **Use in review:** Physics-informed operator closure extraction from partial multiscalar measurements has direct precedent.
- **Route:** combustion

### BR12. [Combustion chemistry acceleration with DeepONets](https://doi.org/10.1016/j.fuel.2024.131212)

- **Year/status:** 2024; Fuel; 131212
- **Inspected:** publisher abstract
- **Use in review:** React/LSReact DeepONet chemistry acceleration already exists; generic chemistry surrogate is not a new thesis.
- **Route:** combustion

### BR13. [Surrogate modeling for radiative heat transfer using physics-informed deep neural operator networks](https://www.sciencedirect.com/science/article/pii/S1540748924000920)

- **Year/status:** 2024; Proceedings of the Combustion Institute
- **Inspected:** publisher abstract/indexed excerpts
- **Use in review:** Physics-trained mapping of radiative coefficients to intensity already exists; direct prior for kinetic/radiative PIDON proposals.
- **Route:** radiative transport

### BR14. [flexDeepONet: learning low-dimensional physics-based representations of complex dynamics](https://arxiv.org/abs/2204.12670)

- **Year/status:** 2022; arXiv preprint version; later status not independently established here
- **Inspected:** primary abstract/indexed author excerpts
- **Use in review:** Input-dependent transformed representations precede generic moving-frame/feature alignment proposals.
- **Route:** combustion/representation

### BR15. [Shock-Centered Low-Rank Structure and Neural-Operator Representation of Rarefied Micro-Nozzle Flows](https://arxiv.org/abs/2605.12723)

- **Year/status:** 2026; preprint; May 2026
- **Inspected:** primary abstract
- **Use in review:** Shock registration, scaling, POD and shock-aligned DeepONet already proposed; does not establish generalized interaction sensitivities.
- **Route:** aerodynamics/shocks

### BR16. [Accelerating Bayesian inverse design in computational fluid dynamics](https://arxiv.org/abs/2605.26059)

- **Year/status:** 2026; preprint; May 2026
- **Inspected:** primary abstract
- **Use in review:** DeepONet-enabled nozzle inverse design with posterior sampling is an existing application; reported accuracy not reproduced.
- **Route:** aerodynamics/inverse design

### BR17. [Quantum DeepONet: Neural operators accelerated by quantum computing](https://quantum-journal.org/papers/q-2025-06-04-1761/)

- **Year/status:** 2025; Quantum 9, 1761; 4 June 2025
- **Inspected:** publisher abstract and author repository
- **Use in review:** Quantum-computing implementation of operator inference is different from classical learning of quantum dynamics; no hardware advantage was assessed here.
- **Route:** quantum computing

### BR18. [Quantum DeepONet official implementation](https://github.com/lu-group/quantum-deeponet)

- **Year/status:** 2025; author code repository; inspected September 2026
- **Inspected:** README and file inventory
- **Use in review:** Public Qiskit/DeepXDE implementation includes standard PDE tasks; simulation is not experimental quantum acceleration.
- **Route:** quantum computing/code

### BR19. [Neural Operator Quantum State](https://arxiv.org/abs/2603.25066)

- **Year/status:** 2026; preprint; March 2026
- **Inspected:** primary abstract
- **Use in review:** Self-supervised operator learning of driven many-body dynamics and unseen driving protocols; generic drive-function-to-state proposal already active.
- **Route:** quantum dynamics

### BR20. [Inverse Design of Quantum Control Sequences with Fourier Neural Operators](https://arxiv.org/abs/2608.03702)

- **Year/status:** 2026; preprint; August 2026
- **Inspected:** primary abstract
- **Use in review:** Molecular population dynamics and pulse-sequence design with FNO already investigated. Numerical claims not reproduced; replacing FNO with DeepONet is not itself novelty.
- **Route:** quantum control

### BR21. [Artificial-intelligence-based surrogate solution of dissipative quantum dynamics: physics-informed universal propagator](https://arxiv.org/abs/2402.02788)

- **Year/status:** 2024; arXiv primary manuscript; journal metadata not rechecked
- **Inspected:** primary abstract
- **Use in review:** Physics-informed Fourier-operator propagator precedes generic learned dissipative quantum evolution.
- **Route:** quantum dynamics

### BR22. [Physics informed operator learning of parameter dependent spectra](https://arxiv.org/abs/2604.23625)

- **Year/status:** 2026; preprint; 26 April 2026
- **Inspected:** primary abstract
- **Use in review:** DeepOPiraKAN learns parameter-dependent spectra with Kerr quasinormal modes; generic PIDON black-hole spectroscopy is occupied.
- **Route:** astrophysical spectra

### BR23. [Deflation-PINNs: Physics-Informed Neural Networks for Multiple Solutions of Nonlinear PDEs](https://arxiv.org/abs/2603.27936)

- **Year/status:** 2026; preprint; March 2026
- **Inspected:** primary abstract and indexed author-text excerpts
- **Use in review:** Deflation with multiple learned branches precedes generic multi-solution PINN/DeepONet proposals; finite branch conditioning is not arbitrary functional-input learning.
- **Route:** bifurcation/methods

## Environmental and geophysical systems

### ENV01. [Real-time flood forecasting using physics-informed deep operator network for solving the shallow water equations](https://doi.org/10.1080/19942060.2026.2685992)

- **Year/status:** 2026; peer-reviewed; Engineering Applications of Computational Fluid Mechanics
- **Inspected:** Full primary publisher text inspected; two small code/data ZIPs inspected
- **Use in review:** Already PI-DeepONet for 1D/2D rainfall, bathymetry and wet/dry flows; five cases and public code/data.
- **Route:** flood wet/dry

### ENV02. [Physics-Informed Deep Operator Learning for Computational Hydraulics Modeling](https://arxiv.org/abs/2601.08086)

- **Year/status:** 2026; preprint; January13 2026; journal version unverified
- **Inspected:** Primary abstract inspected; linked public repository independently verified
- **Use in review:** Steady Sacramento River surrogate already compares physics-informed and supervised DeepONet and studies OOD behavior.
- **Route:** flood wet/dry

### ENV03. [Learning 2D Shallow Water Equations With Physics-Informed Neural Operator Networks](https://doi.org/10.1029/2025WR042156)

- **Year/status:** 2026; peer-reviewed; Water Resources Research; August11 2026
- **Inspected:** Primary publisher text passages inspected; date corroborated with Crossref
- **Use in review:** Already addresses variable bed topography and wet/dry behavior; smooth AD residual statements do not prove correct entropy or dry-limit behavior.
- **Route:** flood wet/dry

### ENV04. [HydroNet_for_Physics_Informed_DeepONet](https://www.hydroshare.org/resource/04c9b3550747418fab242c59a302f652/)

- **Year/status:** 2026; public author code/data deposit; January13 2026
- **Inspected:** HydroShare files API returned200; archive not downloaded
- **Use in review:** One HydroNet.zip file,1446326126bytes; independent terrain counts not decoded.
- **Route:** flood wet/dry

### ENV05. [Dataset and Code for Real-time flood forecasting using Physics-Informed DeepONet for Solving the Shallow Water Equations](https://zenodo.org/records/18081767)

- **Year/status:** 2025; public author dataset; December29 2025
- **Inspected:** ZenodoAPI manifest fetched; Case1/Case2 ZIP and Python inspected; larger cases not downloaded
- **Use in review:** Five case archives; Case1/2 are steady1D code/data, not independent real floods.
- **Route:** flood wet/dry

### ENV06. [A Fast and Stable Well-Balanced Scheme with Hydrostatic Reconstruction for Shallow Water Flows](https://publications.imp.fu-berlin.de/478/1/file_2004_siam.pdf)

- **Year/status:** 2004; peer-reviewed; SIAM Journal on Scientific Computing25:2050–2065
- **Inspected:** Primary author PDF abstract inspected
- **Use in review:** Classical hydrostatic reconstruction already combines nonnegative height, lake-at-rest preservation and semidiscrete entropy inequality under conditions.
- **Route:** flood classical baseline

### ENV07. [SWASHES: Shallow Water Analytic Solutions for Hydraulic and Environmental Studies](https://www.idpoisson.fr/en/swashes/)

- **Year/status:** 2013; peer-reviewed compilation; public reference library
- **Inspected:** Author-maintained primary project page and primary preprint abstract inspected
- **Use in review:** Analytic wet/dry, steady, transient, rainfall, friction and shock cases supply solver-independent tests.
- **Route:** flood public reference

### ENV08. [HypNO: A Graph-Based Neural Operator with Physics-Informed Message Passing for Hyperbolic Conservation Laws](https://arxiv.org/abs/2607.20541)

- **Year/status:** 2026; preprint; July10 2026
- **Inspected:** Primary abstract inspected
- **Use in review:** Space-time finite-volume graph with upwinding and entropy admissibility preempts generic physics-informed learned-flux claims.
- **Route:** flood method prior

### ENV09. [Data-Driven Adaptive Gradient Recovery for Unstructured Finite Volume Computations](https://arxiv.org/abs/2507.16571)

- **Year/status:** 2025; preprint; journal version unverified
- **Inspected:** Primary abstract inspected
- **Use in review:** Modified DeepONet learns geometry-aware unstructured gradient recovery with entropy and TVD regularization.
- **Route:** flood method prior

### ENV10. [wPINNs: Weak Physics Informed Neural Networks for Approximating Entropy Solutions of Hyperbolic Conservation Laws](https://doi.org/10.1137/22M1522504)

- **Year/status:** 2024; peer-reviewed; SIAM Journal on Numerical Analysis
- **Inspected:** Primary publisher metadata and abstract inspected
- **Use in review:** Weak/entropy formulations and theoretical analysis are established; replacing strong residual by weak residual is not a new principle.
- **Route:** flood method prior

### ENV11. [Nonlinear Reconstruction for Operator Learning of PDEs with Discontinuities](https://openreview.net/pdf?id=CrfhZAsJDsZ)

- **Year/status:** 2023; peer-reviewed; ICLR2023; original arXiv2022
- **Inspected:** Primary abstract and conference PDF metadata inspected
- **Use in review:** Proves linear reconstruction limitations and introduces shift-DeepONet; moving fronts and nonlinear reconstruction already have precise prior art.
- **Route:** flood method prior

### ENV12. [Physically Anchored Multi-Resolution Neural Operator Framework for Flood Inundation Prediction](https://egusphere.copernicus.org/preprints/2026/egusphere-2026-1982/)

- **Year/status:** 2026; EGUsphere preprint; May12 2026
- **Inspected:** Primary landing page and PDF appendix inspected
- **Use in review:** Already uses coarse/fine cell averaging and hydrostatic depth reconstruction; those operations alone cannot establish novelty.
- **Route:** flood method prior

### ENV13. [U-DeepONet: U-Net enhanced deep operator network for geologic carbon sequestration](https://doi.org/10.1038/s41598-024-72393-0)

- **Year/status:** 2024; peer-reviewed; Scientific Reports
- **Inspected:** Primary full article inspected
- **Use in review:** Already improves saturation/pressure prediction using5500 synthetic radial-reservoir realizations; code upon request, dataset public.
- **Route:** CO2 multiphase

### ENV14. [Hybrid DeepONet surrogates for multiphase flow in porous media](https://doi.org/10.1016/j.jcp.2026.114981)

- **Year/status:** 2026; peer-reviewed; Journal of Computational Physics561:114981; September15 2026
- **Inspected:** Primary publisher abstract inspected; date corroborated via Crossref
- **Use in review:** Already combines DeepONet/FNO/MLP/KAN for3D multiphase flow and SPE10; generic architecture hybridization is saturated.
- **Route:** CO2 multiphase

### ENV15. [Benchmarking CO2 storage simulations: Results from the 11th Society of Petroleum Engineers Comparative Solution Project](https://doi.org/10.1016/j.ijggc.2025.104519)

- **Year/status:** 2025; peer-reviewed; International Journal of Greenhouse Gas Control; December2025
- **Inspected:** Primary publisher text inspected; Crossref publication date checked
- **Use in review:** Eighteen teams submitted valid results; common geometry across scales; no benchmark truth enabling correctness ranking.
- **Route:** CO2 multiphase

### ENV16. [SPE11 full simulation results dataset](https://doi.org/10.18419/DARUS-4750)

- **Year/status:** 2025; public dataset; DaRUS
- **Inspected:** DaRUSAPI returned200; complete file manifest inspected; archives not downloaded
- **Use in review:** 77archives,28229298449bytes. Archive count is not independent geology count or experimental truth.
- **Route:** CO2 public reference

### ENV17. [The FluidFlower International Benchmark Study: Process, Modeling Results, and Comparison to Experimental Data](https://arxiv.org/abs/2302.10986)

- **Year/status:** 2023; primary preprint inspected; later journal status not independently verified in this pass
- **Inspected:** Primary abstract and author benchmark project description inspected
- **Use in review:** Nine simulation groups predicted repeated physical CO2 injection experiments; not a diverse field-reservoir training population.
- **Route:** CO2 experimental validation

### ENV18. [Porous-DeepONet: Learning the Solution Operators of Parametric Reactive Transport Equations in Porous Media](https://doi.org/10.1016/j.eng.2024.07.002)

- **Year/status:** 2024; peer-reviewed; Engineering39:94–103
- **Inspected:** Primary publisher abstract and primaryPDF inspected
- **Use in review:** CNN-enhanced DeepONet for porous structures and reactive transport already exists.
- **Route:** reactive transport

### ENV19. [PRT-DeepONet: Geometry-aware neural operator for efficient prediction of pore-scale concentration fields](https://doi.org/10.1016/j.cageo.2025.106098)

- **Year/status:** 2026; peer-reviewed; Computers & Geosciences208:106098
- **Inspected:** Primary abstract inspected; authorGitHubREADME inspected
- **Use in review:** Geodesic geometry-aware branches/trunk cover sorption and Monod kinetics across Peclet/Damkohler conditions; public example models exist.
- **Route:** reactive transport

### ENV20. [Capturing the diffusive behavior of the multiscale linear transport equations by Asymptotic-Preserving Convolutional DeepONets](https://doi.org/10.1016/j.cma.2023.116531)

- **Year/status:** 2024; peer-reviewed; Computer Methods in Applied Mechanics and Engineering
- **Inspected:** Primary publisher abstract inspected
- **Use in review:** Asymptotic-preserving losses for physics-informed DeepONet are established.
- **Route:** reactive transport method prior

### ENV21. [AP-MIONet: Asymptotic-preserving multiple-input neural operators for capturing the high-field limits of collisional kinetic equations](https://arxiv.org/abs/2407.14921)

- **Year/status:** 2024; preprint; July20 2024; journal version unverified
- **Inspected:** Primary abstract inspected
- **Use in review:** Mass-conserving AP multiple-input DeepONet without explicit local equilibrium already proposed.
- **Route:** reactive transport method prior

### ENV22. [AMORE: Adaptive Multi-Output Operator Network for Stiff Chemical Kinetics](https://arxiv.org/abs/2510.12999)

- **Year/status:** 2025; preprint; journal version unverified
- **Inspected:** Primary abstract inspected
- **Use in review:** Stiff chemical DeepONet and exact unity mass-fraction analytical mapping preempt generic stiff chemistry and normalization claims.
- **Route:** reactive transport method prior

### ENV23. [Deep solution operators for variational inequalities via proximal neural networks](https://doi.org/10.1007/s40687-022-00327-1)

- **Year/status:** 2022; peer-reviewed; Research in the Mathematical Sciences
- **Inspected:** Primary publisher text inspected
- **Use in review:** Proximal learned solution operators already handle variational inequalities/complementarity; adding an active-set layer alone is insufficient.
- **Route:** reactive transport method prior

### ENV24. [Description of Input and Examples for PHREEQC Version3](https://pubs.usgs.gov/tm/06/a43/)

- **Year/status:** 2013; USGS technical report and maintained software documentation
- **Inspected:** PrimaryUSGSmanual/index, transport and equilibrium documentation inspected
- **Use in review:** Open speciation/mineral equilibria/kinetics/1D transport reference with reproducible examples; classical solution handles phase assemblages.
- **Route:** reactive transport classical reference

### ENV25. [GlobalTomo: A global dataset for physics-ML seismic wavefield modeling and FWI](https://arxiv.org/abs/2406.18202)

- **Year/status:** 2025; NeurIPS Datasets and Benchmarks2025 per current primary arXivrecord; original2024
- **Inspected:** Primary arXivmetadata/abstract inspected; full dataset not downloaded
- **Use in review:** Large3D synthetic seismic operator and FWI benchmark already includes physics-ML methods; synthetic earth family is leakage unit.
- **Route:** seismic inverse

### ENV26. [Physics-Informed Fourier-DeepONet for a generalized eikonal solution](https://doi.org/10.1016/j.cageo.2025.106026)

- **Year/status:** 2026; peer-reviewed; Computers & Geosciences206:106026
- **Inspected:** Primary publisher abstract inspected
- **Use in review:** Eikonal physics-guided operator across seismic structures already exists; not full waveform truth.
- **Route:** seismic inverse

### ENV27. [PhysLoc-DeepONet: Physics-Constrained DeepONet for Passive Seismic Source Localization With Limited Differential Travel-Time Data](https://doi.org/10.1029/2025JH000729)

- **Year/status:** 2025; peer-reviewed; Journal of Geophysical Research: Machine Learning and Computation
- **Inspected:** Primary publisher abstract inspected
- **Use in review:** Already sparse differential travel-time localization with synthetic problems and ToC2MEmicroseismic dataset.
- **Route:** seismic inverse

### ENV28. [Spatio-temporal water wave reconstruction using physics-informed operator learning](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=6914139)

- **Year/status:** 2026; SSRNpreprint; June10 2026
- **Inspected:** Primary author abstract inspected
- **Use in review:** Wave2D-DeepONet maps single-gauge elevation history to variable-bathymetry wavefields; generic sparse-wave inverse PIDON preempted.
- **Route:** tsunami inverse

### ENV29. [NOAA Center for Tsunami Research: Benchmark Methods for Tsunami Model Validation and Verification](https://nctr.pmel.noaa.gov/benchmark/index.html)

- **Year/status:** 2007; official primary benchmark documentation with laboratory and field datasets
- **Inspected:** Primary index and Monai Valley page inspected; raw wavefiles not downloaded
- **Use in review:** Analytical/laboratory/field benchmarks and measured runup exist; laboratory Monai isone1/400 model, not many coastal events.
- **Route:** tsunami public validation

### ENV30. [Multifidelity deep operator networks for data-driven and physics-informed problems](https://doi.org/10.1016/j.jcp.2023.112462)

- **Year/status:** 2023; peer-reviewed; Journal of Computational Physics
- **Inspected:** Primary publisher abstract inspected
- **Use in review:** Already uses DeepONet for Humboldt glacier across model fidelities/resolutions; generic ice surrogate/multifidelity pitch preempted.
- **Route:** ice fracture

### ENV31. [Results of the third Marine Ice Sheet Model Intercomparison Project (MISMIP+)](https://tc.copernicus.org/articles/14/2283/2020/)

- **Year/status:** 2020; peer-reviewed; The Cryosphere14:2283–2301
- **Inspected:** Primary full article and benchmark description inspected
- **Use in review:** Marine grounding-line/buttressing perturbation benchmark compares15participating models; simulations are not15observed glaciers.
- **Route:** ice fracture

### ENV32. [ClimSim-Online: A Large Multi-Scale Dataset and Framework for Hybrid Physics-ML Climate Emulation](https://www.jmlr.org/beta/papers/v26/24-1014.html)

- **Year/status:** 2025; peer-reviewed; Journal of Machine Learning Research26
- **Inspected:** Primary abstract and authorGitHub/quickstart inspected
- **Use in review:** 5.7billion synthetic column pairs plus public online coupling workflow; billion columns are notindependent climate regimes.
- **Route:** weather closure

### ENV33. [Stable Machine-Learning Parameterization of Subgrid Processes in a Comprehensive Atmospheric Model Learned From Embedded Convection-Permitting Simulations](https://doi.org/10.1029/2024MS004618)

- **Year/status:** 2025; peer-reviewed; Journal of Advances in Modeling Earth Systems
- **Inspected:** Primary publisher passages and linked publiccode/data descriptions inspected
- **Use in review:** Already evaluates physically constrained learned convection online over multiyear climate; offline RMSE is insufficient.
- **Route:** weather closure

### ENV34. [Predicting water movement in unsaturated soil using physics-informed deep operator networks](https://doi.org/10.1016/j.advwatres.2025.105001)

- **Year/status:** 2025; peer-reviewed; Advances in Water Resources; August2025
- **Inspected:** Primary abstract inspected; publication date corroborated via Crossref
- **Use in review:** Already PIDeepONet for time-varying infiltration boundary conditions; generic Richards operator proposal preempted.
- **Route:** unsaturated hydrology

### ENV35. [Accelerating Reactive Transport Modeling: On-Demand Machine Learning Algorithm for Chemical Equilibrium Calculations](https://doi.org/10.1007/s11242-020-01412-1)

- **Year/status:** 2020; peer-reviewed; Transport in Porous Media133:161–204
- **Inspected:** Primary author full abstract inspected
- **Use in review:** Reaktoro on-demand learning already conserves mass and accelerates equilibrium with adaptive full-solver fallback; essential practical comparator.
- **Route:** reactive transport classical/ML baseline

## Energy, materials, and kinetic transport

### E01. [Inferring electrochemical performance and parameters of Li-ion batteries based on deep operator networks](https://arxiv.org/abs/2205.03508)

- **Year/status:** 2022; preprint
- **Inspected:** primary abstract
- **Use in review:** Composite battery DeepONets already map current curves to electrode/voltage response and support diffusivity inference.
- **Route:** battery

### E02. [Parametrized physics-informed deep operator networks for Design of Experiments applied to Lithium-Ion-Battery cells](https://www.sciencedirect.com/science/article/pii/S2352152X25017682)

- **Year/status:** 2025; journal article
- **Inspected:** publisher abstract and sections
- **Use in review:** Physics-informed DeepONet learns single-particle-model families and Fisher information for current-profile experiment design. DOI10.1016/j.est.2025.117055.
- **Route:** battery

### E03. [Physics-Informed DeepONet with Ensemble Pretraining and Dynamic Loss Weighting for Lithium-Ion Battery State of Health Estimation](https://ieeexplore.ieee.org/abstract/document/11657341/)

- **Year/status:** 2026; journal early access August 17
- **Inspected:** publisher abstract
- **Use in review:** State-of-health branch/trunk network with neural-ODE latent degradation and capacity regularization already exists.
- **Route:** battery

### E04. [An asymptotic derivation of a single particle model with electrolyte](https://arxiv.org/abs/1905.12553)

- **Year/status:** 2019; journal article / author preprint
- **Inspected:** primary abstract
- **Use in review:** SPMe provides an asymptotically motivated classical reduced battery competitor.
- **Route:** battery

### E05. [A Single Particle Model with Electrolyte and Side Reactions for degradation of lithium-ion batteries](https://arxiv.org/abs/2206.05078)

- **Year/status:** 2022; author preprint
- **Inspected:** primary abstract
- **Use in review:** Classical reduced electrochemistry already includes side-reaction degradation.
- **Route:** battery

### E06. [Fast and Generalizable parameter-embedded Neural Operators for Lithium-Ion Battery Simulation](https://arxiv.org/abs/2508.08087)

- **Year/status:** 2025; preprint
- **Inspected:** primary abstract
- **Use in review:** Dynamic-load parameter-embedded neural operators provide an adjacent-architecture comparator.
- **Route:** battery

### E07. [Data-driven prediction of battery cycle life before capacity degradation](https://petermattia.com/papers/Severson%2C%20Attia%20et%20al.%20-%202019%20-%20Data-driven%20prediction%20of%20battery%20cycle%20life%20before%20capacity%20degradation.pdf)

- **Year/status:** 2019; Nature Energy article
- **Inspected:** author manuscript PDF
- **Use in review:** Measured cycling under candidate charging policies; data availability links MATR. Dataset manifest not downloaded.
- **Route:** battery

### E08. [Battery Archive metadata and bulk-download FAQ](https://www.batteryarchive.org/metadata.html)

- **Year/status:** 2026; official repository pages accessed at cutoff
- **Inspected:** full official page
- **Use in review:** Metadata distinguishes constant-current and application-specific duty cycles; FAQ directs bulk download to email.
- **Route:** battery

### E09. [Physics-informed latent ensemble DeepONet with synthetic data for real-time thermal runaway prognosis of a lithium-ion battery](https://www.sciencedirect.com/science/article/abs/pii/S2590116826000330)

- **Year/status:** 2026; journal article
- **Inspected:** publisher abstract
- **Use in review:** Synthetic-data latent ensemble PI-DeepONet thermal-runaway prognosis already exists; DOI10.1016/j.etran.2026.100575.
- **Route:** thermal runaway

### E10. [Battery Failure Databank](https://nrel.sitefinity.cloud/transportation/battery-failure)

- **Year/status:** 2024; official dataset page; spreadsheet update February 2024
- **Inspected:** full official page
- **Use in review:** Hundreds of abuse tests with cell/trigger descriptions, heat partition, masses, trigger times and linked videos; dense synchronized histories not verified.
- **Route:** thermal runaway

### E11. [Predicting the heat release variability of Li-ion cells under thermal runaway with few or no calorimetry data](https://pmc.ncbi.nlm.nih.gov/articles/PMC11437010/)

- **Year/status:** 2024; Nature Communications article
- **Inspected:** full article
- **Use in review:** Existing ML predicts heat-release variability from Battery Failure Databank; not an untouched application.
- **Route:** thermal runaway

### E12. [DeepM&Mnet: Inferring the electroconvection multiphysics fields based on operator approximation by neural networks](https://www.sciencedirect.com/science/article/abs/pii/S0021999121001911)

- **Year/status:** 2021; journal article
- **Inspected:** publisher abstract and introduction
- **Use in review:** Pretrained operator modules already address electroconvection multiphysics and sparse observations.
- **Route:** electrochemical interfaces

### E13. [Modeling the solvent effect on electric double layers using machine learning enhanced mesoscopic thermodynamics model](https://www.sciencedirect.com/science/article/abs/pii/S0009250926005373)

- **Year/status:** 2026; Chemical Engineering Science article July1
- **Inspected:** publisher abstract and sections
- **Use in review:** Explicit-solvent density-functional thermodynamics with DeepONet predicts interface density/capacitance; DOI10.1016/j.ces.2026.123825.
- **Route:** electrochemical interfaces

### E14. [Phase-Field DeepONet: Physics-informed deep operator neural network for fast simulations of pattern formation governed by gradient flows of free-energy functionals](https://arxiv.org/abs/2302.13368)

- **Year/status:** 2023; journal article / author preprint
- **Inspected:** primary abstract and publisher sections
- **Use in review:** Free-energy minimizing-movement DeepONet for Allen-Cahn/Cahn-Hilliard already exists.
- **Route:** phase change

### E15. [Capturing the Diffusive Behavior of the Multiscale Linear Transport Equations by Asymptotic-Preserving Convolutional DeepONets](https://arxiv.org/html/2306.15891v2)

- **Year/status:** 2024; CMAME article; preprint2023
- **Inspected:** full text relevant equations and examples
- **Use in review:** AP loss plus convolutional DeepONet; learned initial function family; inflow example fixes incoming values 1 and 1/2. DOI10.1016/j.cma.2023.116531.
- **Route:** kinetic boundaries

### E16. [AP-MIONet: Asymptotic-preserving multiple-input neural operators for capturing the high-field limits of collisional kinetic equations](https://arxiv.org/html/2407.14921v1)

- **Year/status:** 2024; author preprint
- **Inspected:** full text relevant sections
- **Use in review:** High-field kinetic multiple-input operator; all numerical examples explicitly use periodic spatial boundaries.
- **Route:** kinetic boundaries

### E17. [Structure-Preserving Operator Learning: Modeling the Collision Operator of Kinetic Equations](https://arxiv.org/abs/2402.16613)

- **Year/status:** 2024; author preprint
- **Inspected:** primary abstract
- **Use in review:** DeepONet trunk constraints preserve collision invariants; collision learning/conservation alone is not new.
- **Route:** kinetic transport

### E18. [Solving continuum and rarefied flows using differentiable programming](https://xiaotianbai.com/documents/publications/xiao2025-differentiable.pdf)

- **Year/status:** 2025; Journal of Computational Physics article
- **Inspected:** author full PDF relevant sections
- **Use in review:** Learned kinetic collision response appears in differentiable flow simulation.
- **Route:** kinetic transport

### E19. [A Neural Operator Closure for Landau Damping in Electrostatic Plasma](https://arxiv.org/html/2607.29364v1)

- **Year/status:** 2026; preprint July31
- **Inspected:** full text relevant sections
- **Use in review:** Non-Markov FNO closure trained online for nonlinear Landau damping; authors acknowledge discretization/training-dependent effective flux. No echo text found.
- **Route:** kinetic memory

### E20. [Machine-learning heat flux closure for multi-moment fluid modeling of nonlinear Landau damping](https://arxiv.org/abs/2503.11090)

- **Year/status:** 2025; preprint
- **Inspected:** primary abstract
- **Use in review:** Prior learned heat-flux closure for nonlinear Landau damping.
- **Route:** kinetic memory

### E21. [Gkeyll: Computational Plasma Physics Package](https://github.com/gkeyllorg/gkeyll)

- **Year/status:** 2026; official open-source repository accessed at cutoff
- **Inspected:** repository landing and README
- **Use in review:** Public code supports computational kinetic reference generation; not an experimental dataset.
- **Route:** kinetic transport

### E22. [TORAX: A Fast and Differentiable Tokamak Transport Simulator in JAX](https://arxiv.org/abs/2406.06718)

- **Year/status:** 2024; author preprint
- **Inspected:** primary abstract and official repository
- **Use in review:** Fast differentiable transport solver plus existing closures is mandatory comparator for fusion PIDON.
- **Route:** fusion

### E23. [TORAX repository](https://github.com/google-deepmind/torax)

- **Year/status:** 2026; official repository accessed at cutoff
- **Inspected:** full README
- **Use in review:** Open transport simulation with coupled heat/particle/current equations and QLKNN closure integration.
- **Route:** fusion

### E24. [Reconstruction of plasma equilibrium and separatrix using convolutional physics-informed neural operator](https://www.sciencedirect.com/science/article/pii/S0920379624000474)

- **Year/status:** 2024; Fusion Engineering and Design article
- **Inspected:** publisher abstract and sections
- **Use in review:** Prior operator-based plasma equilibrium/separatrix reconstruction.
- **Route:** fusion

### E25. [IAEA FEC2025 contribution by Yuhang Luo on physics-informed DeepONet equilibrium reconstruction](https://conferences.iaea.org/event/392/papers/36296/files/13411-Yuhang%20Luo-FEC.pdf)

- **Year/status:** 2025; conference contribution
- **Inspected:** conference PDF abstract
- **Use in review:** Direct conference prior art for physics-informed DeepONet Grad-Shafranov reconstruction; not verified journal publication.
- **Route:** fusion

### E26. [Gkeyll TCV Miller Geometry Parameter Scan Dataset](https://zenodo.org/records/20146930)

- **Year/status:** 2026; public dataset record May14
- **Inspected:** full metadata; no bulk download
- **Use in review:** 256 gyrokinetic simulations varying elongation triangularity and heating; approximately75TB hosted on NERSC, noncommercial reuse terms.
- **Route:** fusion

### E27. [Physics-Informed Surrogates for Temperature Prediction of Multi-Tracks in Laser Powder Bed Fusion](https://arxiv.org/abs/2502.01820)

- **Year/status:** 2025; preprint
- **Inspected:** primary abstract
- **Use in review:** PI-DeepONet multi-track thermal prediction is directly occupied.
- **Route:** manufacturing

### E28. [Advanced deep operator networks to predict multiphysics solution fields in materials processing and additive manufacturing](https://doi.org/10.1016/j.addma.2024.104266)

- **Year/status:** 2024; Additive Manufacturing article
- **Inspected:** publisher abstract and introduction
- **Use in review:** DeepONet variants already predict casting/DED multiphysics response under varying geometry/load.
- **Route:** manufacturing

### E29. [Graph neural operator: A DeepONet-based framework for learning thermo-mechanical distortion in metallic additive manufacturing](https://www.sciencedirect.com/science/article/pii/S2214860425004282)

- **Year/status:** 2026; Additive Manufacturing article January5
- **Inspected:** publisher abstract
- **Use in review:** DeepONet-based thermo-mechanical manufacturing distortion surrogate already exists.
- **Route:** manufacturing

### E30. [Deep neural operator for free boundary problems](https://www.nature.com/articles/s42256-026-01233-9)

- **Year/status:** 2026; Nature Machine Intelligence article
- **Inspected:** publisher page
- **Use in review:** Free-boundary operator learning is existing methodological territory.
- **Route:** phase change

### E31. [DeepONet-accelerated Bayesian inversion for moving boundary problems](https://www.sciencedirect.com/science/article/pii/S0045782526002616)

- **Year/status:** 2026; CMAME article
- **Inspected:** publisher abstract and methods sections
- **Use in review:** Multiple field/scalar branches predict pressure and filling factor for moving-boundary inversion.
- **Route:** phase change

### E32. [AM Bench 2022 Challenge Problems and Measurement Results](https://www.nist.gov/ambench/am-bench-2022-challenge-problems-and-measurement-results)

- **Year/status:** 2022; official benchmark page accessed2026
- **Inspected:** full official page
- **Use in review:** Specific public AM challenge measurements; some linked datasets remain under review.
- **Route:** manufacturing data

### E33. [AM Bench 2022 Residual Elastic Strain, Residual Stress, and Part Deflection Measurements for IN718 3D Builds](https://data.nist.gov/od/id/mds2-2711)

- **Year/status:** 2022; public dataset record
- **Inspected:** official landing; file manifest not parsed
- **Use in review:** Identifiable public strain/stress/deflection record DOI10.18434/mds2-2711.
- **Route:** manufacturing data

### E34. [AMB2022-03 measurement and challenge descriptions version1.01](https://www.nist.gov/document/amb2022-03-measurement-and-challenge-descriptions-version-101)

- **Year/status:** 2022; official measurement protocol
- **Inspected:** official PDF relevant protocol excerpts
- **Use in review:** Thermography has repeated cases, processing and apparent-temperature limitations.
- **Route:** manufacturing data

### E35. [Sequential deep operator neural networks for plastic and thermo-viscoplastic transient material behavior](https://www.sciencedirect.com/science/article/pii/S0749641926000835)

- **Year/status:** 2026; International Journal of Plasticity article June
- **Inspected:** publisher abstract and data statement
- **Use in review:** Sequential DeepONet handles transient loading histories; data available on request, not verified public download.
- **Route:** constitutive

### E36. [Material-Response-Informed DeepONet and its Application to Polycrystal Stress-strain Prediction in Crystal Plasticity](https://arxiv.org/abs/2401.09977)

- **Year/status:** 2024; preprint
- **Inspected:** primary abstract
- **Use in review:** Material-response branch and microstructure encoding predict crystal-plasticity response.
- **Route:** constitutive

### E37. [A bi-fidelity DeepONet approach for modeling hysteretic systems under uncertainty](https://www.sciencedirect.com/science/article/pii/S0307904X24003317)

- **Year/status:** 2024; Applied Mathematical Modelling article
- **Inspected:** publisher abstract and introduction
- **Use in review:** DeepONet correction of low-fidelity hysteresis already includes degradation/pinching; DOI10.1016/j.apm.2024.06.045.
- **Route:** constitutive

### E38. [Magnetic Hysteresis Modeling With Neural Operators](https://research.tue.nl/files/344270290/jndcxtxwtsrkhqmkvydbcmzfzvfcfjwy.pdf)

- **Year/status:** 2024; IEEE Transactions on Magnetics article DOI2024
- **Inspected:** author PDF relevant excerpts
- **Use in review:** Compares neural operators including a variant called rate-independent FNO that removes time-coordinate input and tests sampling-rate changes; no arbitrary nonlinear time-reparameterization theorem verified.
- **Route:** constitutive

### E39. [A DeepONet-based framework for efficient constitutive integration in structures with nonlinear material behavior](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7268218)

- **Year/status:** 2026; SSRN preprint August16 revised17
- **Inspected:** full primary abstract
- **Use in review:** DeepONet replaces local return-mapping scalar solve and supplies differentiable consistent tangent.
- **Route:** constitutive

### E40. [A physics-informed variational DeepONet for predicting crack path in quasi-brittle materials](https://arxiv.org/abs/2108.06905)

- **Year/status:** 2022; CMAME article; preprint2021
- **Inspected:** primary abstract and publisher sections
- **Use in review:** Energy-based variational DeepONet crack prediction is established.
- **Route:** fracture

### E41. [Predicting crack nucleation and propagation in brittle materials using Deep Operator Networks with diverse trunk architectures](https://www.sciencedirect.com/science/article/pii/S0045782525002567)

- **Year/status:** 2025; CMAME article
- **Inspected:** publisher abstract and introduction
- **Use in review:** Two-step DeepONet/trunk variants examine crack nucleation propagation and branching; DOI10.1016/j.cma.2025.117984.
- **Route:** fracture

### E42. [Phase-field hydraulic fracturing operator network based on En-DeepONet with integrated physics-informed mechanisms](https://www.sciencedirect.com/science/article/pii/S0045782525000222)

- **Year/status:** 2025; CMAME article March15
- **Inspected:** publisher abstract and introduction
- **Use in review:** Physics-informed DeepONet already models coupled hydraulic fracture; DOI10.1016/j.cma.2025.117750.
- **Route:** fracture

### E43. [Crack Path Prediction With Operator Learning Using Discrete Particle System Data Generation](https://arxiv.org/abs/2506.01976)

- **Year/status:** 2025; preprint; journal article2026
- **Inspected:** primary abstract
- **Use in review:** Discrete-particle training and DeepONet fracture prediction with varying geometric defects.
- **Route:** fracture

### E44. [Phase-Field Modeling of Fracture with Physics-Informed Deep Learning](https://arxiv.org/abs/2404.13154)

- **Year/status:** 2024; CMAME article / author preprint
- **Inspected:** primary abstract
- **Use in review:** Energy-based fracture learning faces nonconvex optimization and initialization difficulties.
- **Route:** fracture

### E45. [Solving multiscale steady radiative transfer equation using neural networks with uniform stability](https://arxiv.org/abs/2110.07037)

- **Year/status:** 2021; author preprint revised2022
- **Inspected:** abstract plus full HTML relevant sections
- **Use in review:** Uniformly stable micro-macro PINN plus anisotropic-inflow boundary corrector already precedes proposed PIDON direction.
- **Route:** kinetic boundaries

### E46. [PVD-ONet: A Multi-scale Neural Operator Method for Singularly Perturbed Boundary Layer Problems](https://arxiv.org/abs/2507.21437)

- **Year/status:** 2025; preprint revised April3 2026
- **Inspected:** primary abstract version2
- **Use in review:** Multiple DeepONets plus Prandtl/VanDyke matching already learn singularly perturbed families.
- **Route:** kinetic boundaries

### E47. [Uniformly accurate structure-preserving neural surrogates for radiative transfer](https://arxiv.org/abs/2511.04991)

- **Year/status:** 2025; preprint November7
- **Inspected:** primary abstract
- **Use in review:** Uniform epsilon-error neural transport result with periodic boundaries and multiscale parity decomposition.
- **Route:** kinetic boundaries

### E48. [A boundary matching micro/macro decomposition for kinetic equations](https://arxiv.org/abs/1012.2976)

- **Year/status:** 2011; Comptes Rendus article; preprint2010
- **Inspected:** abstract and publisher full PDF sections
- **Use in review:** Boundary-adapted classical micro-macro schemes preserve incoming data and diffusion boundary behavior.
- **Route:** kinetic boundaries

### E49. [Micro-macro schemes for kinetic equations including boundary layers](https://arxiv.org/abs/1202.1994)

- **Year/status:** 2012; SIAM Journal on Scientific Computing article / author preprint
- **Inspected:** primary abstract
- **Use in review:** Classical boundary-AP approximation without boundary-layer mesh refinement.
- **Route:** kinetic boundaries

### E50. [An Adaptive Angular Domain Compression Scheme For Solving Multiscale Radiative Transfer Equation](https://arxiv.org/abs/2408.08783)

- **Year/status:** 2024; preprint
- **Inspected:** primary abstract
- **Use in review:** Local optical-property-dependent angular compression with a posteriori analysis, including boundary/interface layers.
- **Route:** kinetic boundaries

### E51. [Characterization of DeepONet Performance for Neutron Transport Modeling](https://www.tandfonline.com/doi/full/10.1080/00295639.2025.2586955)

- **Year/status:** 2026; journal article January20
- **Inspected:** publisher abstract
- **Use in review:** DeepONet learns source-distribution families and a parametric variant includes scattering cross sections.
- **Route:** kinetic boundaries

### E52. [PINN-for-multiscale-RTE](https://github.com/woodssss/PINN-for-multiscale-RTE)

- **Year/status:** 2022; author code repository accessed2026
- **Inspected:** repository full listing and README
- **Use in review:** Public Lu/Wang/Xu implementation includes boundary-corrected, anisotropic, variable-coefficient and nonlinear examples.
- **Route:** kinetic boundaries

### E53. [Surrogate modeling for radiative heat transfer using physics-informed deep neural operator networks](https://www.sciencedirect.com/science/article/pii/S1540748924000920)

- **Year/status:** 2024; journal article
- **Inspected:** publisher methods and abstract sections
- **Use in review:** Physics-informed DeepONet maps radiative material/source functions to intensity and derived flux/heat source.
- **Route:** kinetic boundaries

### E54. [Half-space general multigroup transport theory](https://www.sciencedirect.com/science/article/abs/pii/0022310769900173)

- **Year/status:** 1969; Journal of Nuclear Energy article
- **Inspected:** publisher abstract
- **Use in review:** Classical half-space albedo, Milne, Green-function response machinery predates neural operator learning.
- **Route:** kinetic boundaries

## Cross-cutting PIDON methods and classical competitors

### M01. [Nonlinear Reconstruction for Operator Learning of PDEs with Discontinuities](https://arxiv.org/abs/2210.01074)

- **Year/status:** 2023; ICLR 2023; preprint 2022
- **Inspected:** primary abstract and author-hosted manuscript excerpts
- **Use in review:** Shift-DeepONet; nonlinear reconstruction overcomes unfavorable fixed-linear-reconstruction approximation bounds for moving discontinuities.
- **Route:** shocks

### M02. [φ-DeepONet: A Discontinuity Capturing Neural Operator](https://arxiv.org/html/2604.08076v1)

- **Year/status:** 2026; preprint; 2026-04-09
- **Inspected:** full HTML inspected
- **Use in review:** Multiple branches, latent interface embeddings in trunk, physics/interface loss; interface discontinuities already addressed.
- **Route:** shocks

### M03. [Smooth Piecewise Cutting for Neural Operator to Handle Discontinuities and Sharp Transitions](https://arxiv.org/html/2605.19823v1)

- **Year/status:** 2026; preprint; 2026-05-19
- **Inspected:** full HTML inspected
- **Use in review:** Cut-DeepONet predicts input-dependent discontinuity locations then smooth lifted pieces; tested single-shock Burgers/advection/sharp cardiac transitions; no demonstrated interaction sensitivities.
- **Route:** shocks

### M04. [Learning Generic Solutions for Multiphase Transport in Porous Media via the Flux Functions Operator](https://arxiv.org/abs/2307.01354)

- **Year/status:** 2023; preprint version inspected; later publication status not established in this audit
- **Inspected:** primary abstract
- **Use in review:** Physics-informed DeepONet maps Buckley-Leverett flux functions to saturation solutions, including convex/concave/nonconvex families.
- **Route:** shocks/transport

### M05. [Deep neural operator for free boundary problems](https://doi.org/10.1038/s42256-026-01233-9)

- **Year/status:** 2026; Nature Machine Intelligence; 2026-05-21
- **Inspected:** extensive indexed primary full-text methods and publication metadata; no code execution
- **Use in review:** FBNO learns coupled unknown geometry and fields using conjugacy and physics/data training; fixed-diffeomorphism approach does not itself solve topology changes.
- **Route:** free boundaries

### M06. [DeepONet-accelerated Bayesian inversion for moving boundary problems](https://www.sciencedirect.com/science/article/pii/S0045782526002616)

- **Year/status:** 2026; published CMAME 2026; preprint 2025
- **Inspected:** indexed primary methods/results excerpts; direct publisher open returned 403
- **Use in review:** DeepONet surrogate for moving-boundary Darcy/resin infiltration Bayesian inversion; substantial one-time offline cost acknowledged.
- **Route:** free boundaries

### M07. [Enabling local neural operators to perform equation-free system-level analysis](https://doi.org/10.1038/s42256-026-01265-1)

- **Year/status:** 2026; Nature Machine Intelligence 2026; preprint 2025
- **Inspected:** primary indexed results excerpts, author repository README, institutional publication record; direct publisher open failed
- **Use in review:** Local operator/Krylov framework for equilibrium, stability and bifurcation analysis; explicitly shows inaccurate DeepONet spectra/spurious incomplete bifurcation diagram.
- **Route:** bifurcations

### M08. [Deflation-PINNs: Learning Multiple Solutions for PDEs and Landau-de Gennes](https://arxiv.org/abs/2603.27936)

- **Year/status:** 2026; preprint; v1 2026-03-30; inspected v3 2026-08-28
- **Inspected:** primary abstract and version history
- **Use in review:** PINN/DeepONet framework with deflation seeks finitely many distinct solution branches; liquid crystals and Allen-Cahn.
- **Route:** bifurcations

### M09. [Learning macroscopic internal variables and history dependence from microscopic models](https://doi.org/10.1016/j.jmps.2023.105329)

- **Year/status:** 2023; Journal of the Mechanics and Physics of Solids 178:105329
- **Inspected:** primary publisher indexed abstract and resolution/multiscale-method excerpts
- **Use in review:** Recurrent neural operator learns history and latent internal variables, resolution independence, deploys constitutive surrogate in FE multiscale simulations.
- **Route:** history/plasticity

### M10. [Predictions of transient vector solution fields with sequential deep operator network](https://doi.org/10.1007/s00707-024-03991-2)

- **Year/status:** 2024; Acta Mechanica journal article
- **Inspected:** primary indexed abstract/method excerpts
- **Use in review:** S-DeepONet predicts vector fields at multiple history time steps.
- **Route:** history/plasticity

### M11. [Physics-informed deep operator network for formability evaluation of dual-phase steels](https://doi.org/10.1016/j.ijmecsci.2026.111504)

- **Year/status:** 2026; International Journal of Mechanical Sciences 317:111504; 2026-05-01
- **Inspected:** primary publisher abstract and highlights
- **Use in review:** Physics-informed neural implicit flow and material-aware DeepONet encode microstructure and multipath plasticity; reports experimental validation.
- **Route:** history/plasticity

### M12. [Learning the Constitutive Behavior of Materials via Neural Operators and Causal Attention: Case Studies in Plasticity and Damage](https://arxiv.org/abs/2609.02194)

- **Year/status:** 2026; preprint; 2026-09-02
- **Inspected:** primary abstract
- **Use in review:** Full-path causal material operator with spectral mixing and sinusoidal activations; rate-independent plasticity/damage and resolution testing.
- **Route:** history/plasticity

### M13. [Magnetic Hysteresis Modeling with Neural Operators](https://doi.org/10.1109/TMAG.2024.3496695)

- **Year/status:** 2025; IEEE Transactions on Magnetics 61; DOI first online 2024
- **Inspected:** author-hosted full manuscript excerpts and arXiv abstract
- **Use in review:** DeepONet/FNO/WNO hysteresis modeling; RIFNO omits time-coordinate channel and tests varied sampling rates; claimed invariance needs precise distinction from arbitrary time reparametrization.
- **Route:** history/hysteresis

### M14. [Learning the Helmholtz equation operator with DeepONet for non-parametric 2D geometries](https://arxiv.org/abs/2605.00760)

- **Year/status:** 2026; preprint; 2026-05-01
- **Inspected:** primary abstract
- **Use in review:** Physics-informed branch-trunk geometry-to-scattered-field operator using SDF geometry encoding without FEM training labels.
- **Route:** waves

### M15. [Application of the Neural Operator for Physical Simulations of GENERIC Systems](https://doi.org/10.34385/proc.76.C1L-32)

- **Year/status:** 2023; NOLTA 2023 proceedings; 2023-09-21
- **Inspected:** primary proceedings abstract and author PDF excerpts
- **Use in review:** DeepONet predictions corrected to conserve energy and increase entropy for GENERIC dynamics.
- **Route:** conservation

### M16. [GENERIC-FNO: Embedding Energy Conservation and Entropy Production into Fourier Neural Operators](https://arxiv.org/abs/2606.08343)

- **Year/status:** 2026; preprint; 2026-06-06; TMLR under-review version indexed
- **Inspected:** primary abstract and OpenReview manuscript excerpts
- **Use in review:** Function-space thermodynamic structure with degeneracy constraints; includes DeepONet backbone; structural guarantee applies to learned continuous-time quantities, time discretization still drifts.
- **Route:** conservation

### M17. [An optimal Petrov–Galerkin framework for operator networks](https://doi.org/10.1016/j.cma.2026.119046)

- **Year/status:** 2026; CMAME 458:119046; online 2026-05-08, issue 2026-08-15
- **Inspected:** author/institution-hosted published PDF excerpts and primary abstract
- **Use in review:** PG-VarMiON emulates optimal Petrov-Galerkin structure, implicitly learns weighting functions, derives approximation errors, tests advection-diffusion.
- **Route:** mixed constraints

### M18. [DeepONet Generated Optimal Test Functions for the Finite Element Method](https://repository.tudelft.nl/record/uuid%3A0051e66b-2a12-4b74-bf5d-2f1b486651cd)

- **Year/status:** 2021; TU Delft MSc thesis; 2021-12-02
- **Inspected:** institutional metadata/abstract and indexed primary thesis excerpts; direct PDF timeout
- **Use in review:** DeepONet-generated optimal tests for 1D/2D advection-diffusion; downstream FEM sensitivity to small test errors is explicitly noted.
- **Route:** mixed constraints

### M19. [Capturing the Diffusive Behavior of the Multiscale Linear Transport Equations by Asymptotic-Preserving Convolutional DeepONets](https://doi.org/10.1016/j.cma.2023.116531)

- **Year/status:** 2024; CMAME journal article; preprint 2023
- **Inspected:** primary abstract/conclusion; direct DOI access failed
- **Use in review:** APCON DeepONets with AP loss target correct diffusion limit of multiscale linear transport.
- **Route:** kinetic/AP

### M20. [AP-MIONet: Asymptotic-preserving multiple-input neural operators for capturing the high-field limits of collisional kinetic equations](https://arxiv.org/abs/2407.14921)

- **Year/status:** 2024; preprint version inspected; later publication status not verified
- **Inspected:** primary abstract
- **Use in review:** Multiple-input DeepONet with mass-conservation and kinetic AP loss handles VPFP and semiconductor Boltzmann high-field regimes without explicit equilibrium.
- **Route:** kinetic/AP

### M21. [An asymptotic-preserving adjoint unified gas kinetic scheme for sensitivity analysis](https://arxiv.org/abs/2608.03236)

- **Year/status:** 2026; preprint; 2026-08-04
- **Inspected:** primary abstract
- **Use in review:** Classical discrete AP adjoint with moment projection/microscopic lifting and dual consistency for sensitivities across Knudsen regimes.
- **Route:** kinetic/AP

### M22. [Derivative-enhanced Deep Operator Network](https://arxiv.org/abs/2402.19242)

- **Year/status:** 2024; preprint version v2 2024-10-30 inspected
- **Inspected:** primary abstract and version metadata
- **Use in review:** DE-DeepONet adds solution-to-parameter derivative supervision and linear input dimension reduction.
- **Route:** sensitivities

### M23. [Sensitivity-Constrained Neural Operators for Data-Efficient Forward and Inverse Modeling of Partial Differential Equation Systems](https://arxiv.org/html/2608.29888v1)

- **Year/status:** 2026; preprint; 2026-09-01 public listing; arXiv identifier 2608.29888
- **Inspected:** full HTML inspected and targeted searches
- **Use in review:** Sampled solver-Jacobian supervision across FNO, WNO and DeepONet; inverse reconstruction and tsunami-source application; no inspected proof of distributional shock sensitivity consistency.
- **Route:** sensitivities

### M24. [Algorithmic differentiation of hyperbolic flow problems](https://doi.org/10.1016/j.jcp.2021.110110)

- **Year/status:** 2021; Journal of Computational Physics 430:110110; preprint 2020
- **Inspected:** primary arXiv abstract and author institutional publication record
- **Use in review:** Modified shock-location equation/tangent plus AD computes correct sensitivities where black-box AD fails; Burgers and Euler demonstrations.
- **Route:** shock sensitivities

### M25. [Discrete tangent and adjoint sensitivity analysis for discontinuous solutions of hyperbolic conservation laws](https://publications.rwth-aachen.de/record/848707/files/848707.pdf)

- **Year/status:** 2022; RWTH doctoral dissertation; DOI10.18154/RWTH-2022-06229
- **Inspected:** primary institutional abstract and thesis/table-of-contents excerpts
- **Use in review:** Discrete generalized sensitivities with numerical-viscosity-aware Rankine-Hugoniot approximation; extensive classical tangent/adjoint prior.
- **Route:** shock sensitivities

### M26. [A numerical method for solving the generalized tangent vector of hyperbolic systems](https://arxiv.org/html/2412.04251v1)

- **Year/status:** 2024; preprint; 2024-12-05 version inspected
- **Inspected:** full HTML inspected
- **Use in review:** Conservative generalized-tangent solver/interface expression; explicitly assumes no interactions for multiple discontinuities.
- **Route:** shock sensitivities

### M27. [Optimality Conditions for Solutions to Hyperbolic Balance Laws](https://www.math.ntnu.no/conservation/2006/022.pdf)

- **Year/status:** 2007; AMS Contemporary Mathematics 426:129-152; author manuscript 2006
- **Inspected:** full author manuscript inspected/searchable; publication confirmed author bibliographies
- **Use in review:** Classical tangent/cotangent calculus includes generic shock interactions, shifted collision time/location and outgoing shock counts, boundary/source control; excludes structurally unstable simultaneous events.
- **Route:** shock sensitivities

### M28. [A variational calculus for discontinuous solutions of systems of conservation laws](https://doi.org/10.1080/03605309508821142)

- **Year/status:** 1995; Communications in Partial Differential Equations 20:1491-1552
- **Inspected:** author institutional bibliographic record; foundational role corroborated by full M26/M27
- **Use in review:** Foundational generalized tangent calculus; not a new neural-method ingredient.
- **Route:** shock sensitivities

### M29. [Error estimates for DeepONets: a deep learning framework in infinite dimensions](https://doi.org/10.1093/imatrm/tnac001)

- **Year/status:** 2022; Transactions of Mathematics and Its Applications 6:tnac001
- **Inspected:** primary full-text indexed theory excerpts
- **Use in review:** DeepONet theory already includes L1 scalar entropy-solution operators with discontinuous fields and local-average encoders; discontinuous output is not automatically discontinuous operator.
- **Route:** operator theory

### MD01. [DiscreteGeneralizedSensitivities.jl](https://github.com/STCE-at-RWTH/DiscreteGeneralizedSensitivities.jl)

- **Year/status:** 2022; public author implementation associated with 2021 paper/2022 thesis; snapshot inspected 2026-09-22
- **Inspected:** public README/file listing checked; not executed
- **Use in review:** Provides classical generalized-sensitivity implementation for a Burgers example with exact solution.
- **Route:** shock sensitivities/data

### MD02. [Guiding AMR with adjoint flagging — Clawpack documentation](https://www.clawpack.org/adjoint.html)

- **Year/status:** 2026; official documentation snapshot inspected 2026-09-22; feature introduced v5.6.0
- **Inspected:** full official documentation read
- **Use in review:** Bundled adjoint AMR is for autonomous linear problems; GeoClaw implementation uses linearized deep-ocean shallow water and is not general nonlinear flood-design gradient solver.
- **Route:** shallow water/data

### MD03. [Gallery of GeoClaw applications](https://depts.washington.edu/clawpack/sampledocs/v570_gallery/gallery/gallery_geoclaw.html)

- **Year/status:** 2020; official version5.7 documentation; snapshot inspected 2026-09-22
- **Inspected:** official example directory listing checked; data not downloaded
- **Use in review:** Public tsunami, storm-surge, bowl and shelf example configurations enable computational reference cases; not an experimental design-gradient dataset.
- **Route:** shallow water/data

### MD04. [Cut-DeepONet reference implementation](https://github.com/DangHa/cut-deeponet)

- **Year/status:** 2026; public author repository linked from May2026 preprint
- **Inspected:** link verified in primary full manuscript; repository not independently executed or fully audited
- **Use in review:** Potential essential moving-interface baseline; code existence link alone is not reproducibility validation.
- **Route:** shocks/data

### M30. [Adjoint-based goal-oriented implicit shock tracking using full space mesh optimization](https://doi.org/10.1016/j.jcp.2024.113633)

- **Year/status:** 2025; Journal of Computational Physics article; DOI assigned2024
- **Inspected:** primary indexed methods excerpts
- **Use in review:** Adjoint-weighted enriched residual drives shock-aligned mesh optimization for functional accuracy; strong classical goal-oriented shock baseline.
- **Route:** shock sensitivities

### M31. [Network architecture follows coupling in multiphysics systems: single vs. multiple branches in DeepONet and S-DeepONet](https://doi.org/10.1038/s44172-026-00714-4)

- **Year/status:** 2026; Communications Engineering; 2026-07-03
- **Inspected:** primary abstract and author repository README
- **Use in review:** Single versus multiple branches evaluated in reaction-diffusion, thermoelectric and viscoplastic thermomechanics; simple branching redesign has direct prior.
- **Route:** history/multiphysics

