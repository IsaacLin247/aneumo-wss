# Beyond biophysics, while retaining physics-informed DeepONets

**Research decision review · literature cutoff 22 September 2026**

**Recommendation:** investigate a **physics-informed DeepONet for boundary-sensitive kinetic transport across scattering regimes**, with **generalized shock-response learning** as a competing, higher-risk thesis. Commit to neither until the strongest simple baseline has been tested. These are specific research hypotheses with a route to a substantive contribution; neither is an established new algorithm.

This review broadens the previous biophysics search. It does not conclude that biophysics contains no novel problems. The more defensible conclusion is that the earlier application ideas did not yet establish the combination of novelty, information availability and scientific significance needed for this project. Moving to a new field does not automatically solve that problem: many attractive PIDON applications in energy, climate, fluids and quantum physics already exist.

The useful change is to seek a **missing capability shared by physical systems**, then use a consequential application to test it. Here the leading capabilities are reliable transport response near boundaries in a singular limit, and reliable design response when discontinuities move and interact. Both can be investigated with public mathematics, code and simulations. They also allow branch/trunk operator learning to remain central.

Resources used in the assessment: four H100 GPUs, mentors Sifan Wang and Lu Lu, a February 2027 research target, no wet lab, no experimental collaborator and no unpublished biological data. The hardware makes bounded numerical investigations feasible; mathematical scope and evidence quality remain the main constraints. This review is not a completed experiment or a prediction of an award or journal acceptance.

## What was searched and what counts as PIDON

The new review screens **24 application routes and eight overlapping methodological bottlenecks**. It follows promising candidates into classical numerical analysis, recent competing neural methods, public data provenance, family-level evaluation and cheap falsifiers. It cannot literally exhaust every possible scientific problem. The [search protocol](SEARCH_PROTOCOL.md), [annotated sources](SOURCES.md) and four evidence appendices make that boundary inspectable.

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

Details: [environment](evidence/environment.md), [energy/materials](evidence/energy_materials.md), [other domains](evidence/other_domains.md). The [methods audit](evidence/methods.md) separately covers moving shocks, free boundaries, bifurcation, memory/contact, resonance, mixed constraints, singular limits and inverse sensitivities. These categories overlap; adding them does not produce 32 independent fields.

Several strong negative findings are unusually direct: [battery experiment-design PI-DeepONet](https://doi.org/10.1016/j.est.2025.117055), [power-component PI-DeepONet](https://arxiv.org/abs/2511.05216), [quantum pulse design](https://arxiv.org/abs/2608.03702), and [parameter-dependent black-hole spectra](https://arxiv.org/abs/2604.23625). Moving from aneurysms to one of those labels would not itself establish a fresh contribution.

## Final five and a resolved ranking

This is an expert judgment about research priority under the stated constraints, not a numerical estimate of success probability. Domain appendices rank within their specialties; this table resolves those local rankings. An independent comparison is preserved in [the assessment](evidence/INDEPENDENT_ASSESSMENT.md).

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

The [project blueprint](PROJECT_BLUEPRINT.md) specifies the equation class, architectural hypothesis, exact baselines, splits, metrics, first ten working days and stop rules. This is the clearest currently bounded thesis compatible with the available resources. Its novelty remains to be earned.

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
