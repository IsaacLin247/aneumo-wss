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
