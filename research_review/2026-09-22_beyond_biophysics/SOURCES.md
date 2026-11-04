# Annotated source register

Review cutoff: 22 September 2026. See [search protocol](SEARCH_PROTOCOL.md) for scope and limitations.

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
