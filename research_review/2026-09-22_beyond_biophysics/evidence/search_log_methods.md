# Methods search log — 22 September 2026

Primary-source-only evidence selection. Search engines also returned reviews, automated summaries, social posts and aggregator pages; these were discovery leads, not evidence sources. Only sources with public availability by 2026-09-22 were retained. Main deliverable: methods.md; 35 selected source/code/documentation records: sources_methods.json. No implementations were trained or executed during this literature audit.

## Query families actually used

- `physics-informed DeepONet shocks entropy`; `DeepONet bifurcation multiple solutions`; `physics-informed DeepONet plasticity contact history`; `asymptotic preserving DeepONet kinetic`
- `neural operator shock sensitivity generalized tangent DeepONet`; `shock shift DeepONet`; `Sensitivity constrained neural operator 2026`
- `shock generalized tangent neural`; `DeepONet discontinuity phi`; `neural operator shock gradient optimization`; `differentiable shock tracking adjoint`
- Exact `Nonlinear Reconstruction for Operator Learning`; `Discrete tangent and adjoint sensitivity analysis`; `neural generalized tangent vectors conservation`; `DeepONet shock sensitivity`
- Exact `Algorithmic Differentiation of Hyperbolic Flow Problems`; `Bressan Marson 1995 tangent vectors`; `shock neural adjoint operator sensitivity`; `shift differentiability neural`
- `neural operator entropy DeepONet conservation`; `DeepONet asymptotic-preserving`; `physics-informed DeepONet contact`
- `DeepONet entropy weak conservation laws`; `physics informed neural operator entropy shocks`; `DeepONet plasticity history physics`; `DeepONet contact mechanics`
- `neural operator contact mechanics complementarity`; `DeepONet plasticity physics-informed`; `DeepONet bifurcation neural operator`; `asymptotic preserving operator boundary layer neural`
- `shock interactions sensitivity numerical`; `shock interactions tangent Bressan`; `neural operator saltation`; `DeepONet event hybrid dynamics`
- `neural operator hybrid dynamical event`; `neural operator event-driven discontinuous`; `neural saltation learning sensitivities`; exact `Optimality conditions for solutions to hyperbolic balance laws`
- `DeepONet free boundary Stefan physics informed`; `DeepONet inf-sup optimal Petrov Galerkin`; `DeepONet history thermodynamic plasticity`; `physics-informed DeepONet Helmholtz high frequency`
- `neural operator rate-independent`; `DeepONet rate-independent`; `neural plasticity time reparameterization`; `asymptotic-preserving neural operator sensitivities`
- `asymptotic-preserving DeepONet boundary`; `neural operator boundary layer kinetic`; `asymptotic preserving sensitivity neural`; `operator uniformly accurate DeepONet`
- `neural operator hybrid systems learning`; `DeepONet discontinuous derivative`; `shock operator learning adjoint`; `generalized tangent learning conservation`
- `Clawpack shallow water adjoint optimization`; `differentiable shallow water shock gradient`; `neural operator shock interaction conservation 2026`; `DeepONet Buckley flux function`
- Exact-title publication/metadata checks for `Enabling local neural operators`, `An optimal Petrov–Galerkin framework for operator networks`, `Capturing the Diffusive Behavior`, `Learning the Constitutive Behavior of Materials via Neural Operators and Causal Attention`, `Learning macroscopic internal variables and history dependence`, `DeepONet Generated Optimal Test`, `DeepONet-accelerated Bayesian inversion for moving boundary problems`.

## Deep reads and decisive corrections

- Read full arXiv HTML Cut-DeepONet2605.19823v1: input-dependent discontinuity prediction is already done; single-shock Burgers parameters explicitly listed in Section5.1. Therefore a learned shock-location head is not a new method. Differentiating moving-boundary integrals is the mandatory baseline.
- Read φ-DeepONet2604.08076v1 primary HTML: interface/categorical-lifting physics architecture predates candidate.
- Read SCNO2608.29888v1 primary HTML, especially Sections3–4 and method search: SC-DeepONet included, not only FNO; whole input fields, tsunami source inversion and inverse optimization already included. Literal `shock` and `Burgers` searches returned no matches. This does NOT establish failure on shocks.
- Read Herty–Zhou2412.04251v1 Sections1 and4.2: expressly excludes interactions between discontinuities. Then followed earlier classical citations to Bressan–Shen2007 primary author PDF; that work DOES handle generic pairwise interactions and changed outgoing count. Its Eq3.12 shifts interaction time/location. A 2024 numerical limitation is not an unmet mathematical capability.
- Verified original Bressan–Marson1995 variational calculus bibliographic record and Herty etal JCP2021 DOI via author institutional record. Inspected DiscreteGeneralizedSensitivities.jl README; did not run it.
- Found August2026 AP-adjoint UGKS preprint2608.03236, direct classical threat to derivative-preserving multiscale ideas.
- Verified Delft optimal-tests thesis is **2021**, despite misleading recent crawl/publication labels in search results. Learned optimal test functions are not a new DeepONet proposal.
- Primary DeepONet2022 error analysis already handles discontinuous entropy-solution fields in L1. Do not repeat claims that all DeepONet theory requires spatially continuous outputs.
- Official Clawpack documentation explicitly limits its bundled adjoint AMR implementation to linear/autonomous problems and linearized deep-ocean GeoClaw propagation; not a nonlinear wet/dry adjoint-control reference.

## Access failures and exclusions

- Direct Nature MI bifurcation-paper open hit a cookie redirect. Evidence from indexed publisher result excerpts, author arXiv abstract, author code README and institutional published-paper record; not represented as complete article reading.
- Direct ScienceDirect moving-boundary inverse and history-RNO opens returned403; indexed publisher method/results passages and primary abstract records used.
- Direct Delft PDF timeout; thesis institutional metadata/abstract and indexed primary PDF passages verified identity and year.
- Excluded aggregator-only claims, automated assessments, unverified contact-DtN manuscript claims and late-September2026 results whose first public date was not confirmed by cutoff.
- No claim that the literature search proves novelty or exhausts every paper. No new benchmark result, speedup, theorem or successful project is reported.
