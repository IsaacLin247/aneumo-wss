# Annotated source register

Review cutoff: 22 September 2026. See [search protocol](SEARCH_PROTOCOL.md) for scope and limitations.

**209 selected source records; 207 distinct exact URLs.** These are not counts of independent papers read in full. A work can have separate paper, code and dataset records or occur in more than one domain. Exact-URL deduplication does not merge versions, DOI redirects, author manuscripts or companion deposits. All records are retained below so their different uses remain visible.

Publication status and inspection depth are recorded per item. Abstract/indexed-excerpt screening establishes much less than method, proof, code or data reproduction. Reported results remain the authors' claims. Source records also include official competition/editorial pages; these are not scientific papers.

The machine-readable combined records are in [sources.json](sources.json). Per-domain originals and search logs are in `evidence/`.

## Vascular systems, general methods, and official criteria

### R01. [Aneumo: A Large-Scale Multimodal Aneurysm Dataset with Computational Fluid Dynamics Simulations and Deep Learning Benchmarks](https://arxiv.org/abs/2505.14717)

- **Year/status:** 2025; preprint
- **Inspected:** abstract opened
- **Use in review:** Synthetic geometries derive from 427 real parents; shape count is not independent subject count.
- **Route:** vascular

### R02. [Aneumo official repository and datasheet](https://github.com/Xigui-Li/Aneumo)

- **Year/status:** 2026; dataset/repository
- **Inspected:** primary repository text retrieved in search
- **Use in review:** Current release text distinguishes velocity/pressure availability from WSS and transient uploads; pin a release before use.
- **Route:** vascular

### R03. [Physics constrained graph neural network for real time prediction of intracranial aneurysm hemodynamics](https://www.nature.com/articles/s41746-026-02404-z)

- **Year/status:** 2026; peer-reviewed npj Digital Medicine
- **Inspected:** publisher excerpts and PubMed metadata; direct full-text fetch blocked
- **Use in review:** Physics-constrained graph hemodynamic prediction is direct prior art; reported performance not independently audited.
- **Route:** vascular

### R04. [A Multi-Fidelity Graph U-Net Model for Accelerated Physics Simulations](https://arxiv.org/html/2412.15372v1)

- **Year/status:** 2024; preprint
- **Inspected:** full text sections inspected
- **Use in review:** Multifidelity graph architecture already exists; resolution fidelity is demonstrated in elasticity and vehicle CFD, not proof of patient anatomy transfer.
- **Route:** vascular;methods

### R05. [Multifidelity deep operator networks for data-driven and physics-informed problems](https://doi.org/10.1016/j.jcp.2023.112462)

- **Year/status:** 2023; peer-reviewed Journal of Computational Physics
- **Inspected:** publisher full-text excerpts inspected
- **Use in review:** Low-fidelity solvers can feed a composite DeepONet; physics-informed correction alone is established.
- **Route:** methods

### R06. [Residual-based error correction for neural operator accelerated infinite-dimensional Bayesian inverse problems](https://arxiv.org/abs/2210.03008)

- **Year/status:** 2023; peer-reviewed Journal of Computational Physics
- **Inspected:** author abstract and published author PDF sections inspected
- **Use in review:** Residual correction and conditional quadratic error reduction already studied; full cost of correction matters.
- **Route:** methods

### R07. [Reliable extrapolation of deep neural operators informed by physics or sparse observations](https://www.sciencedirect.com/science/article/pii/S0045782523001883)

- **Year/status:** 2023; peer-reviewed CMAME
- **Inspected:** publisher abstract/excerpts
- **Use in review:** Physics or sparse observations used for operator extrapolation; generic test-time adaptation is not new.
- **Route:** methods

### R08. [Physics-Informed Deep Inverse Operator Networks for Solving PDE Inverse Problems](https://proceedings.iclr.cc/paper_files/paper/2025/file/cbe1fd3136e0f049bb8bc104231ccb99-Paper-Conference.pdf)

- **Year/status:** 2025; peer-reviewed ICLR
- **Inspected:** full-text introduction and formulation inspected
- **Use in review:** PI-DION learns inverse operators with physics and stability analysis; a new inverse DeepONet wrapper is insufficient.
- **Route:** methods

### R09. [Accurate, scalable, and efficient Bayesian optimal experimental design with derivative-informed neural operators](https://arxiv.org/abs/2312.14810)

- **Year/status:** 2025; peer-reviewed CMAME; preprint first posted 2023
- **Inspected:** abstract opened; publisher record checked
- **Use in review:** DINO already accelerates high-dimensional Bayesian design with error analysis and offline costs.
- **Route:** methods

### R10. [Active Learning of Model Discrepancy with Bayesian Experimental Design](https://arxiv.org/abs/2502.05372)

- **Year/status:** 2025; preprint; journal status not verified
- **Inspected:** abstract opened
- **Use in review:** Joint active design and learned model discrepancy are existing ingredients.
- **Route:** methods

### R11. [Likelihood based observability analysis and confidence intervals for predictions of dynamic models](https://link.springer.com/article/10.1186/1752-0509-6-120)

- **Year/status:** 2012; peer-reviewed BMC Systems Biology
- **Inspected:** primary full-text methods excerpts inspected
- **Use in review:** Prediction profile likelihood studies uncertainty of outputs and observation maps without requiring every parameter identifiable.
- **Route:** methods

### R12. [Profile-Wise Analysis: A profile likelihood-based workflow for identifiability analysis, estimation, and prediction with mechanistic mathematical models](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011515)

- **Year/status:** 2023; peer-reviewed PLOS Computational Biology
- **Inspected:** publisher methods excerpts inspected
- **Use in review:** Modern profile-based prediction is a necessary classical baseline.
- **Route:** methods

### R13. [Minimally sufficient experimental design using identifiability analysis](https://doi.org/10.1038/s41540-023-00325-1)

- **Year/status:** 2024; peer-reviewed npj Systems Biology and Applications
- **Inspected:** publisher excerpt only
- **Use in review:** Minimal informative experiments based on identifiability are established; precise implementation requires full reading.
- **Route:** methods

### R14. [Some of the variables, some of the parameters, some of the times, with some physics known: Identification with partial information](https://arxiv.org/abs/2304.14214)

- **Year/status:** 2023; peer-reviewed Computers and Chemical Engineering
- **Inspected:** author abstract and publisher formulation excerpts
- **Use in review:** Gray-box dynamical identification from partial irregular measurements already exists.
- **Route:** methods

### R15. [Enabling local neural operators to perform equation-free system-level analysis](https://www.nature.com/articles/s42256-026-01265-1)

- **Year/status:** 2026; peer-reviewed Nature Machine Intelligence; July 15
- **Inspected:** publisher abstract and figure descriptions; direct fetch blocked
- **Use in review:** Local operators plus Krylov methods already perform stability/bifurcation analysis including FitzHugh-Nagumo.
- **Route:** methods

### R16. [Identifiability Limits of Physics-Informed Inference for Spatial Stochastic Dynamics from Static Snapshots](https://arxiv.org/abs/2607.01749)

- **Year/status:** 2026; preprint
- **Inspected:** abstract opened
- **Use in review:** Identifiability limits for snapshot-based stochastic dynamics are direct prior art; not full methodological audit.
- **Route:** methods

### R17. [Calibrated inverse identification for nonlinear and fractional-order dynamical systems](https://doi.org/10.1016/j.cnsns.2026.110801)

- **Year/status:** 2026; journal pre-proof; available online September 10
- **Inspected:** publisher abstract/excerpts; direct fetch failed
- **Use in review:** Identifiability-aware conformal inverse sets are claimed; guarantees are conditional on assumptions, not arbitrary biological shift.
- **Route:** methods

### R18. [Robust Conformal Prediction under Distribution Shift via Physics-Informed Structural Causal Model](https://arxiv.org/abs/2403.15025)

- **Year/status:** 2024; preprint; journal status not verified
- **Inspected:** author abstract retrieved
- **Use in review:** Physics-informed causal conformity under shift already proposed; does not remove conditional-shift limits.
- **Route:** methods

### R19. [Multiphysics learning with graph neural networks for thrombosis prediction in intracranial aneurysms](https://doi.org/10.1016/j.compbiomed.2026.111649)

- **Year/status:** 2026; peer-reviewed Computers in Biology and Medicine
- **Inspected:** publisher abstract and highlights inspected
- **Use in review:** Flow/platelet/biochemical surrogate expansion is already represented.
- **Route:** vascular

### R20. [Physics-Informed Neural Operators for Parameter Inference in Multi-vessel Cardiovascular Networks](https://link.springer.com/article/10.1007/s10439-026-04219-1)

- **Year/status:** 2026; peer-reviewed Annals of Biomedical Engineering
- **Inspected:** publisher excerpts
- **Use in review:** Cardiovascular network parameter inference with physics-informed operators already exists.
- **Route:** vascular

### R21. [Investigating molecular transport in the human brain from MRI with physics-informed neural networks](https://www.nature.com/articles/s41598-022-19157-w)

- **Year/status:** 2022; peer-reviewed Scientific Reports
- **Inspected:** publisher methods/discussion excerpts
- **Use in review:** Glymphatic inverse PINN applied to human MRI with finite-element comparison; convection/dispersion ambiguities remain relevant.
- **Route:** transport

### R22. [MR-AIV reveals in vivo brain-wide fluid flow with physics-informed AI](https://doi.org/10.1126/sciadv.aeb0404)

- **Year/status:** 2026; peer-reviewed Science Advances
- **Inspected:** publisher methods/limitations excerpts
- **Use in review:** Darcy-informed inference from tracer imaging exists; steady-flow and signal-proxy assumptions affect interpretation.
- **Route:** transport

### R23. [Inferring in vivo murine cerebrospinal fluid flow using artificial intelligence velocimetry with moving boundaries and uncertainty quantification](https://hajim.rochester.edu/me/sites/kelley/papers/Toscano2024.pdf)

- **Year/status:** 2024; peer-reviewed Interface Focus
- **Inspected:** author-hosted article excerpts
- **Use in review:** Moving boundaries and UQ in CSF reconstruction are established.
- **Route:** transport

### R24. [Reassessing adult surfactant replacement therapy with mechanics-informed reinforcement learning](https://doi.org/10.1371/journal.pcbi.1014629)

- **Year/status:** 2026; peer-reviewed PLOS Computational Biology; August 18
- **Inspected:** PubMed abstract and publication metadata
- **Use in review:** Airway delivery control already couples mechanics with RL; metric dependence and lack of clinical efficacy proof explicitly discussed.
- **Route:** transport

### R25. [CMINNs: Compartment Model Informed Neural Networks - Unlocking Drug Dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701831/)

- **Year/status:** 2025; peer-reviewed article, author manuscript in PMC
- **Inspected:** primary full-text abstract/introduction inspected
- **Use in review:** Fractional and time-varying PKPD PINNs are established; physiological interpretation requires identifiability checks.
- **Route:** transport

### R26. [Physics-Informed Neural Networks for Chemotherapy Pharmacokinetics: Benchmarking the Clinical Estimator and Exposing Parameter Identifiability](https://arxiv.org/abs/2606.12658)

- **Year/status:** 2026; preprint; June 10
- **Inspected:** author abstract retrieved
- **Use in review:** Analytic nonlinear least squares already poses a strong benchmark for small compartment models.
- **Route:** transport

### R27. [Hybrid learning/numerical framework for fast and robust electric field simulation in irreversible electroporation](https://doi.org/10.1016/j.cmpb.2026.109408)

- **Year/status:** 2026; peer-reviewed Computers Methods and Programs in Biomedicine
- **Inspected:** publisher abstract and methods overview
- **Use in review:** Learned field plus numerical correction in ablation planning is occupied; treatment success differs from dose-map accuracy.
- **Route:** transport

### R28. [A Neural-Operator Surrogate for Platelet Deformation Across Capillary Numbers](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467900/)

- **Year/status:** 2025; peer-reviewed Bioengineering; September 6
- **Inspected:** primary full-text excerpts
- **Use in review:** Cell-mechanics DeepONet surrogacy is established; not evidence of oxygen or clot outcome validity.
- **Route:** transport

### R29. [Deep model predictive control of gene expression in thousands of single cells](https://www.nature.com/articles/s41467-024-46361-1)

- **Year/status:** 2024; peer-reviewed Nature Communications; March 8
- **Inspected:** full-text methods/results/data statement inspected via PMC and publisher
- **Use in review:** Public perturbation data and strong existing recurrent/MPC baseline; seven randomized-input experiments, observational proxies and closed-loop logging matter.
- **Route:** cell control

### R30. [Regeneron STS Application Requirements](https://www.societyforscience.org/regeneron-sts/application-requirements/)

- **Year/status:** 2026; official program page
- **Inspected:** page opened
- **Use in review:** STS 2027 deadline November 5 2026 at 8PM ET; holistic application.
- **Route:** awards

### R31. [Grand Award Judging Criteria](https://www.societyforscience.org/isef/grand-award/criteria/)

- **Year/status:** 2026; official program page
- **Inspected:** page opened
- **Use in review:** Research, design, execution, creativity, presentation and independence assessed; no prize forecast implied.
- **Route:** awards

### R32. [Fellows Scholarship Eligibility](https://www.davidsongifted.org/gifted-programs/fellows-scholarship/eligibility/)

- **Year/status:** 2026; official program page
- **Inspected:** page opened
- **Use in review:** Expert-recognized significant completed work matters; 2027 deadline not verified from this page.
- **Route:** awards

### R33. [Editorial criteria and processes](https://www.nature.com/nature/for-authors/editorial-criteria-and-processes)

- **Year/status:** 2026; official Nature policy
- **Inspected:** official search excerpt; direct fetch blocked
- **Use in review:** Originality, scientific importance and interdisciplinary interest are required, not a named network family.
- **Route:** publication

### R34. [How to Apply for the Davidson Fellows Scholarship](https://www.davidsongifted.org/gifted-programs/fellows-scholarship/eligibility/how-to-apply/)

- **Year/status:** 2026; official program page
- **Inspected:** page opened
- **Use in review:** 2027 application announced to open fall 2026; exact deadline not established in this review.
- **Route:** awards

### R35. [Optimal experiment design for practical parameter identifiability and model discrimination](https://doi.org/10.1016/j.mbs.2026.109710)

- **Year/status:** 2026; peer-reviewed Mathematical Biosciences; September issue
- **Inspected:** publisher abstract/introduction inspected
- **Use in review:** Control-input design using profile likelihood and Pontryagin methods is a current classical competitor.
- **Route:** methods

### R36. [Predictive State Representations: A New Theory for Modeling Dynamical Systems](https://web.eecs.umich.edu/~baveja/Papers/uai2004psr.pdf)

- **Year/status:** 2004; peer-reviewed UAI; arXiv upload 2012
- **Inspected:** author-hosted abstract retrieved; direct PDF open failed
- **Use in review:** Controlled future predictions as state representations are established; latent-free prediction is not a new principle.
- **Route:** methods

### R37. [Neural operators approximate strongly continuous convex monotone semigroups](https://arxiv.org/abs/2609.02727)

- **Year/status:** 2026; preprint; September 2
- **Inspected:** abstract opened
- **Use in review:** Chernoff and envelope operators include quantitative approximation and stochastic model uncertainty; generic composition-plus-uncertainty is occupied.
- **Route:** methods

### R38. [SINGER: Stochastic Network Graph Evolving Operator for High Dimensional PDEs](https://proceedings.iclr.cc/paper_files/paper/2025/file/5b288823575bb29654b0953a251e933b-Paper-Conference.pdf)

- **Year/status:** 2025; peer-reviewed ICLR
- **Inspected:** full-text formulation inspected
- **Use in review:** Semigroup and stability structure are established operator-learning targets.
- **Route:** methods

### R39. [Advanced methods for gene network identification and noise decomposition from single-cell data](https://pmc.ncbi.nlm.nih.gov/articles/PMC11162465/)

- **Year/status:** 2024; peer-reviewed primary article; exact venue not independently checked
- **Inspected:** primary methods excerpts; direct open CAPTCHA
- **Use in review:** Rao-Blackwellized chemical-master-equation filtering is a strong non-neural comparator.
- **Route:** methods

## Stochastic and molecular biophysics

### SM01. [DeepCME: A deep learning framework for computing solution statistics of the chemical master equation](https://pmc.ncbi.nlm.nih.gov/articles/PMC8687598/)

- **Year/status:** 2021; peer-reviewed; PLoS Computational Biology
- **Inspected:** full primary manuscript and author code
- **Use in review:** Backward-equation neural solution statistics and parameter sensitivities predate new reaction-operator proposal.
- **Route:** rare_biochemical

### SM02. [Interpretable Neural Approximation of Stochastic Reaction Dynamics with Guaranteed Reliability](https://arxiv.org/html/2512.06294v1)

- **Year/status:** 2025; preprint; December 2025
- **Inspected:** full text
- **Use in review:** DeepSKA spectral approximation plus simulation correction; parameter variability and partial-observation filtering explicitly future extensions.
- **Route:** rare_biochemical

### SM03. [Neural Spline Operators for Risk Quantification in Stochastic Systems](https://arxiv.org/abs/2508.20288)

- **Year/status:** 2025; preprint version examined; venue not independently pinned
- **Inspected:** primary abstract and metadata
- **Use in review:** NeSO maps functional system dynamics to stochastic risk using constrained spline operators.
- **Route:** rare_biochemical

### SM04. [A Generalizable Physics-informed Learning Framework for Risk Probability Estimation](https://proceedings.mlr.press/v211/wang23a.html)

- **Year/status:** 2023; peer-reviewed; L4DC/PMLR 211
- **Inspected:** primary proceedings abstract and paper links
- **Use in review:** PIPE already combines physics and Monte Carlo risk estimation and gradients across conditions.
- **Route:** rare_biochemical

### SM05. [DeepONet-Based operator learning for quantifying escape dynamics and most probable transition paths in stochastic dynamical systems](https://www.sciencedirect.com/science/article/pii/S0307904X26001277)

- **Year/status:** 2026; journal article; Applied Mathematical Modelling
- **Inspected:** publisher abstract and indexed section excerpts
- **Use in review:** Parameterized escape times, probabilities and paths already include a stochastic gene-regulation example.
- **Route:** rare_biochemical

### SM06. [Rare Event Analysis via Stochastic Optimal Control](https://arxiv.org/html/2604.13213v3)

- **Year/status:** 2026; preprint; April, revised July
- **Inspected:** full text
- **Use in review:** REACT learns committors, reactive sampling and rates; appendix already extends control formulation to discrete chains.
- **Route:** rare_biochemical

### SM07. [Learning-based importance sampling via stochastic optimal control for stochastic reaction networks](https://link.springer.com/article/10.1007/s11222-023-10222-6)

- **Year/status:** 2023; peer-reviewed; Statistics and Computing
- **Inspected:** publisher article text
- **Use in review:** Neural control-based importance sampling for rare reaction events; tau-leap discretization must not be confused with exact SSA.
- **Route:** rare_biochemical

### SM08. [Control Variates for Stochastic Simulation of Chemical Reaction Networks](https://arxiv.org/abs/1905.00854)

- **Year/status:** 2019; preprint version examined
- **Inspected:** primary abstract
- **Use in review:** Moment-constraint chemical-network control variates are inexpensive relevant baselines.
- **Route:** rare_biochemical

### SM09. [Neural-network solutions to stochastic reaction networks](https://www.nature.com/articles/s42256-023-00632-6)

- **Year/status:** 2023; peer-reviewed; Nature Machine Intelligence
- **Inspected:** publisher abstract
- **Use in review:** Autoregressive neural CME solutions cover multimodality, conservation and time-dependent rates.
- **Route:** rare_biochemical

### SM10. [Tracking large chemical reaction networks and rare events by neural networks](https://arxiv.org/abs/2512.10309)

- **Year/status:** 2025; preprint; December
- **Inspected:** primary abstract
- **Use in review:** Natural-gradient variational neural CME training and rare-event enhanced sampling precede proposed generic new solver.
- **Route:** rare_biochemical

### SM11. [Approximating solutions of the Chemical Master equation using neural networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC9474291/)

- **Year/status:** 2022; peer-reviewed
- **Inspected:** indexed primary full-text excerpts
- **Use in review:** Nessie learns probability distributions from relatively few simulations; another distribution-model baseline.
- **Route:** rare_biochemical

### SM12. [Neural network aided approximation and parameter inference of non-Markovian models of gene expression](https://pmc.ncbi.nlm.nih.gov/articles/PMC8113478/)

- **Year/status:** 2021; peer-reviewed; Nature Communications
- **Inspected:** primary abstract and indexed full-text excerpts
- **Use in review:** Non-Markovian gene-expression approximation and inference are established.
- **Route:** rare_biochemical

### SM13. [A physics-informed neural SDE network for learning cellular dynamics from time-series scRNA-seq data](https://pmc.ncbi.nlm.nih.gov/articles/PMC11373338/)

- **Year/status:** 2024; peer-reviewed
- **Inspected:** primary abstract and indexed full-text excerpts
- **Use in review:** PI-SDE already uses landscape-informed neural stochastic cell dynamics.
- **Route:** cell_fate

### SM14. [Pseudodynamics+: Reconstructing Population Dynamics from Time-Resolved Single Cell Landscapes with Physics Informed Neural Networks](https://www.biorxiv.org/content/10.64898/2025.11.30.691399v1)

- **Year/status:** 2025; preprint; posted December 2
- **Inspected:** primary abstract; author code README
- **Use in review:** Population sizes and clonal data constrain growth versus state flux in a PINN model.
- **Route:** cell_fate

### SM15. [Interpretable learning of temporal cellular dynamics from single-cell data](https://pmc.ncbi.nlm.nih.gov/articles/PMC13030976/)

- **Year/status:** 2026; peer-reviewed; published March
- **Inspected:** primary abstract and introduction
- **Use in review:** NeuroVelo combines interpretable projections, neural ODEs and RNA velocity constraints.
- **Route:** cell_fate

### SM16. [Density physics-informed neural networks reveal sources of cell heterogeneity in signal transduction](https://pubmed.ncbi.nlm.nih.gov/38370126/)

- **Year/status:** 2024; peer-reviewed; online December 2023, collection February 2024
- **Inspected:** indexed primary abstract and metadata
- **Use in review:** Distribution-level PINN inverse modeling of signaling heterogeneity already exists.
- **Route:** cell_fate

### SM17. [Deep model predictive control of gene expression in thousands of single cells](https://www.nature.com/articles/s41467-024-46361-1)

- **Year/status:** 2024; peer-reviewed; Nature Communications 15:2148
- **Inspected:** full publisher text
- **Use in review:** Actual light-input and single-cell expression data; LSTM/control baselines; seven training/validation experiments; history saturation and tetA validation.
- **Route:** controlled_cells

### SM18. [Deep model predictive control of gene expression in thousands of single cells: dataset](https://zenodo.org/records/8114649)

- **Year/status:** 2023; public dataset; Zenodo v1.0.0
- **Inspected:** record plus datasets.zip and experiments.zip preview manifests; arrays not downloaded
- **Use in review:** Seven dated training-data acquisitions, input/readout arrays, and historical sine/horizon/movie/tetA control experiments verified in archive manifests.
- **Route:** controlled_cells

### SM19. [Bayesian filtering for model predictive control of stochastic gene expression in single cells](https://www.osti.gov/servlets/purl/1995686)

- **Year/status:** 2023; peer-reviewed; Physical Biology 20:055003
- **Inspected:** author manuscript
- **Use in review:** Finite-state chemical master equation plus Bayesian state estimates is a direct classical baseline for hidden-state stochastic gene control.
- **Route:** controlled_cells

### SM20. [Optogenetic actuator–ERK biosensor circuits identify MAPK network nodes that shape ERK dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC9189677/)

- **Year/status:** 2022; peer-reviewed; Molecular Systems Biology 18:e10670
- **Inspected:** full primary article
- **Use in review:** Light-input ERK experiments with pulse/molecular perturbations; existing mechanistic pathway, explicit reporter observation and Bayesian inference.
- **Route:** controlled_cells

### SM21. [Optogenetic actuator–ERK biosensor circuits identify MAPK network nodes that shape ERK dynamics: data and scripts](https://data.mendeley.com/datasets/st36dd7k23/2)

- **Year/status:** 2022; public dataset; Mendeley v2, June 6
- **Inspected:** primary dataset landing page; detailed file contents not downloaded
- **Use in review:** Public experimental data and R/Python scripts, CC BY 4.0.
- **Route:** controlled_cells

### SM22. [LFNS_optoFGFR](https://github.com/Mijan/LFNS_optoFGFR)

- **Year/status:** 2022; author software accompanying ERK study
- **Inspected:** repository README and directory listing
- **Use in review:** Mechanistic model and Bayesian likelihood-free nested-sampling inference outputs are public baseline resources.
- **Route:** controlled_cells

### SM23. [Evaluating the predictive power of combined gene expression dynamics from single cells on antibiotic survival](https://www.sciencedirect.com/org/science/article/pii/S2379507725001187)

- **Year/status:** 2025; peer-reviewed; mSystems
- **Inspected:** primary abstract
- **Use in review:** Multiple gene-expression reporter histories for survival prediction have already been tested.
- **Route:** antibiotic_persistence

### SM24. [A link between aging and persistence](https://journals.asm.org/doi/abs/10.1128/aac.01313-24)

- **Year/status:** 2025; peer-reviewed; Antimicrobial Agents and Chemotherapy
- **Inspected:** publisher abstract
- **Use in review:** Mother-machine age/pole lineage and persistence study.
- **Route:** antibiotic_persistence

### SM25. [A link between aging and persistence: data](https://datadryad.org/dataset/doi%3A10.5061/dryad.7d7wm3845)

- **Year/status:** 2025; public dataset; Dryad
- **Inspected:** primary dataset landing page and file manifest
- **Use in review:** Small public mother-machine tables for birth/division, growth, pole lineage and perturbation conditions; no new intervention evidence.
- **Route:** antibiotic_persistence

### SM26. [Lineage-dependent variations in single-cell antibiotic susceptibility reveal selective inheritance of phenotypic resistance in bacteria](https://www.nature.com/articles/s41467-025-59807-x)

- **Year/status:** 2025; peer-reviewed; Nature Communications 16:4655
- **Inspected:** publisher full text and indexed primary excerpts
- **Use in review:** Kin-dependent susceptibility and a three-state genealogical model already exist; lineage is a leakage unit.
- **Route:** antibiotic_persistence

### SM27. [Limited impact of Salmonella stress and persisters on antibiotic clearance](https://www.nature.com/articles/s41586-024-08506-6)

- **Year/status:** 2025; peer-reviewed; Nature
- **Inspected:** full publisher text
- **Use in review:** Challenges simple universality of stress/persister explanations and interpretation of survival endpoints.
- **Route:** antibiotic_persistence

### SM28. [Survival of ampicillin-treated uropathogenic Escherichia coli is independent of single-cell growth rates](https://pmc.ncbi.nlm.nih.gov/articles/PMC12864937/)

- **Year/status:** 2026; peer-reviewed
- **Inspected:** primary abstract and indexed excerpts
- **Use in review:** Single-cell slow growth is not a universal proxy for antibiotic survival.
- **Route:** antibiotic_persistence

### SM29. [Memory kernel minimization-based neural networks for discovering slow collective variables of biomolecular dynamics](https://pubmed.ncbi.nlm.nih.gov/40495006/)

- **Year/status:** 2025; peer-reviewed; Nature Computational Science 5:562–571
- **Inspected:** primary abstract, figure captions and metadata
- **Use in review:** MEMnets minimizes integrated generalized-master-equation memory bound and evaluates biomolecular collective variables.
- **Route:** thermodynamic_memory

### SM30. [Probabilistic Forecasting for Coarse-Grained Molecular Dynamics](https://pubmed.ncbi.nlm.nih.gov/42013207/)

- **Year/status:** 2026; peer-reviewed; JCTC 22:4231–4246, April online/May issue
- **Inspected:** primary abstract and indexed full-text excerpts; author repository README
- **Use in review:** Finite-history probabilistic coarse-grained dynamics tested on ensembles and kinetic observables; missing-state extrapolation and trajectory requirements limit applicability.
- **Route:** thermodynamic_memory

### SM31. [PFCG_M01 software and data links](https://gitlab.com/pak-group/pfcg_m01)

- **Year/status:** 2026; author software
- **Inspected:** repository landing and indexed README
- **Use in review:** Public implementation; README specifies complete ensemble sampling and high-frequency trajectories for the demonstrated method.
- **Route:** thermodynamic_memory

### SM32. [Data-driven construction of stochastic reduced dynamics encoded with non-Markovian features](https://arxiv.org/abs/2210.05814)

- **Year/status:** 2023; peer-reviewed; JCP; arXiv version linked
- **Inspected:** primary abstract and PubMed metadata
- **Use in review:** Latent-history reduced stochastic dynamics and generalized Langevin stability are established.
- **Route:** thermodynamic_memory

### SM33. [Learning non-Markovian physics from data](https://www.sciencedirect.com/science/article/abs/pii/S0021999120307567)

- **Year/status:** 2021; peer-reviewed; Journal of Computational Physics 428:109982
- **Inspected:** publisher abstract and introduction
- **Use in review:** GENERIC-based energy/entropy-constrained non-Markovian learning predates new memory-network proposals.
- **Route:** thermodynamic_memory

### SM34. [Implicit Transfer Operator Learning: Multiple Time-Resolution Surrogates for Molecular Dynamics](https://arxiv.org/abs/2305.18046)

- **Year/status:** 2023; peer-reviewed; NeurIPS 2023
- **Inspected:** primary abstract and venue metadata
- **Use in review:** Multiple-timescale molecular transition-distribution learning, including partial observations.
- **Route:** molecular_kinetics

### SM35. [Boltzmann priors for Implicit Transfer Operators](https://arxiv.org/abs/2410.10605)

- **Year/status:** 2025; peer-reviewed; ICLR 2025; preprint first 2024
- **Inspected:** primary abstract and metadata; venue cross-checked in author thesis
- **Use in review:** Equilibrium priors improve transition-model learning; equilibrium and kinetic guarantees must be distinguished.
- **Route:** molecular_kinetics

### SM36. [Transferable generative models bridge femtosecond to nanosecond time-step molecular dynamics](https://arxiv.org/abs/2510.07589)

- **Year/status:** 2026; peer-reviewed; Science Advances 12(15):eaed2333; preprint first 2025
- **Inspected:** primary abstract plus published author PDF at research.chalmers.se
- **Use in review:** TITO learns transferable molecular propagators across molecules and timescales, undermining broad operator novelty.
- **Route:** molecular_kinetics

### SM37. [Generative Modeling of Molecular Dynamics Trajectories](https://arxiv.org/abs/2409.17808)

- **Year/status:** 2024; peer-reviewed; NeurIPS 2024
- **Inspected:** primary abstract and official proceedings PDF
- **Use in review:** MDGen handles trajectories, transition paths, temporal upsampling and conditional molecular generation.
- **Route:** molecular_kinetics

### SM38. [Spectral Diffusion for Protein Dynamics](https://arxiv.org/abs/2607.04134)

- **Year/status:** 2026; preprint; July 5
- **Inspected:** primary abstract
- **Use in review:** DynaMode uses spectral temporal representations for physics-informed temperature-conditioned protein dynamics; flexibility metrics do not prove rates.
- **Route:** molecular_kinetics

### SM39. [Girsanov Reweighting for Uncertainty Propagation in Rare-Event Kinetics](https://arxiv.org/abs/2607.13757)

- **Year/status:** 2026; preprint; July 15, revised July 28
- **Inspected:** primary abstract
- **Use in review:** AMS plus path reweighting propagates uncertain potentials into rare-event kinetic quantities; generic kinetic UQ is not novel.
- **Route:** molecular_kinetics

### SM40. [Accelerated descriptor-free path sampling for protein-ligand binding kinetics](https://arxiv.org/abs/2607.15101)

- **Year/status:** 2026; preprint; July 16
- **Inspected:** primary abstract and metadata
- **Use in review:** Shared equivariant committor and basin-restricted bias in AIMMD target broad efficient binding kinetics; claims not independently reproduced.
- **Route:** binding_kinetics

### SM41. [Scalable emulation of protein equilibrium ensembles with generative deep learning](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/12/accepted_paper.pdf)

- **Year/status:** 2025; peer-reviewed; Science
- **Inspected:** author-hosted accepted paper
- **Use in review:** BioEmu sets strong equilibrium ensemble baseline; it is not a kinetic transition model.
- **Route:** protein_ensembles

### SM42. [mdCATH: A Large-Scale MD Dataset for Data-Driven Computational Biophysics](https://pmc.ncbi.nlm.nih.gov/articles/PMC11604666/)

- **Year/status:** 2024; peer-reviewed; Scientific Data
- **Inspected:** indexed full primary text and author repository README
- **Use in review:** 5398 domains, five temperatures and five replicas, approximately 62 ms aggregate; 1 ns saved interval limits fast-memory identification.
- **Route:** molecular_data

### SM43. [ATLAS: protein flexibility description from atomistic molecular dynamics simulations](https://pmc.ncbi.nlm.nih.gov/articles/PMC10767941/)

- **Year/status:** 2024; peer-reviewed; Nucleic Acids Research
- **Inspected:** indexed primary article text
- **Use in review:** Public triplicate 100 ns protein trajectories support flexibility analysis but do not guarantee rare-transition coverage.
- **Route:** molecular_data

### SM44. [Inexact iterative numerical linear algebra for neural network-based spectral estimation and rare-event prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC10328561/)

- **Year/status:** 2023; peer-reviewed
- **Inspected:** indexed primary full-text excerpts
- **Use in review:** Neural dynamical-Galerkin/spectral approaches are serious kinetic baselines.
- **Route:** molecular_kinetics

### SM45. [Active learning of thermodynamics–dynamics trade-off in protein condensates](https://pmc.ncbi.nlm.nih.gov/articles/PMC10775998/)

- **Year/status:** 2024; peer-reviewed; PNAS
- **Inspected:** primary abstract and indexed article excerpts
- **Use in review:** Simulation plus active learning already targets phase/mobility trade-offs and sequence design.
- **Route:** condensates

### SM46. [Prediction of phase-separation propensities of disordered proteins from sequence](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002312/)

- **Year/status:** 2025; peer-reviewed; PNAS
- **Inspected:** primary article text
- **Use in review:** CALVADOS and active learning predict phase-separation free energies and sequence effects; generic phase predictor is occupied.
- **Route:** condensates

### SM47. [Navigating protein landscapes with a machine-learned transferable coarse-grained model](https://pubmed.ncbi.nlm.nih.gov/40681718/)

- **Year/status:** 2025; peer-reviewed
- **Inspected:** primary abstract and metadata
- **Use in review:** Transferable sequence-conditioned protein coarse graining already exists.
- **Route:** protein_ensembles

### SM48. [Neural Controlled Differential Equations for Irregular Time Series](https://papers.neurips.cc/paper/2020/hash/4a5876b450b45371f6cfe5047ac8cd45-Abstract.html)

- **Year/status:** 2020; peer-reviewed; NeurIPS
- **Inspected:** official proceedings abstract
- **Use in review:** Partial observation, irregular time series and controlled neural latent dynamics are established.
- **Route:** controlled_composition_prior_art

### SM49. [Generalizing Koopman Theory to Allow for Inputs and Control](https://epubs.siam.org/doi/10.1137/16M1062296)

- **Year/status:** 2018; peer-reviewed; SIAM Journal on Applied Dynamical Systems
- **Inspected:** publisher abstract and references
- **Use in review:** Controlled nonlinear input-output operator representations predate new composition claims.
- **Route:** controlled_composition_prior_art

### SM50. [Learning Compositional Koopman Operators for Model-Based Control](https://koopman.csail.mit.edu/)

- **Year/status:** 2020; peer-reviewed; ICLR
- **Inspected:** author project page and abstract
- **Use in review:** Compositional graph-based latent Koopman control with transfer across physical parameters exists.
- **Route:** controlled_composition_prior_art

### SM51. [Modeling partially observed nonlinear dynamical systems and efficient data assimilation via discrete-time conditional Gaussian Koopman network](https://www.sciencedirect.com/science/article/pii/S004578252500461X)

- **Year/status:** 2025; peer-reviewed; Computer Methods in Applied Mechanics and Engineering
- **Inspected:** indexed publisher abstract; direct open intermittently failed
- **Use in review:** Latent Koopman models with efficient filtering already address hidden-state dynamical prediction.
- **Route:** controlled_composition_prior_art

### SM52. [KOFFI and Anabel 2.0—a new binding kinetics database and its integration in an open-source binding analysis software](https://academic.oup.com/database/article/doi/10.1093/database/baz101/5585575)

- **Year/status:** 2019; peer-reviewed; Database
- **Inspected:** publisher article abstract and sections
- **Use in review:** Public curated kinetic measurements exist; database availability does not establish homogeneous assays or trajectory labels.
- **Route:** binding_kinetics

### SM53. [Experiment-Guided Refinement of Milestoning Network](https://pubs.acs.org/doi/10.1021/acs.jctc.4c01436)

- **Year/status:** 2025; peer-reviewed; JCTC 21:1078–1088
- **Inspected:** publisher abstract and supporting-information listing
- **Use in review:** Experimental kinetic data already refine milestoning networks; model discrepancy correction is not new in general.
- **Route:** binding_kinetics

## Tissue, electrical measurements, and inverse problems

### T01. [Physics-Informed Neural Operators for Cardiac Electrophysiology](https://proceedings.mlr.press/v331/lydon26a.html)

- **Year/status:** 2026; peer-reviewed conference; L4DC/PMLR 331
- **Inspected:** publisher abstract and companion repository
- **Use in review:** Cardiac PINO propagation, rollout and resolution transfer already exist; repository uses Aliev-Panfilov simulated scenarios.
- **Route:** cardiac

### T02. [EP-PINNs: Cardiac Electrophysiology Characterisation Using Physics-Informed Neural Networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC8850959/)

- **Year/status:** 2021; peer-reviewed; Frontiers in Cardiovascular Medicine
- **Inspected:** full text inspected in search extraction
- **Use in review:** Inverse electrophysiology and spatial heterogeneity plus in-vitro optical mapping under channel blockers already demonstrated.
- **Route:** cardiac

### T03. [Physics-Informed Neural Networks for Cardiac Activation Mapping](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2020.00042/full)

- **Year/status:** 2020; peer-reviewed; Frontiers in Physics
- **Inspected:** full methods excerpt
- **Use in review:** Eikonal PINN activation/conduction mapping already includes uncertainty and active sampling.
- **Route:** cardiac

### T04. [Experimental Data and Geometric Analysis Repository—EDGAR](https://www.ecg-imaging.org/edgar-database)

- **Year/status:** 2015; peer-reviewed paper plus maintained official dataset catalogue
- **Inspected:** official catalogue inspected; individual datasets not downloaded
- **Use in review:** Cardiac/body surface potentials and geometries; mix of experimental and simulated datasets; free registration may be required.
- **Route:** cardiac

### T05. [Neural Network Differential Equations For Ion Channel Modelling](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371386/)

- **Year/status:** 2021; peer-reviewed; Frontiers in Physiology
- **Inspected:** full methods/results/discussion excerpts
- **Use in review:** Full and discrepancy neural ODE gating models already predict unseen protocols and expose poor excitation failures.
- **Route:** ion_channels

### T06. [Learning Hybrid Biophysical Neuron Models with Neural ODEs](https://arxiv.org/abs/2606.16693)

- **Year/status:** 2026; preprint; arXiv submitted 15 June 2026
- **Inspected:** abstract and metadata only
- **Use in review:** Structured learned steady-state/time-constant kinetics, missing currents, and neuronal model reduction are already claimed.
- **Route:** ion_channels

### T07. [Evaluating the predictive accuracy of ion-channel models using data from multiple experimental designs](https://pmc.ncbi.nlm.nih.gov/articles/PMC11904619/)

- **Year/status:** 2025; peer-reviewed; Philosophical Transactions A 383:20240211
- **Inspected:** extensive fulltext search excerpts; direct page intermittently blocked
- **Use in review:** Multi-protocol hERG validation and model discrepancies; eight stringent-QC wells; paired pre/post blocker protocol collection.
- **Route:** ion_channels

### T08. [Rapid Characterization of hERG Channel Kinetics I: Using an Automated High-Throughput System](https://pmc.ncbi.nlm.nih.gov/articles/PMC6990155/)

- **Year/status:** 2019; peer-reviewed; Biophysical Journal 117:2438-2454
- **Inspected:** fulltext excerpts plus companion repository README
- **Use in review:** 124 cell-specific hERG models validated against eight other protocols; hierarchical Bayesian variability already used.
- **Route:** ion_channels

### T09. [Optimal experimental designs for characterising ion channel gating by filling the phase-voltage space of model dynamics](https://doi.org/10.1080/29937574.2024.2375494)

- **Year/status:** 2024; peer-reviewed; Mathematics in Medical and Life Sciences
- **Inspected:** publisher search excerpts and official source repository
- **Use in review:** Phase-voltage state-space filling protocol design exists; compare it rather than claiming generic active protocol novelty.
- **Route:** ion_channels

### T10. [Resolving Artifacts in Voltage-Clamp Experiments with Computational Modeling: An Application to Fast Sodium Current Recordings](https://doi.org/10.1002/advs.202500691)

- **Year/status:** 2025; peer-reviewed; Advanced Science 12:e00691
- **Inspected:** author institution summary and deposited PDF excerpts
- **Use in review:** Physical artifact modeling with electrical model-cell validation is an established competitor to learned artifact correction.
- **Route:** ion_channels

### T11. [Multi-laboratory comparisons of manual patch clamp hERG data generated using standardized protocols and following ICH S7B Q&A 2.1 best practices](https://www.nature.com/articles/s41598-025-15761-8)

- **Year/status:** 2025; peer-reviewed; Scientific Reports 15:29995; 16 August 2025
- **Inspected:** full methods/results/discussion search excerpts
- **Use in review:** Five laboratories and 28 drugs reveal persistent site variability; article makes original waveforms available at OSF a6k5t.
- **Route:** ion_channels

### T12. [Electrophysiological characterization of the hERG R56Q LQTS variant and targeted rescue by the activator RPR260243](https://github.com/CardiacModelling/R56Q-modelling)

- **Year/status:** 2021; peer-reviewed; Journal of General Physiology 153:e202112923
- **Inspected:** official companion repository README fully inspected; paper cited there
- **Use in review:** Public 37C HEK-cell WT/mutant protocol-separated traces and fitting code; drug-condition completeness needs file audit.
- **Route:** ion_channels

### T13. [Identifying Heterogeneous Micromechanical Properties of Biological Tissues via Physics-Informed Neural Networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC11747890/)

- **Year/status:** 2025; peer-reviewed; Small Methods 9:e2400620; online 1 August 2024
- **Inspected:** full text inspected, especially problem setup and inverse-FEA comparison
- **Use in review:** Tissue-pattern elasticity examples use assumed moduli and FEM-generated strain; reported adjoint baseline terminated after divergence.
- **Route:** tissue_mechanics

### T14. [Physics-Informed Neural Operators for Tissue Elasticity Reconstruction](https://papers.miccai.org/miccai-2025/0699-Paper2595.html)

- **Year/status:** 2025; peer-reviewed; MICCAI 2025
- **Inspected:** official abstract/code link
- **Use in review:** Amortized inverse tissue elasticity operator already tested on box and abdominal simulations; code MRE-Hyper.
- **Route:** tissue_mechanics

### T15. [Heterogeneous peridynamic neural operators: Discover biotissue constitutive law and microstructure from digital image correlation measurements](https://www.aimsciences.org/article/doi/10.3934/fods.2024041?viewType=HTML)

- **Year/status:** 2025; peer-reviewed; Foundations of Data Science 7:226-270; early access September 2024
- **Inspected:** publisher detailed abstract and table/PDF excerpts
- **Use in review:** Experimental DIC constitutive and fiber inference with momentum/objectivity constraints and independent polarized imaging comparison.
- **Route:** tissue_mechanics

### T16. [Neural operators solve inverse problems for constitutive model discovery](https://arxiv.org/abs/2607.15049)

- **Year/status:** 2026; preprint; arXiv submitted 16 July 2026
- **Inspected:** abstract only
- **Use in review:** PANO/CANO map displacement and reaction forces to physically admissible strain-energy functions; direct novelty collision.
- **Route:** tissue_mechanics

### T17. [Hyperelastic constitutive model discovery with differentiable finite elements and structure-preserving neural networks](https://link.springer.com/article/10.1007/s00466-026-02850-2)

- **Year/status:** 2026; peer-reviewed; Computational Mechanics; 6 September 2026
- **Inspected:** publisher abstract/introduction excerpt
- **Use in review:** Differentiable FEM constitutive discovery from partial and boundary-only displacement plus reaction-force observations.
- **Route:** tissue_mechanics

### T18. [Identifiability of tissue material parameters from uniaxial tests using multi-start optimization](https://doi.org/10.1016/j.actbio.2021.01.006)

- **Year/status:** 2021; peer-reviewed; Acta Biomaterialia 123:197-207
- **Inspected:** abstract and publisher preview
- **Use in review:** Excellent stress-stretch fits do not guarantee identifiable tissue material parameters; lateral strains only partly resolve ambiguity.
- **Route:** tissue_mechanics

### T19. [Physics-Informed Neural Networks for Tissue Elasticity Reconstruction in Magnetic Resonance Elastography](https://pmc.ncbi.nlm.nih.gov/articles/PMC11141115/)

- **Year/status:** 2023; peer-reviewed conference paper; author manuscript in PMC
- **Inspected:** full methods excerpts and data availability search
- **Use in review:** Dual PINNs and anatomy-informed loss evaluated on simulations and patient liver MRE; public raw-data access not verified.
- **Route:** tissue_mechanics

### T20. [A variational method for image-based inference of internal stress in epithelial tissues](https://pmc.ncbi.nlm.nih.gov/articles/PMC7989596/)

- **Year/status:** 2020; peer-reviewed; Physical Review X 10:011072
- **Inspected:** full methods/results excerpts
- **Use in review:** VMSI jointly constrains geometry and force balance, with Drosophila imaging and open tissueAnalysisSuite code.
- **Route:** morphogenesis

### T21. [ForSys: Non-invasive stress inference from time-lapse microscopy](https://pmc.ncbi.nlm.nih.gov/articles/PMC12556342/)

- **Year/status:** 2025; peer-reviewed; iScience 28:113685; online 3 October 2025
- **Inspected:** full methods/data-availability excerpts; direct page intermittently blocked
- **Use in review:** Dynamic overdamped force inference and zebrafish applications; code public, article data on request.
- **Route:** morphogenesis

### T22. [A computational pipeline for spatial mechano-transcriptomics](https://www.nature.com/articles/s41592-025-02618-1)

- **Year/status:** 2025; peer-reviewed; Nature Methods 22:737-750; 17 March 2025
- **Inspected:** extensive full methods/results/discussion excerpts
- **Use in review:** Spatial transcriptomics plus VMSI with spatial-confounding control, public Zenodo data/code, three regions from two analyzed embryos.
- **Route:** morphogenesis

### T23. [Biologically-informed neural networks guide mechanistic modeling from sparse experimental data](https://pmc.ncbi.nlm.nih.gov/articles/PMC7732115/)

- **Year/status:** 2020; peer-reviewed; PLOS Computational Biology 16:e1008462
- **Inspected:** fulltext excerpts and official code/data repository
- **Use in review:** BINNs learn diffusion, growth and delayed response terms from real scratch-assay data; public jlager/BINNs.
- **Route:** cell_migration

### T24. [Practical parameter identifiability for spatio-temporal models of cell invasion](https://pmc.ncbi.nlm.nih.gov/articles/PMC7115235/)

- **Year/status:** 2020; peer-reviewed paper in PMC
- **Inspected:** abstract/fulltext search excerpts
- **Use in review:** Practical identifiability of scratch-assay reaction-diffusion models is already studied with profile likelihood.
- **Route:** cell_migration

### T25. [Physics-Informed Neural Networks for Biological 2D+t Reaction-Diffusion Systems](https://arxiv.org/abs/2604.18548)

- **Year/status:** 2026; preprint; arXiv April 2026
- **Inspected:** abstract only
- **Use in review:** 2D+t BINN and symbolic discovery from experimental lung-cancer microscopy is already claimed.
- **Route:** cell_migration

### T26. [Quantifying tissue growth, shape and collision via continuum models and Bayesian inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC10354467/)

- **Year/status:** 2023; peer-reviewed paper in PMC
- **Inspected:** fulltext excerpts
- **Use in review:** Bayesian inference and practical identifiability of Fisher/Porous-Fisher tissue growth and collision are prior art.
- **Route:** cell_migration

### T27. [Personalized predictions of Glioblastoma infiltration: Mathematical models, Physics-Informed Neural Networks and multimodal scans](https://doi.org/10.1016/j.media.2024.103423)

- **Year/status:** 2025; peer-reviewed; Medical Image Analysis 101:103423
- **Inspected:** publisher abstract and methods/results preview
- **Use in review:** 3D tumor growth PINN calibration from single snapshots and multimodal observations already exists.
- **Route:** tumor

### T28. [Individualizing glioma radiotherapy planning by optimization of a data and physics-informed discrete loss](https://www.nature.com/articles/s41467-025-60366-4)

- **Year/status:** 2025; peer-reviewed; Nature Communications 16:5982; 1 July 2025
- **Inspected:** fulltext inspected including data availability
- **Use in review:** GliODIL uses soft discrete physics/data constraints; public 152-patient cohort including 58 pre-treatment PET scans and recurrence.
- **Route:** tumor

### T29. [PREDICT-GBM: A multicenter platform advancing personalized glioblastoma radiotherapy planning](https://www.nature.com/articles/s41746-026-03194-0)

- **Year/status:** 2026; peer-reviewed; npj Digital Medicine 9:686; 9 September 2026
- **Inspected:** fulltext inspected including dataset and nnU-Net split details
- **Use in review:** 243-patient multicenter platform with geometric recurrence coverage, nnU-Net and physical comparators; pooled folds stratify centers.
- **Route:** tumor

### T30. [Zero-shot learning enables instant denoising and super-resolution in optical fluorescence microscopy](https://www.nature.com/articles/s41467-024-48575-9)

- **Year/status:** 2024; peer-reviewed; Nature Communications
- **Inspected:** publisher methods/abstract excerpts
- **Use in review:** Physics-based zero-shot fluorescence restoration already exists; generic restoration is crowded.
- **Route:** microscopy

### T31. [A foundation model for multi-task cross-distribution restoration of fluorescence microscopy images](https://www.nature.com/articles/s41467-026-70307-4)

- **Year/status:** 2026; peer-reviewed; Nature Communications; 10 March 2026
- **Inspected:** publisher metadata and abstract only
- **Use in review:** Cross-distribution fluorescence restoration foundation-model prior art further raises the baseline.
- **Route:** microscopy

### T32. [Modeling of 2D diffusion processes based on microscopy data: parameter estimation and practical identifiability analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC3750519/)

- **Year/status:** 2013; peer-reviewed paper in PMC
- **Inspected:** abstract and full methods excerpts
- **Use in review:** Image-noise likelihood, PDE-constrained estimation, and diffusion profile likelihood predate PINNs.
- **Route:** microscopy

### T33. [Parameter estimation and inference for stochastic reaction-diffusion systems: application to morphogenesis in D. melanogaster](https://pmc.ncbi.nlm.nih.gov/articles/PMC2848629/)

- **Year/status:** 2010; peer-reviewed; BMC Systems Biology
- **Inspected:** full abstract, identifiability and conclusions excerpts
- **Use in review:** Bayesian Bicoid reaction-diffusion inference already reveals scale/correlation ambiguities and approximate UQ limitations.
- **Route:** morphogen

### T34. [Design of Turing Systems with Physics-Informed Neural Networks](https://arxiv.org/abs/2211.13464)

- **Year/status:** 2022; peer-reviewed; IEEE SSCI 2022; preprint version inspected
- **Inspected:** abstract; proceedings status corroborated by conference reference
- **Use in review:** PINN inverse stationary-pattern parameter design with multiple compatible alternatives is established.
- **Route:** morphogen

### T35. [Key Features of Turing Systems are Determined Purely by Network Topology](https://doi.org/10.1103/PhysRevX.8.021071)

- **Year/status:** 2018; peer-reviewed; Physical Review X 8:021071
- **Inspected:** publisher abstract and author-deposited PDF excerpt
- **Use in review:** Strong analytical topology-based baselines exist for pattern-forming reaction networks.
- **Route:** morphogen

### TD01. [hERGRapidCharacterisation source and data repository](https://github.com/CardiacModelling/hERGRapidCharacterisation)

- **Year/status:** 2019; official companion code/data
- **Inspected:** README and directory listing inspected; traces not downloaded
- **Use in review:** Processed protocol/cell CSVs, voltage waveform files, QC, temperature modules; raw subset only for named staircase recording.
- **Route:** ion_channels

### TD02. [BINNs source and data repository](https://github.com/jlager/BINNs)

- **Year/status:** 2020; official companion code/data
- **Inspected:** README and directory listing inspected
- **Use in review:** Experimental cell-migration and simulated Fisher-KPP datasets, notebooks, modules and pretrained weights.
- **Route:** cell_migration

### TD03. [PREDICT-GBM dataset](https://huggingface.co/datasets/LZimmer/PREDICT-GBM)

- **Year/status:** 2026; official companion public dataset
- **Inspected:** dataset page resolved; files not downloaded
- **Use in review:** Repository availability verified; clinical independent-patient and center manifest audit still required.
- **Route:** tumor

### TD04. [GliODIL dataset](https://huggingface.co/datasets/m1balcerak/GliODIL)

- **Year/status:** 2025; official companion public dataset
- **Inspected:** dataset page resolved; files not downloaded
- **Use in review:** Public image-derived tumor/tissue/PET data; overlap with PREDICT must be checked before combined splitting.
- **Route:** tumor

### TD05. [Space-filling optimal experimental designs for measuring ion channel kinetics](https://github.com/CardiacModelling/space-filling-designs)

- **Year/status:** 2024; official companion code
- **Inspected:** README inspected
- **Use in review:** CMA-ES phase-voltage space-filling protocols, existing comparators and identifiability results.
- **Route:** ion_channels

## Active matter, microbial systems, and metabolism

### AE01. [Machine learning active-nematic hydrodynamics](https://doi.org/10.1073/pnas.2016708118)

- **Year/status:** 2021; peer-reviewed, PNAS
- **Inspected:** Full primary text indexed; code public; some study data upon request
- **Use in review:** Neural inference of spatial activity and elastic parameters and forecasting already demonstrated on active-nematic experiments.
- **Route:** active_nematics

### AE02. [Data-Driven Discovery of Active Nematic Hydrodynamics](https://doi.org/10.1103/PhysRevLett.129.258001)

- **Year/status:** 2022; peer-reviewed, Physical Review Letters
- **Inspected:** Author-hosted full published PDF and arXiv inspected; actnempy repository public
- **Use in review:** Sparse PDE discovery from experimental director and velocity fields is existing prior art.
- **Route:** active_nematics

### AE03. [Physically informed data-driven modeling of active nematics](https://doi.org/10.1126/sciadv.abq6120)

- **Year/status:** 2023; peer-reviewed, Science Advances
- **Inspected:** Primary full text indexed in PMC; direct PMC open intermittently challenged
- **Use in review:** SPIDER obtains parsimonious physical relations from experiments; inferred dynamics differ from conventional assumed models.
- **Route:** active_nematics

### AE04. [Learning fast, accurate, and stable closures of a kinetic theory of an active fluid](https://doi.org/10.1016/j.jcp.2024.112869)

- **Year/status:** 2024; peer-reviewed, Journal of Computational Physics
- **Inspected:** Publisher abstract/indexed excerpts and primary arXiv2308.06675 inspected
- **Use in review:** Invariant inputs and learned active-fluid closures are existing prior art.
- **Route:** active_nematics

### AE05. [Tailoring interactions between active nematic defects with reinforcement learning](https://doi.org/10.1039/D5SM00063G)

- **Year/status:** 2025; peer-reviewed, Soft Matter
- **Inspected:** Publisher full text
- **Use in review:** Model-free reinforcement learning already controls active nematic fields in the studied model.
- **Route:** active_nematics

### AE06. [A computational pipeline for spatial mechano-transcriptomics](https://www.nature.com/articles/s41592-025-02618-1)

- **Year/status:** 2025; peer-reviewed, Nature Methods
- **Inspected:** Publisher full text
- **Use in review:** Force inference coupled to spatial transcriptomics is established; synthetic known-force validation is not independent experimental force ground truth.
- **Route:** force_inference

### AE07. [The actin cortex acts as a mechanical memory of morphology in confined migrating cells](https://www.nature.com/articles/s41567-025-02980-z)

- **Year/status:** 2025; peer-reviewed, Nature Physics
- **Inspected:** Publisher preview; full author-deposited PDF fetched and text-extracted; raw data and code upon request
- **Use in review:** Geometry and biochemical perturbations demonstrate cortical mechanical memory; strongest relevant raw data access is conditional.
- **Route:** mechanomemory

### AE08. [Cell–matrix feedback controls stretch-induced cellular memory and fibroblast activation](https://doi.org/10.1073/pnas.2322762122)

- **Year/status:** 2025; peer-reviewed, PNAS
- **Inspected:** Primary full text indexed in PMC
- **Use in review:** Stretch-induced fibroblast memory and matrix-mediated dependence on loading already have mechanistic experimental/modeling evidence.
- **Route:** mechanomemory

### AE09. [A machine learning framework for predicting and modulating condition-dependent protein phase separation](https://www.nature.com/articles/s41467-026-76248-2)

- **Year/status:** 2026; peer-reviewed, Nature Communications; published 31 July 2026
- **Inspected:** Publisher full text; model/data release linked, files not audited
- **Use in review:** LLPSense already combines protein embeddings with physicochemical conditions and experimental validation.
- **Route:** condensates

### AE10. [Prediction of phase-separation propensities of disordered proteins from sequence](https://doi.org/10.1073/pnas.2417920122)

- **Year/status:** 2025; peer-reviewed, PNAS
- **Inspected:** PubMed primary abstract/figures inspected
- **Use in review:** Coarse-grained simulations plus active learning predict phase free energy/saturation concentration and were validated on new proteins.
- **Route:** condensates

### AE11. [Automated navigation of condensate phase behavior with active machine learning](https://www.nature.com/articles/s41467-025-64617-2)

- **Year/status:** 2025; peer-reviewed, Nature Communications
- **Inspected:** Publisher full text; full confocal corpus available only upon request
- **Use in review:** Automated active phase mapping exists; standardized snapshot measurements should not be treated as a rich dynamics dataset.
- **Route:** condensates

### AE12. [PhaseTransfer: A transfer learning framework for efficient phase diagram mapping](https://www.nature.com/articles/s41524-026-02154-2)

- **Year/status:** 2026; peer-reviewed, npj Computational Materials; May 2026
- **Inspected:** Publisher full text
- **Use in review:** Locally weighted transfer and active learning of phase diagrams, including experimental validation, already exist.
- **Route:** condensates

### AE13. [Extended pseudo-spectral physics-informed neural networks for phase-field models](https://arxiv.org/abs/2606.24660)

- **Year/status:** 2026; preprint; arXiv posted June 2026
- **Inspected:** Primary arXiv abstract; indexed PDF excerpt
- **Use in review:** Recent phase-field PINN numerical/constitutive-inference prior art; not treated as established experimental biology.
- **Route:** condensates

### AE14. [Protein pattern morphology and dynamics emerging from effective interfacial tension](https://www.nature.com/articles/s41567-025-03101-6)

- **Year/status:** 2025; peer-reviewed, Nature Physics
- **Inspected:** Publisher full text and PDF indexed
- **Use in review:** Effective interface laws and Turing foam morphology/coarsening already established; microscopic branch stabilization remains a stated challenge.
- **Route:** reaction_diffusion

### AE15. [Physics-guided curriculum learning for the identification of reaction-diffusion dynamics from partial observations](https://arxiv.org/abs/2601.17382)

- **Year/status:** 2026; preprint; arXiv posted 24 January 2026
- **Inspected:** Primary arXiv page inspected
- **Use in review:** CLIP directly targets partial-observation parameter/state inference and includes Min dynamics.
- **Route:** reaction_diffusion

### AE16. [Optogenetic patterning generates multi-strain biofilms with spatially distributed antibiotic resistance](https://www.nature.com/articles/s41467-024-53546-1)

- **Year/status:** 2024; peer-reviewed, Nature Communications
- **Inspected:** Publisher full text; public confocal deposit and GitHub tree independently verified
- **Use in review:** Patterned dose-response/time imaging and biophysical cross-protection model exist; fluorescence misses anaerobic depth and later background interferes.
- **Route:** spatial_microbes

### AE17. [S-BIAD1341: Multipattern biofilm lithography confocal image data](https://www.ebi.ac.uk/biostudies/BioImages/studies/S-BIAD1341)

- **Year/status:** 2024; primary public dataset, BioImage Archive
- **Inspected:** Study API, info endpoint, and file manifest fetched successfully; image contents not downloaded
- **Use in review:** 348 files, 116687598636 bytes, 162 raw timelapse files in six groups of 27; explicit dose and replicate labels; projections are duplicates of biological samples.
- **Route:** spatial_microbes

### AE18. [Spatial population dynamics of bacterial colonies with social antibiotic resistance](https://www.pnas.org/doi/10.1073/pnas.2417065122)

- **Year/status:** 2025; peer-reviewed, PNAS
- **Inspected:** Publisher full text; Zenodo listing separately inspected
- **Use in review:** Experimental spatial protection under changing initial composition/density/dose, with stochastic lattice/PDE model; cell-associated rather than secreted enzyme.
- **Route:** spatial_microbes

### AE19. [Simulation code associated with Spatial population dynamics of bacterial colonies with social antibiotic resistance](https://zenodo.org/records/14226310)

- **Year/status:** 2024; primary public code deposit, Zenodo
- **Inspected:** Live API file listing inspected
- **Use in review:** Six deposited files contain simulators, printing object and readme; no raw experimental microscopy files in this record.
- **Route:** spatial_microbes

### AE20. [Spatially structured exchange of metabolites enhances bacterial survival and resilience in biofilms](https://www.nature.com/articles/s41467-024-51940-3)

- **Year/status:** 2024; peer-reviewed, Nature Communications
- **Inspected:** Publisher primary text indexed; raw repository not verified
- **Use in review:** Spatial metabolic exchange and antibiotic tolerance measured in microfluidic biofilms; biological model should not assume protection is only drug degradation.
- **Route:** spatial_microbes

### AE21. [Inverse analysis of material parameters in coupled multi-physics biofilm models](https://doi.org/10.1186/s40323-022-00220-0)

- **Year/status:** 2022; peer-reviewed, Advanced Modeling and Simulation in Engineering Sciences
- **Inspected:** Publisher full text
- **Use in review:** Classical Levenberg–Marquardt shape-based inverse biofilm analysis and parameter compensation are known.
- **Route:** spatial_microbes

### AE22. [AI-aided geometric design of anti-infection catheters](https://doi.org/10.1126/sciadv.adj1741)

- **Year/status:** 2024; peer-reviewed, Science Advances; 3 January 2024
- **Inspected:** Primary full article indexed in PMC; author-hosted published PDF verified; public CaltechData code deposit linked
- **Use in review:** Geometry-aware FNO-assisted anti-infection device design already occupies a superficially attractive operator application.
- **Route:** transport

### AE23. [dAMN: a genome-scale neural-mechanistic hybrid model to predict bacterial growth dynamics](https://doi.org/10.1093/bioinformatics/btag230)

- **Year/status:** 2026; peer-reviewed, Bioinformatics; May 2026
- **Inspected:** PubMed primary abstract; public implementation README and data file tree inspected
- **Use in review:** Neural plus stoichiometric temporal growth prediction with lag phases and unseen media is direct prior art.
- **Route:** metabolic_dynamics

### AE24. [dAMN reference implementation and datasets](https://github.com/brsynth/dAMN-main-release)

- **Year/status:** 2026; primary public code/data repository
- **Inspected:** Live GitHub API README and recursive tree fetched
- **Use in review:** OD-only versus measured-metabolite data distinguished; media, growth, small Millard concentration datasets and SBML files present.
- **Route:** metabolic_dynamics

### AE25. [Accurate prediction of gene deletion phenotypes with Flux Cone Learning](https://www.nature.com/articles/s41467-025-63436-9)

- **Year/status:** 2025; peer-reviewed, Nature Communications
- **Inspected:** Publisher full text
- **Use in review:** Learning deletion phenotypes from samples of the feasible flux geometry is established.
- **Route:** metabolic_dynamics

### AE26. [Flows on convex polytopes](https://arxiv.org/abs/2503.10232)

- **Year/status:** 2025; arXiv preprint; journal status not independently established
- **Inspected:** Primary arXiv abstract inspected
- **Use in review:** Normalizing flows over constrained polytopes with metabolic-flux motivation preempt generic supported-flux-distribution learning.
- **Route:** metabolic_dynamics

### AE27. [Fast uncertainty quantification for dynamic flux balance analysis using non-smooth polynomial chaos expansions](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1007308)

- **Year/status:** 2019; peer-reviewed, PLOS Computational Biology; 30 August 2019
- **Inspected:** Primary full article indexed; publisher opened for metadata
- **Use in review:** Classical fast dFBA uncertainty propagation predates new neural uncertainty proposals.
- **Route:** metabolic_dynamics

### AE28. [Learning ecosystem-scale dynamics from microbiome data with MDSINE2](https://www.nature.com/articles/s41564-025-02112-6)

- **Year/status:** 2025; peer-reviewed, Nature Microbiology; 9 September 2025
- **Inspected:** Publisher/PMC full text; public repository readme; underlying count tables not downloaded
- **Use in review:** Bayesian measurement-aware perturbation dynamics/module learning already exist; leave-mouse-out evaluation is within human-donor-derived cohorts.
- **Route:** microbial_ecology

### AE29. [Inferring Resource Competition in Microbial Communities from Time Series](https://doi.org/10.1103/8gkj-rdzy)

- **Year/status:** 2025; peer-reviewed, PRX Life; 30 June 2025
- **Inspected:** Publisher abstract
- **Use in review:** Temporal spectral methods infer resource-competition structure and are a necessary simple baseline against neural resource inference.
- **Route:** microbial_ecology

### AE30. [Cilia.io: Computer vision and machine learning reveal spatial patterns of cilia beating dynamics in the spinal cord](https://pmc.ncbi.nlm.nih.gov/articles/PMC12710753/)

- **Year/status:** 2025; preprint; December 2025; peer-reviewed version not verified
- **Inspected:** Primary preprint full text indexed in PMC
- **Use in review:** ML waveform quantification and genetic-perturbation analysis already exist; paired physical flow/rheology benchmark was not verified.
- **Route:** transport

## Additional coverage: immunity, mechanics, and calcium

### I01. [Progressive enhancement of kinetic proofreading in T cell antigen discrimination from receptor activation to DAG generation](https://pmc.ncbi.nlm.nih.gov/articles/PMC9536835/)

- **Year/status:** 2022; peer-reviewed; eLife
- **Inspected:** full methods/data-availability search excerpts; companion repository inspected
- **Use in review:** Public per-cell occupancy, ligand half-life and reporter outputs plus tracked reporter lifetimes; binding start is not precisely controlled.
- **Route:** immune_mechanics

### I02. [Mechanical forces impair antigen discrimination by reducing differences in T-cell receptor/peptide-MHC off-rates](https://pmc.ncbi.nlm.nih.gov/articles/PMC10068313/)

- **Year/status:** 2023; peer-reviewed; EMBO Journal 42:e111841
- **Inspected:** primary fulltext search excerpts and author manuscript excerpts; direct PMC intermittently blocked
- **Use in review:** Force-dependent off-rate and kinetic proofreading analysis supports impaired discrimination in the studied systems; not a universal cross-assay statement.
- **Route:** immune_mechanics

### I03. [Catch bond models may explain how force amplifies TCR signaling and antigen discrimination](https://www.nature.com/articles/s41467-023-38267-1)

- **Year/status:** 2023; peer-reviewed; Nature Communications 14:2616
- **Inspected:** full model/data-availability excerpts; official GitHub data/code directory inspected
- **Use in review:** Existing catch-bond models and summarized multi-lab force-lifetime data are direct baselines; different assays should not be pooled uncritically.
- **Route:** immune_mechanics

### I04. [CD4+T-cells create a stable mechanical environment for force-sensitive TCR:pMHC interactions](https://www.nature.com/articles/s41467-025-62104-2)

- **Year/status:** 2025; peer-reviewed; Nature Communications 16:7577; 15 August 2025
- **Inspected:** full methods/results/data-availability excerpts
- **Use in review:** Single-molecule force/lifetime measurements with distinct force-registration conditions provide an empirical immune-mechanics resource.
- **Route:** immune_mechanics

### I05. [Data related to CD4+ T-cells create a stable mechanical environment for force-sensitive TCR:pMHC interactions](https://researchdata.tuwien.ac.at/records/y5yw4-ggn77)

- **Year/status:** 2025; official open dataset; corrected version 1.0.1; 25 August 2025
- **Inspected:** README and complete file manifest inspected; files not downloaded
- **Use in review:** 551.4 GiB total includes raw images, 24.0 GiB processed force data and 176.3 MiB lifetime data; original version omitted force archive.
- **Route:** immune_mechanics

### I06. [Light-Induced Nanoscale Deformation in Azobenzene Thin Film Triggers Rapid Intracellular Ca2+ Increase via Mechanosensitive Cation Channels](https://doi.org/10.1002/advs.202206190)

- **Year/status:** 2023; peer-reviewed; Advanced Science 10:e2206190
- **Inspected:** author-institution metadata and deposited primary PDF excerpts
- **Use in review:** Light-responsive substrate deformation induces measured calcium responses; existing analysis/model provides a classical starting point.
- **Route:** mechanosensitive_channels

### I07. [Light-induced nanoscale deformation in azobenzene thin film triggers rapid intracellular Ca2+ increase via mechanosensitive cation channels: dataset](https://zenodo.org/records/8215150)

- **Year/status:** 2023; official dataset; record created August 2023; displayed publication date October 2022
- **Inspected:** README and file manifest inspected; files not downloaded
- **Use in review:** 46.2 GB with raw MDCK calcium imaging, AFM/DHM deformation, analysis code and model-fit archive; stimulus after ten frames, 1.23 seconds/frame.
- **Route:** mechanosensitive_channels

### I08. [State-dependent binding of the wedge domain controls inactivation of the mechanosensitive ion channel PIEZO1](https://www.nature.com/articles/s41467-026-76927-0)

- **Year/status:** 2026; peer-reviewed; Nature Communications 17:9057; 26 August 2026
- **Inspected:** full publisher page, methods and data availability inspected
- **Use in review:** Mutagenesis and mechanical stimulation with current/calcium/structural observations; XLSX source data linked but raw-waveform completeness unverified.
- **Route:** mechanosensitive_channels

### I09. [Quantifying a light-induced energetic change in bacteriorhodopsin by force spectroscopy](https://doi.org/10.1073/pnas.2313818121)

- **Year/status:** 2024; peer-reviewed; PNAS 121:e2313818121
- **Inspected:** primary NIST author page and deposited paper excerpts
- **Use in review:** Light perturbation, mutant and pH comparisons probe membrane-protein energetics and dynamics.
- **Route:** force_spectroscopy

### I10. [Data: Quantifying a light-induced energetic change in bacteriorhodopsin by force spectroscopy](https://datadryad.org/dataset/doi:10.5061/dryad.z08kprrm1)

- **Year/status:** 2024; official Dryad dataset
- **Inspected:** README and file descriptions inspected; files not downloaded
- **Use in review:** Figure-associated CSVs include time/contour-length data for identified molecules; completeness of per-molecule trial archive still unverified.
- **Route:** force_spectroscopy

### I11. [Quantitative and Predictive Folding Models from Limited Single-Molecule Data Using Simulation-Based Inference](https://doi.org/10.1103/yltb-6jkj)

- **Year/status:** 2026; peer-reviewed; Physical Review Letters 137:088402; online 19 August 2026, issue 21 August
- **Inspected:** publisher abstract and references inspected; code/data deposit identified but retrieval failed
- **Use in review:** Physics-based deep SBI already jointly estimates landscape, diffusion and linker/instrument uncertainty from short force traces; current model assumes 1D Markov dynamics.
- **Route:** force_spectroscopy

### I12. [Model-based Bayesian inference of neural activity and connectivity from all-optical interrogation of a neural circuit](https://papers.nips.cc/paper_files/paper/2017/hash/f80bf05527157a8c2a7bb63b22f49aaa-Abstract.html)

- **Year/status:** 2017; peer-reviewed; NeurIPS 2017
- **Inspected:** official abstract and conference PDF excerpts
- **Use in review:** Joint activity/connectivity posterior under optogenetic perturbation already accounts for common inputs, off-target effects and photostimulation artifacts.
- **Route:** calcium_neural

### I13. [A database and deep learning toolbox for noise-optimized, generalized spike inference from calcium imaging](https://www.nature.com/articles/s41593-021-00895-5)

- **Year/status:** 2021; peer-reviewed; Nature Neuroscience 24:1324-1337
- **Inspected:** publisher abstract/data availability plus official Cascade repository inspected
- **Use in review:** CASCADE supplies paired electrical/calcium ground truth and noise-adapted learned inference; repository records historical ground-truth corrections.
- **Route:** calcium_neural

### I14. [Spike inference from calcium imaging data acquired with GCaMP8 indicators](https://www.nature.com/articles/s41592-026-03183-x)

- **Year/status:** 2026; peer-reviewed; Nature Methods; 27 July 2026
- **Inspected:** extensive full methods/results/data availability excerpts
- **Use in review:** Indicator linearity and domain adaptation already evaluated with CASCADE, OASIS and tuned MLSpike; public paired spike/calcium data.
- **Route:** calcium_neural

### I15. [Data: Reactivation of memory-associated neurons induces downstream suppression of competing neuronal populations](https://datadryad.org/dataset/doi:10.5061/dryad.xsj3tx9q0)

- **Year/status:** 2025; official Dryad dataset; 7 May 2025
- **Inspected:** complete README and file manifest inspected
- **Use in review:** Only epoch-aggregated inferred firing rates and behavior are deposited; raw calcium traces on request, unsuitable as-is for latent dynamics training.
- **Route:** calcium_neural

## Additional coverage: energetics, plants, and evolution

### EE01. [Concurrent Temperature and Light Intensity Fluctuations Promote Stomatal Opening and Non-Steady State Photosynthesis](https://doi.org/10.1111/pce.70509)

- **Year/status:** 2026; peer-reviewed; Plant, Cell & Environment
- **Inspected:** Full primary article inspected through PMC13353751; data availability says available upon request; supplementary protocols public
- **Use in review:** Measured concurrent light/temperature effects and history dependence already demonstrated; public raw individual-leaf gas-exchange trajectories not established.
- **Route:** photosynthesis

### EE02. [Diurnal Hyperspectral and Fluorescence Imaging Dataset of Solanum lycopersicum L. (cv. Moneymaker) Under Controlled Irradiance](https://zenodo.org/records/15920747)

- **Year/status:** 2025; public dataset; Zenodo version 1
- **Inspected:** API manifest and complete README fetched; two files, 429555 bytes; numeric reflectance file not decoded
- **Use in review:** Twenty plants over two days with standardized ascending/descending irradiance; reflectance and PAM fluorescence observables do not constitute measured carbon assimilation or yield.
- **Route:** photosynthesis

### EE03. [Data-Driven Modeling of Photosynthesis Regulation Under Oscillating Light Condition - Part I: In-Silico Exploration](https://arxiv.org/abs/2511.04330)

- **Year/status:** 2025; preprint; arXiv 2511.04330; journal status unverified
- **Inspected:** Primary abstract inspected
- **Use in review:** Already fits second-order linear transfer functions and LPV representation to Basic DREAM model simulations; mandatory lightweight system-identification comparator.
- **Route:** photosynthesis

### EE04. [Integrating simulated and experimental data to identify mitochondrial bioenergetic defects in Parkinson's Disease models](https://doi.org/10.1371/journal.pone.0339326)

- **Year/status:** 2026; peer-reviewed; PLOS One; January 5 2026
- **Inspected:** Full primary article inspected; linked code tree independently queried
- **Use in review:** Direct prior art for model-constrained mitochondrial defect inference from OCR, membrane potential and other perturbation responses; simulation resource is not an equally large experimental dataset.
- **Route:** mitochondrial energetics

### EE05. [Modeling Mitochondrial Bioenergetics with Integrated Volume Dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC2793388/)

- **Year/status:** 2009; peer-reviewed; PLOS Computational Biology
- **Inspected:** Full primary article inspected
- **Use in review:** Thermodynamic/kinetic mitochondrial models already integrate calcium, volume, and multiple perturbation datasets; 42 fitted parameters, four datasets and 32 curves illustrate data/parameter imbalance.
- **Route:** mitochondrial energetics

### EE06. [Mitochondrial bioenergetics of TFP/LCHAD deficiency human fibroblasts evaluated by Seahorse XFe96 Extracellular Flux Analyzer](https://data.mendeley.com/datasets/8jch3rtcb2/1)

- **Year/status:** 2023; public dataset; Mendeley Data version 1
- **Inspected:** Primary repository metadata inspected; file inventory and per-donor replicate counts not verified; attempted public API path returned404
- **Use in review:** Concrete public Seahorse dataset exists, but accessible landing-page metadata alone does not establish sufficient independently replicated multi-observable dynamics.
- **Route:** mitochondrial energetics

### EE07. [High potency of sequential therapy with only beta-lactam antibiotics](https://doi.org/10.7554/eLife.68876)

- **Year/status:** 2021; peer-reviewed; eLife10:e68876
- **Inspected:** Full primary article and four publisher source XLSX downloaded and parsed
- **Use in review:** Measured sequential perturbations, growth, extinction and sparse isolate resistance/genome data; six biological precultures times two technical replicates per treatment. Article's756 populations cannot be substituted for the180 lineage histories found in the inspected row-level table.
- **Route:** antibiotic sequence evolution

### EE08. [Source data for Figure1 of eLife68876 (publisher XLSX)](https://cdn.elifesciences.org/articles/68876/elife-68876-fig1-data1-v2.xlsx)

- **Year/status:** 2021; public primary source data; publisher version2
- **Inspected:** Downloaded, XML-decoded, SHA256 recorded and original bytes retained locally
- **Use in review:** Fig1_C contains8498 data rows,180 distinct lineage IDs, experiment3 only, transfers1–48,15 drug treatment IDs;174 lineages have48 observations. Full schedule sheet covers16 protocols through96 transfers.
- **Route:** antibiotic sequence evolution

### EE09. [Cellular hysteresis as a principle to maximize the efficacy of antibiotic therapy](https://doi.org/10.1073/pnas.1810004115)

- **Year/status:** 2018; peer-reviewed; PNAS115:9767–9772
- **Inspected:** Full primary article inspected via PMC6166819; data links present; TXT downloads returned HTML interstitial and were not decoded
- **Use in review:** Already combines drug-order hysteresis, evolution experiments, logistic genotype competition/mutation, periodic dilution, extinction cutoff, genomics and experimental follow-up; 'history matters' and population-dynamics constraint are not novel.
- **Route:** antibiotic sequence evolution

### EE10. [Reinforcement learning informs optimal treatment strategies to limit antibiotic resistance](https://doi.org/10.1073/pnas.2303165121)

- **Year/status:** 2024; peer-reviewed; PNAS121:e2303165121
- **Inspected:** Full primary article inspected through publisher web extraction
- **Use in review:** RL already uses noisy population fitness and measured fitness landscapes; validation here is in silico, assumes strong-selection weak-mutation and lacks epigenetic factors; generic partial-observation RL proposal preempted.
- **Route:** antibiotic sequence evolution

### EE11. [Reinforcement learning for adaptive control of phenotypically heterogeneous bacterial populations](https://doi.org/10.1101/2025.11.21.689767)

- **Year/status:** 2025; bioRxiv preprint; November21 2025; no journal version verified
- **Inspected:** Full primary preprint inspected through PMC12697725; code linked
- **Use in review:** Further prior art for simulated feedback control of hidden phenotypic mixtures using growth-rate feedback; prevents claiming heterogeneous population plus RL as a new principle.
- **Route:** antibiotic sequence evolution

### EE12. [Collective dynamical regimes predict invasion success and impacts in microbial communities](https://doi.org/10.1038/s41559-024-02618-y)

- **Year/status:** 2025; peer-reviewed; Nature Ecology & Evolution9:406–416
- **Inspected:** Full primary article inspected; public Dryad metadata and README inspected
- **Use in review:** Synthetic communities and measured invasions already explained by community dynamical regimes, survival fraction, and generalized Lotka–Volterra theory;17 resident communities in initial20-species-pool experiment with7–9 invaders each.
- **Route:** ecological invasion biophysics

### EE13. [Data: Collective dynamical regimes predict invasion success and impacts in microbial communities](https://doi.org/10.5061/dryad.8gtht76xz)

- **Year/status:** 2024; public dataset; Dryad
- **Inspected:** Landing-page inventory and README inspected;1.93GB archive not downloaded
- **Use in review:** Two listed files:1.93GB Invasion_data.zip plus2.02KB README.md; README describes FASTQ and sample sheet, not directly decoded longitudinal abundance matrices.
- **Route:** ecological invasion biophysics

### EE14. [Biotic resistance predictably shifts microbial invasion regimes](https://doi.org/10.1038/s41467-025-59285-1)

- **Year/status:** 2025; peer-reviewed; Nature Communications16:3952
- **Inspected:** Full primary article inspected through PMC12034811 and publisher; source data linked but not decoded
- **Use in review:** Already predicts consistent, pulsed and pinned fronts using a parameter-free dispersal plus measured interaction-map model, a strong kill-test for learned invasion operators.
- **Route:** ecological invasion biophysics

### EE15. [MitoExperiments_Interpret: simulation and analysis repository for Chenna et al.](https://github.com/SandeepRed/MitoExperiments_Interpret)

- **Year/status:** 2026; public author code and simulation data repository
- **Inspected:** Recursive GitHub API main tree fetched and inspected
- **Use in review:** Repository contains MATLAB mechanistic model, simulation CSVs and supplementary XLSX; independent experimental sample counts must not be inferred from file sizes or simulation count labels.
- **Route:** mitochondrial energetics

### EE16. [Robust antibiotic sensitization of pathogenic Pseudomonas aeruginosa via negative hysteresis in the cell envelope](https://doi.org/10.1038/s41467-026-71178-5)

- **Year/status:** 2026; peer-reviewed; Nature Communications17:4487; published March26 2026; version of record May20 2026
- **Inspected:** Full primary article inspected; Source Data XLSX downloaded, workbook inventory inspected, original bytes and SHA256 retained; per-strain independence not audited
- **Use in review:** Already demonstrates cross-strain and patient-mixture hysteresis robustness and Cpx-related mechanism. Public source workbook is3451709bytes and26 worksheets; short-switch validation is distinct from long evolutionary sequence validation.
- **Route:** antibiotic sequence evolution

### EE17. [Optimization of sequential therapies to maximize extinction of resistant bacteria through collateral sensitivity](https://doi.org/10.1103/zty8-yj5p)

- **Year/status:** 2026; peer-reviewed; Physical Review E113:054404; May2026; earlier arXiv2510.01808
- **Inspected:** Primary author abstract read via arXiv; journal status and DOI corroborated by PubMed42316613; full journal PDF not inspected
- **Use in review:** Four-genotype stochastic birth-death model, per-switch geometric extinction approximation, and switching-period optimization are mandatory classical comparators; novel extinction prediction cannot be claimed against deterministic-only baselines.
- **Route:** antibiotic sequence evolution

## Additional coverage: motors, translation, and resource allocation

### MC01. [Enhanced processivity and collective force production of kinesin-1 at low radial forces](https://elifesciences.org/articles/109012)

- **Year/status:** 2026; peer-reviewed; eLife version of record July 20; earlier reviewed preprints
- **Inspected:** primary article, figures and version history
- **Use in review:** Assay radial force changes inferred motor processivity and collective force; biological result already published.
- **Route:** motor_mechanochemistry

### MC02. [Enhanced processivity and collective force production of kinesin-1 at low radial forces: raw data](https://datadryad.org/dataset/doi:10.5061/dryad.44j0zpcvz)

- **Year/status:** 2026; public dataset; Dryad February 11
- **Inspected:** full landing-page README and file manifest; 16.07 GB ZIP not downloaded
- **Use in review:** Raw fixed-trap and force-feedback CSVs; motor-number/attachment conditions and nine signed loads; force-feedback arms confound construct with geometry.
- **Route:** motor_mechanochemistry

### MC03. [Simulation-based inference of single-molecule force spectroscopy](https://arxiv.org/abs/2209.10392)

- **Year/status:** 2023; peer-reviewed; Machine Learning: Science and Technology 4:025009; preprint 2022
- **Inspected:** primary abstract and journal-reference metadata
- **Use in review:** Mechanistic simulation plus probabilistic neural inference already handles hidden molecular properties and non-Markovian force measurements.
- **Route:** motor_mechanochemistry

### MC04. [Autoregressive HMM resolves biomolecular transitions from passive optical tweezer force measurements](https://www.sciencedirect.com/science/article/pii/S0006349524040578)

- **Year/status:** 2025; peer-reviewed; Biophysical Journal 124:3115–3123
- **Inspected:** indexed publisher abstract and primary author-manuscript abstract; direct publisher opening intermittently failed
- **Use in review:** Autoregressive HMM corrects probe temporal correlations that white-noise HMM neglects.
- **Route:** motor_mechanochemistry

### MC05. [Thermodynamic inference in molecular motors: A martingale approach](https://journals.aps.org/pre/abstract/10.1103/3htj-mzk3)

- **Year/status:** 2025; peer-reviewed; Physical Review E 112:034114
- **Inspected:** publisher abstract, metadata and references
- **Use in review:** Limited-observation motor thermodynamic inference is already studied with stopping-time fluctuation results; demonstration uses model F1-ATPase.
- **Route:** motor_mechanochemistry

### MC06. [Riboformer: a deep learning framework for predicting context-dependent translation dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC10915169/)

- **Year/status:** 2024; peer-reviewed; Nature Communications 15:2011, March 5
- **Inspected:** full primary article
- **Use in review:** Context-dependent occupancy, artifact correction, eight circuit states and collision prediction are established.
- **Route:** translation_dynamics

### MC07. [seq2ribo: structure-aware integration of machine learning and simulation to predict ribosome location profiles from RNA sequences](https://doi.org/10.1093/bioinformatics/btag296)

- **Year/status:** 2026; peer-reviewed; Bioinformatics 42 Supplement 1:btag296, July 1; earlier preprint
- **Inspected:** indexed publisher article excerpts, primary abstract and PubMed publication update; author repository
- **Use in review:** Structure-aware TASEP plus learned polisher directly occupies generic physics-informed translation-profile prediction.
- **Route:** translation_dynamics

### MC08. [Genetic circuit characterization by inferring RNA polymerase movement and ribosome usage](https://www.nature.com/articles/s41467-020-18630-2.pdf)

- **Year/status:** 2020; peer-reviewed; Nature Communications
- **Inspected:** primary published PDF excerpts and data-availability statement
- **Use in review:** GSE152664 contains raw/processed RNA-seq, ribosome profiling and expression summaries for a three-input circuit; eight induction states.
- **Route:** translation_dynamics

### MC09. [Enzyme expression kinetics by Escherichia coli during transition from rich to minimal media depends on proteome reserves](https://escholarship.org/uc/item/8h5111s1)

- **Year/status:** 2023; peer-reviewed; Nature Microbiology 8:347–359
- **Inspected:** author repository abstract/manuscript and primary indexed full-text excerpts
- **Use in review:** Amino-acid downshift quantitative proteomics and coarse-grained reserve/recovery model; two biological time-course replicates.
- **Route:** whole_cell_allocation

### MC10. [PXD035278: amino-acid downshift proteomics data](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD035278)

- **Year/status:** 2023; public ProteomeXchange/PRIDE dataset linked to Nature Microbiology 2023 study
- **Inspected:** primary dataset metadata page; raw files not downloaded
- **Use in review:** Exact public raw/processed mass-spectrometry corpus for resource-allocation recovery; not direct folded-state or flux measurements.
- **Route:** whole_cell_allocation

### MC11. [Dynamic proteome trade-offs regulate bacterial cell size and growth in fluctuating nutrient environments](https://pmc.ncbi.nlm.nih.gov/articles/PMC10163005/)

- **Year/status:** 2023; peer-reviewed; Communications Biology
- **Inspected:** indexed primary full article and author GitHub data/code listing
- **Use in review:** Four-sector allocation model already explains dynamic growth/size; source data at BanerjeeLab/DynamicCellSize.
- **Route:** whole_cell_allocation

### MC12. [An optimal regulation of fluxes dictates microbial growth in and out of steady state](https://pmc.ncbi.nlm.nih.gov/articles/PMC10110240/)

- **Year/status:** 2023; peer-reviewed; eLife
- **Inspected:** indexed primary full article and published PDF abstract
- **Use in review:** Low-dimensional flux-parity regulation compared against approximately 60 datasets is a strong baseline, including transient growth.
- **Route:** whole_cell_allocation

### MC13. [Bacterial proteostasis balances energy and chaperone utilization efficiently](https://escholarship.org/uc/item/42s2k1qw)

- **Year/status:** 2017; peer-reviewed; PNAS 114:E2654–E2661
- **Inspected:** primary author-repository abstract
- **Use in review:** Biophysical coupling of folding, aggregation, chaperone allocation and energy use already exists.
- **Route:** whole_cell_allocation

### MC14. [Thermosensitivity of growth is determined by chaperone-mediated proteome reallocation](https://pmc.ncbi.nlm.nih.gov/articles/PMC5664499/)

- **Year/status:** 2017; peer-reviewed
- **Inspected:** indexed primary article excerpts
- **Use in review:** FoldME already integrates genome-scale folding/chaperone processes and growth/proteome constraints.
- **Route:** whole_cell_allocation

### MC15. [WholeCellEcoliRelease](https://github.com/CovertLab/WholeCellEcoliRelease)

- **Year/status:** 2022; author software; publication-specific releases for 2020–2022 articles
- **Inspected:** public repository README
- **Use in review:** Public mechanistic whole-cell simulation is available; repository warns releases reproduce specific publications rather than current development.
- **Route:** whole_cell_allocation
