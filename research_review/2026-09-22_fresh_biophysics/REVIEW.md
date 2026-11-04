# A fresh research-direction review: physics-informed learning for biophysics

**22 September 2026.** Prepared as research advice for Isaac Lin. This is a literature and feasibility review, not a report of new experiments, an established novel algorithm, or competition submission material.

**Recommendation:** stop treating the next project as a search for an organism or organ that has not yet received a PINN. The first problem to audit is **predicting the response of partially observed biological systems to changed inputs**, using public experiments that actually contain those inputs. Controlled single-cell gene expression and signaling are the first audit priority because they combine accessible perturbation records, mathematical structure, and manageable scope. This is a feasibility ranking: no unresolved baseline failure has yet been demonstrated here. Keep ion-channel prediction and molecular memory as distinct alternatives, and spatial microbial protection as a conditional PDE application. None yet has a verified new learning principle; the review does not manufacture one by assembling familiar components.

The important change from the previous pivots is the order of decisions: identify a measurable scientific failure in an accessible dataset, establish where the strongest existing method fails, and then derive the learning method that addresses it. The previous rare-event operator and vascular corrector remain candidates, not inherited winners.

## Scope and evidence quality

You confirmed four H100 GPUs, mentorship from Sifan Wang and Lu Lu, a February 2027 target, and **no wet lab, experimental collaborator, or unpublished biological data**. These constraints favor mathematical/computational contributions backed by public perturbation experiments. They do not rule out excellent biophysics; they rule out assuming a future experimental campaign will validate a proposed mechanism.

The review covers 40 consolidated routes, with deeper evidence files for [vascular and general methods](evidence/vascular_methods.md), [stochastic and molecular biology](evidence/stochastic_molecular.md), [tissue and inverse problems](evidence/tissue_inverse.md), and [active matter and microbial systems](evidence/active_ecological.md). A final challenge to the shortlist examined [immune and measurement mechanics](evidence/coverage_immune_mechanics.md), [energetics and evolution](evidence/coverage_energy_evolution.md), and [motors, translation and whole-cell allocation](evidence/coverage_mechanochemistry.md). The [source register](SOURCES.md) records publication status and inspection depth. The [search protocol](SEARCH_PROTOCOL.md) explains coverage and omissions.

This is an extensive structured scoping review. It cannot literally exhaust every possible biophysics project or certify that an idea has never appeared. Sources range from full-text methods inspection to abstract-level screening; those levels are explicitly distinguished. Results reported by papers were not independently reproduced. An existing paper can invalidate a broad novelty slogan without solving every problem in its field. Conversely, absence of a search hit is not evidence of novelty.

## What your current dead end actually teaches

The local family-leakage report documents that the favorable WSS error came from interpolation within related synthetic geometry families. That invalidates the unseen-anatomy interpretation, not the scientific importance of hemodynamics. The current review read the historical report; it did not rerun the training. The [Aneumo paper](https://arxiv.org/abs/2505.14717) confirms that many generated shapes descend from a much smaller collection of original geometries.

There are three different problems to separate:

1. **Evaluation failure:** the test does not measure the intended generalization. Fix the split and provenance.
2. **Information failure:** observations do not determine the requested hidden quantity. More capacity cannot supply missing information without additional assumptions.
3. **Algorithm failure:** the information is sufficient, but current methods cannot exploit it accurately or affordably. This is where a new learning method can earn its place.

Switching from aneurysms to cells can reproduce all three. Thousands of movie frames are not thousands of independent experiments; temperatures from the same protein are not independent protein families; repeated voltage sweeps from one cell are not new cells. A new project must define the claim and independent unit before generating train/test files.

The vascular work still has reusable value: provenance auditing, solver validation, functional error analysis, and experience with operator failure. A current local file also records prior OpenFOAM runs on an idealized AAA; it would be wrong to reject vascular options merely because an earlier planning document assumed no solver capability. However, an installed solver and one converged geometry do not solve the novelty or biological-validation problem.

I also checked the separate Astra project's [current research decision](/home/isaaclin/Downloads/NEW_PROJECT_ASTRA/benchmarks/data_conditioned_gate/RESEARCH_DECISION.md). Its frozen 48-run interval gate failed its preset targets; the later 7.69% improvement was local and did not tighten the full-prior range. Those are historical artifact claims, not experiments rerun here. The response-uncertainty candidates below therefore do **not** endorse that implementation or count its local improvement as a solved method. A new biological dataset does not repair a failed global-bound claim.

## The breadth review: 40 routes and their dispositions

“Conditional” means an important question with a plausible test, not a verified novelty gap. “Defer” means weak fit to current evidence/resources, not scientific unimportance. Details, classical baselines, split units and falsifiers are in the linked evidence files.

| # | Route | What the literature already covers | Decision under your constraints |
|---|---|---|---|
| 1 | Geometry-to-WSS/velocity prediction | Physics-constrained vascular GNNs and operator benchmarks | Retain existing work as a comparator; reject a generic new architecture as the main contribution. [Evidence](evidence/vascular_methods.md) |
| 2 | Coarse CFD plus learned correction | Multifidelity DeepONets, graph hierarchies, residual/Newton corrections | Conditional practical fallback; must establish a new transfer/error principle and beat complete classical cost. [Evidence](evidence/vascular_methods.md) |
| 3 | What imaging can determine about shear | Inverse operators, uncertainty, profile-based observability | Conditional mathematical route; needs a credible measurement model and a useful output, not arbitrary ambiguity. [Evidence](evidence/vascular_methods.md) |
| 4 | Compliance, thrombosis, vascular treatment | Multiphysics GNNs already couple flow, platelet transport and reactions | Defer without independent endpoint validation; adding equations is not sufficient novelty. [Evidence](evidence/vascular_methods.md) |
| 5 | Microvascular cell mechanics and oxygen | Cell-deformation surrogates and multiscale models | Potential closure problem; paired data and network-scale validation remain unresolved. [Evidence](evidence/vascular_methods.md) |
| 6 | Glymphatic/CSF transport | PINN MRI inversion, moving-wall AIV, brain-wide Darcy-informed inference | Important inverse ambiguity; a new velocity-map surrogate is weak. [Evidence](evidence/vascular_methods.md) |
| 7 | Pulmonary delivery and airway mechanics | Mechanics-informed RL for surfactant protocols | Defer; treatment endpoint and independent validation are limiting. [Evidence](evidence/vascular_methods.md) |
| 8 | PK/PD and compartment dynamics | Neural/fractional compartment inference and classical analytic estimators | Reject small-ODE PINN replacement; retain only a demonstrable new inference/decision capability. [Evidence](evidence/vascular_methods.md) |
| 9 | Physical treatment fields: electroporation/ultrasound | Learned field solvers with numerical corrections | Conditional numerical-method route; field accuracy does not establish treatment success. [Evidence](evidence/vascular_methods.md) |
| 10 | Cardiac waves, reentry and pacing | Cardiac PINOs, parameter PINNs, active activation mapping | Conditional later application; event prediction and held-out hearts matter more than voltage MSE. [Evidence](evidence/tissue_inverse.md) |
| 11 | Ion-channel kinetics and electrical measurements | Hybrid neural ODEs, artifact correction, multiprotocol fitting and optimal protocols | Strong empirical alternative; cheap ODEs and nuisance/kinetic ambiguity make novelty demanding. [Evidence](evidence/tissue_inverse.md) |
| 12 | Tissue constitutive/elasticity inference | PINNs, experimental nonlocal operators, inverse constitutive operators | Conditional mathematical route; verify public specimen/loading data before choosing it. [Evidence](evidence/tissue_inverse.md) |
| 13 | Cell forces and mechano-transcriptomics | Static/dynamic force inference and spatial transcriptomics integration | Useful inference audit; causal force mechanisms require suitable perturbations. [Evidence](evidence/tissue_inverse.md) |
| 14 | Wound healing and collective migration | Biologically informed equation learning from scratch assays | Good benchmark, weak standalone novelty; migration/proliferation ambiguity already studied. [Evidence](evidence/tissue_inverse.md) |
| 15 | Glioma growth, infiltration and recurrence | GliODIL, 3D inverse PINNs, PREDICT-GBM public multicenter benchmark | Strong application data, crowded methods; recurrence prediction is not validated treatment benefit. [Evidence](evidence/tissue_inverse.md) |
| 16 | Microscopy-to-physical-dynamics inference | Physics-based restoration and likelihood-based diffusion inference | Useful component of another project; independent kinetic truth is the bottleneck. [Evidence](evidence/tissue_inverse.md) |
| 17 | Rare biochemical events under time-varying signals | NeSO, DeepSKA, REACT, escape operators and classical rare-event solvers | Keep conditional; reject generic log-probability or reaction-prefactor novelty. [Evidence](evidence/stochastic_molecular.md) |
| 18 | Controlled single-cell gene expression/signaling | Deep predictive control, mechanistic/Bayesian signal inference, controlled operators | Highest priority for empirical problem discovery; new method still must be derived. [Evidence](evidence/stochastic_molecular.md) |
| 19 | Cell fate from snapshot transcriptomics | Physics-informed SDEs, pseudodynamics, neural transcriptional kinetics | Defer for mechanism/intervention claims unless longitudinal/perturbation information resolves ambiguity. [Evidence](evidence/stochastic_molecular.md) |
| 20 | Protein dynamics and thermodynamic ensemble transfer | Transfer operators, equilibrium-informed learning, temperature-conditioned models | Generic physics/temperature transfer is occupied; isolate a distinct kinetic failure. [Evidence](evidence/stochastic_molecular.md) |
| 21 | Non-Markovian molecular coarse-graining | Memory-aware networks and probabilistic reduced dynamics | Best computational-method stretch; prove a new kinetic capability beyond existing memory models. [Evidence](evidence/stochastic_molecular.md) |
| 22 | Binding/unbinding and rare molecular transitions | Learned committors, adaptive path sampling, kinetic uncertainty propagation | Scientifically valuable but demanding; force-field truth and rare-event reference cost are major limits. [Evidence](evidence/stochastic_molecular.md) |
| 23 | Active nematics and cell collectives | Experimental PDE discovery, activity inference and learned closures | Conditional missing-physics problem; generic forecasting/discovery is already strong. [Evidence](evidence/active_ecological.md) |
| 24 | Condensate phase diagrams and material dynamics | Condition-aware sequence models, active phase mapping and transfer | Reject phase-label prediction as fresh novelty; kinetic observability would need richer data. [Evidence](evidence/active_ecological.md) |
| 25 | Min/Turing/morphogen patterning | Turing-foam theory, topology theory, partial-observation inversion | Defer as main project; a pattern emulator does not explain its mechanism. [Evidence](evidence/active_ecological.md) |
| 26 | Mechanical memory in migration/tissues | Experimental cortical memory and matrix-memory models | Compelling science; crucial raw histories/code not presently public in the key source. [Evidence](evidence/active_ecological.md) |
| 27 | Spatial microbial antibiotic protection | Reaction–diffusion and stochastic models with real spatial/dose experiments | Strong conditional PDE testbed; first try dimensionless classical models. [Evidence](evidence/active_ecological.md) |
| 28 | Dynamic metabolism and hidden fluxes | dAMN, flux-cone learning, supported probability models, dFBA UQ | Conditional method route; observed growth is not internal-flux ground truth. [Evidence](evidence/active_ecological.md) |
| 29 | Microbiome, community perturbations and invasion | MDSINE2, resource-based inference and experimental interaction/dispersal models | Public data but few independent donor ecosystems; strong simple invasion models challenge ML need. [Microbiome evidence](evidence/active_ecological.md), [invasion evidence](evidence/coverage_energy_evolution.md) |
| 30 | Cilia, pumping and intracellular transport | Waveform ML and operator-assisted physical-device design | Defer until paired motion/flow/perturbation data are verified. [Evidence](evidence/active_ecological.md) |
| 31 | Immune recognition and force-dependent bonds | Kinetic proofreading, optogenetic lifetime tests, catch-bond models and single-molecule force data | Serious reserve; measurement-aware mechanism claims need more than pooling unlike assays. [Evidence](evidence/coverage_immune_mechanics.md) |
| 32 | Mechanosensitive channels and deformation-to-calcium | Public paired mechanical stimulation/imaging, existing fits, PIEZO1 structure/perturbations | Conditional reserve; substrate displacement and fluorescence do not identify membrane tension or channel kinetics. [Evidence](evidence/coverage_immune_mechanics.md) |
| 33 | Force-dependent molecular folding | Physical simulation-based inference already models landscape and instrument uncertainty | Empirical extension of molecular-memory candidate; requires a demonstrated failure beyond hidden-state baselines. [Evidence](evidence/coverage_immune_mechanics.md) |
| 34 | Neural calcium/spike and perturbation inference | Joint all-optical inference, CASCADE, MLSpike/OASIS and new ground-truth benchmarks | Defer unless a paired intervention/ground-truth corpus supports the exact claim. [Evidence](evidence/coverage_immune_mechanics.md) |
| 35 | Plant light-response and photosynthetic dynamics | Biochemical and dynamical photosynthesis models and mechanistic inference | Conditional; measured gas exchange/fluorescence may constrain only combinations of mechanisms. [Evidence](evidence/coverage_energy_evolution.md) |
| 36 | Mitochondrial energetics and defect inference | Mechanistic models plus experimental/ML parameter inference | Defer generic inversion; observability and experimental calibration dominate. [Evidence](evidence/coverage_energy_evolution.md) |
| 37 | Antibiotic sequence response and evolution | Cellular hysteresis, evolutionary models and antibiotic-cycling RL | Additional audit candidate with recorded sequences; genotype and adaptation cannot be inferred from growth alone. [Evidence](evidence/coverage_energy_evolution.md) |
| 38 | Molecular motors and mechanochemistry | Physical SBI, autoregressive HMM probe correction and thermodynamic inference | Serious reserve with real force traces; protein-construct changes confound some apparatus comparisons. [Evidence](evidence/coverage_mechanochemistry.md) |
| 39 | Ribosome traffic and translation | Riboformer and 2026 seq2ribo already combine learned prediction with mechanistic structure | Reject generic physics-informed profile prediction; static occupancy does not identify absolute flux. [Evidence](evidence/coverage_mechanochemistry.md) |
| 40 | Whole-cell resource allocation and proteostasis | Reserve/flux-parity models, folding-aware metabolism and whole-cell simulators | Defer broad operator effort; few independent shifts and strong low-dimensional models. [Evidence](evidence/coverage_mechanochemistry.md) |

A direction does not need to cover all 40 systems to matter. A narrow experimental system can establish a general learning principle. Conversely, applying the same network to three unrelated simulators does not establish broad biological significance.

## Where a new learning contribution could actually live

There are two legitimate routes to a substantial paper. A **methods-led project** introduces a new capability, analysis or computational principle and demonstrates why biophysics needs it. A **discovery-led project** can use established physics-informed ML to establish an important new biophysical result. A new neural architecture is not a requirement for the second route. Its burden is instead independent evidence that the scientific conclusion is new, identifiable and consequential. Re-fitting a known model or redescribing an existing experiment does not meet that burden.

Your earlier preference for a new ML/PIDON contribution and your mentor fit make the methods-led route the main recommendation. The immune-force, motor-mechanics and antibiotic-history branches also leave room for discovery-led analysis of existing experiments. This review has not established a new discovery in those datasets, and disagreements between different assays must not be advertised as resolved mechanisms without a valid comparison.

The biological atlas is only one axis. Across these systems, most proposals fall into six methodological families. Each has an established classical ancestry; none is new merely because it is implemented with a neural operator.

| Method family | Useful outcome | Closest established ideas that must be confronted | Main reason to reject a project |
|---|---|---|---|
| Amortized forward prediction | Many useful simulations become materially cheaper | Reduced-order models, numerical surrogates, multifidelity correction, existing operators | Training and data cost never amortize, or the original solver is already cheap |
| Hidden-state and parameter inference | Measurements support a new reliable response prediction | Filtering, smoothing, system identification, inverse solvers, Bayesian inference | Observations do not identify the claimed hidden mechanism |
| Equation, closure or discrepancy learning | A measurable failure of the physical model is explained or corrected | Sparse equation discovery, gray-box modeling, closure models, hybrid differential equations | The correction absorbs measurement artifacts and cannot generalize |
| Coarse graining and memory | A reduced model preserves a consequential timescale or observable | Mori–Zwanzig/GLE methods, MSM/GME, latent-state models, thermodynamic reduced dynamics | Equilibrium fit is mistaken for kinetic accuracy; reference transitions are missing |
| Identifiability and prediction uncertainty | The method distinguishes supported conclusions from ambiguity | Profile likelihood, partial identification, posterior prediction, conformal and robust methods | Empirical intervals are advertised as global guarantees or improve only a local subproblem |
| Experiment design and control | A better input reveals a mechanism or achieves a measured objective | Optimal design, MPC, stochastic control, active learning | The proposed intervention has no available independent experimental validation |

For shortlisted cell systems, an operator formulation would map an observed history and a *future input function* to a future response distribution. Whether that formulation helps is an empirical and mathematical question. A small physics-informed state-space model may be the better method. Positivity, conservation, known reaction structure, observation physics and thermodynamic consistency are possible physical ingredients; a PDE-residual loss is not mandatory.

A speed claim must include simulation/data generation, training, adaptation and inference. An uncertainty claim must distinguish model assumptions, parameter ambiguity, sampling error and approximation error. Finding two plausible fits with different outcomes proves ambiguity within those fits; optimizing a finite set of fits does not automatically bound all possible outcomes. A treatment/control claim must distinguish predictions on recorded interventions from success of a newly proposed intervention. These distinctions apply across the atlas.

## Shortlist A: intervention prediction from partial observations

**Plain-language question:** if two cells currently look similar, how much can their past measurements tell us about their different responses to the next stimulus? When can a model make a reliable prediction, and when do several plausible hidden mechanisms imply different outcomes?

**Why it matters:** biological experiments often measure a reporter or partial state, while the quantities controlling response are hidden. A method that predicts useful responses without pretending to uniquely recover every hidden mechanism could serve signaling, synthetic biology and other controlled biological systems. That is a motivation, not an unclaimed idea: filtering, predictive-state models and uncertainty-aware inference already address parts of it.

**Provisional project question:** *When do biological time series support predictions under changed stimuli, and can physical structure make those predictions more reliable?* The promised deliverable would be a specific new answer to that question, with a useful measured consequence—not another forecasting architecture with an attractive acronym.

**A real first dataset exists.** Lugagne et al. demonstrated [deep model predictive control of gene expression](https://www.nature.com/articles/s41467-024-46361-1). The study releases randomized optogenetic input/response data and controller experiments. Inspection of [Zenodo 8114649](https://zenodo.org/records/8114649) and its archive listing verified seven randomized-input experiment folders with stimulus, fluorescence, morphology and contextual variables. The paper reports about 29,000 cell traces across those seven experiments. It already uses four acquisition experiments for training and three for validation, and reports little prediction improvement beyond approximately 1.5 hours of history. Thus history-aware prediction on separate runs is an existing success, not a demonstrated gap. Many cells permit within-system analysis but do not replace independent runs; across-cell calibration cannot establish across-experiment robustness.

**A second system is available.** The [optoFGFR/ERK data deposit](https://data.mendeley.com/datasets/st36dd7k23/2) contains experimental data/scripts associated with pulse and pathway-perturbation experiments; [LFNS_optoFGFR](https://github.com/Mijan/LFNS_optoFGFR) provides existing mechanistic inference. Its authors already model the reporter and use posterior prediction. Cross-system testing would fit each biological system separately under one method, not pool incompatible physical constants or claim zero-shot E. coli-to-mammalian transfer.

**Specific candidate to investigate:** learn an input-conditioned response representation that preserves physical probability/stoichiometric structure, keeps uncertainty over hidden explanations, and allocates computation to the requested response observable. The research target is useful response sets or distributions under withheld input compositions. A substantive new result would explain when the observable response is recoverable, how approximation/observation errors affect it, and why the proposed representation improves data efficiency or computational cost in that regime.

That paragraph is a **design requirement**, not a completed invention. Known ingredients include [prediction profile likelihood](https://link.springer.com/article/10.1186/1752-0509-6-120), [predictive state representations](https://web.eecs.umich.edu/~baveja/Papers/uai2004psr.pdf), controlled Koopman models, chemical-master-equation filters, and [semigroup/envelope operators](https://arxiv.org/abs/2609.02727). An ordinary network with a positivity loss and ensemble head does not clear this barrier.

**Decisive experiment:** first name a measured biological response and explain why an error in it matters. Candidate endpoints include the distribution of reporter recovery after a light transition or integrated ERK activity over a recorded pulse train; their biological relevance, replication and annotation must be checked before selecting one. Then withhold whole runs and relevant lineages, with run-level uncertainty. The randomized inputs come from binarized random walks: a new sequence from the same generator is not automatically a new protocol family. A protocol-transfer claim requires a predefined change in pulse duration, frequency, duty cycle or another interpretable input property, adequate recorded support, and separation from batch effects.

Compare the original recurrent predictor, a matched probabilistic recurrent model, an appropriate mechanistic model with particle/other validated filtering, and a suitable classical nonlinear system-identification model (for example regularized state-space, NARX or Volterra, chosen for this input/output structure). Compare the closest stochastic/operator method if the proposed contribution falls in its scope. Match noise models, available histories and tuning budgets. Conditional distribution or tail prediction requires repeated comparable conditions or a defensible statistical pooling model; thousands of different histories do not automatically supply tail calibration. Seven runs also limit the precision of cluster-level uncertainty estimates: report individual-run results and holdout sensitivity instead of promising population-wide calibration from a small-cluster bootstrap. Start with events frequent enough to measure. Fluorescence events are not molecular-count events, and these data cannot validate probabilities of 10^-8.

**What would make it important:** a new, explained failure of currently used biological predictors that the new principle resolves across distinct experimental systems, or a general mathematical result with a convincing empirical consequence. Better mean fluorescence RMSE alone is weak. A new controller has not been experimentally tested simply because its model predicts that it would perform well.

**Reject this route if:** ordinary probabilistic sequence models solve the proposed failure; the physical assumptions do not survive observation-model checks; experimental replication is insufficient for the chosen claim; or the proposed method reduces to existing filtering, model averaging or profile optimization without a substantive new result.

## Shortlist B: reliable electrical prediction across protocols and recording conditions

**Plain-language question:** when a learned ion-channel model fails on a new voltage waveform, is the failure due to channel biology, inadequate stimulus coverage, or the recording apparatus—and which predictions remain trustworthy despite that uncertainty?

This has unusually strong public experimental foundations. The [hERGRapidCharacterisation repository](https://github.com/CardiacModelling/hERGRapidCharacterisation) reports 124 cells with multiple validation protocols. The [2025 multiprotocol study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11904619/) studies discrepancies using stringent-quality recordings. A [five-laboratory hERG study](https://www.nature.com/articles/s41598-025-15761-8) reports 28-drug waveform data, although the OSF files themselves could not be fetched in this review. These are complementary resources, not automatically one harmonized dataset.

**Novelty obstacle:** [neural ODE channel discrepancy](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371386/) already exists, as do [structured hybrid neuron models](https://arxiv.org/abs/2606.16693), artifact corrections and optimized voltage protocols. Channel ODEs are often cheap, making an operator built only for speed unnecessary.

**Specific candidate:** a learning method that predicts responses across explicit, bounded assumptions about recording nuisance variables, with observation-conditioned prediction sets across held-out protocols or laboratories. Its potentially general contribution is how physical constraints and nuisance ambiguity affect transfer. Transferable structure cannot simply be assumed to exist or be identifiable. The method must earn its claim against hierarchical mechanistic fits, published artifact models, neural ODEs and suitable nonlinear system-identification baselines.

**Critical identifiability boundary:** commanded voltage and measured current generally do not independently reveal true membrane voltage, series resistance and biological kinetics. Two flexible neural corrections cannot simply be labeled “instrument” and “biology.” Without calibration or sufficiently informative interventions, the defensible output is a range of predictions over nuisance assumptions, not a discovered source of error.

**First test:** reproduce two protocol families with mechanistic and discrepancy baselines. Verify cell/batch/protocol provenance and characterize the size of a genuine predictive failure. Only then test whether a new representation fixes it. Hold out an entire lab only when protocols, cell conditions and metadata support an interpretable comparison. Reject if standard artifact correction or a small model ensemble provides the same useful answer.

This is the next audit priority if you prefer electrical measurements to a stochastic cell-network problem. No new baseline failure has been demonstrated in this review. A CS/ML contribution is demanding precisely because the classical baseline is strong.

## Shortlist C: molecular models that preserve time, memory and kinetics

**Plain-language question:** can a compact learned molecular model preserve how long important transitions take, not just which molecular configurations look plausible?

Eliminating molecular coordinates can make the reduced dynamics depend on their history. A model may match equilibrium populations yet give wrong residence times, first-passage probabilities or response to changed conditions. This offers a physics-informed ML problem with a clear scientific error target.

**Candidate contribution:** an adaptively chosen memory representation with a physically justified constraint and error assessment for kinetic observables, transferable over a predeclared family of conditions. The distinction from current work must lie in the new representation, an analysis of memory/observable error, or a demonstrable capability beyond existing reduced dynamics. Conservation, fluctuation–dissipation constraints, temperature conditioning and recurrent memory are individually established.

The [molecular evidence review](evidence/stochastic_molecular.md) identifies direct competitors including MEMnets, probabilistic coarse dynamics, transferable molecular operators, Boltzmann-informed operators, DynaMode and rare-event kinetic uncertainty methods. Several are recent preprints; their claims deserve scrutiny, but they block broad “first physics-informed kinetic operator” language.

**Necessary evaluation:** compare matched-coordinate Markov state models, hidden-state models, generalized-Langevin/memory methods and appropriate current neural competitors. Use whole independent trajectories and, if claiming protein-family transfer, whole proteins/homology groups. Evaluate transition-time uncertainty, equilibrium and nonequilibrium behavior separately. A temperature held out from one protein is not a held-out protein.

**Why it is a stretch:** reliable kinetic references are costly and may be poorly sampled even in long public simulations. MD is force-field-relative evidence; good agreement does not by itself establish experimental binding rates. Four H100s help computation but do not create missing rare transitions. This route becomes preferable only if a small accessible benchmark exposes a clear failure that existing memory methods cannot resolve at reasonable cost.

## Shortlist D: spatial antibiotic protection as a PDE-grounded application

**Plain-language question:** which features of a microbial community tell us whether resistant neighbors will protect susceptible cells under a changed antibiotic concentration?

The useful discovery here is data access. The [BioImage Archive S-BIAD1341](https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD1341) manifest was inspected. It lists 162 raw time-lapse TIFFs across six experimental groups, nine conditions and three labeled replicates, within a larger 348-file archive of about 116.7 GB. The six groups are three community configurations crossed with two antibiotics, not a diverse geometry benchmark. Raw movies and projections are duplicate views of the same units. Independence of preparation days still needs verification. [The associated study](https://www.nature.com/articles/s41467-024-53546-1) already includes a biophysical model.

**Candidate:** learn a response operator that carries uncertainty in unobserved transport/enzyme activity and the imaging process into a measured endpoint, such as early growth-front displacement under fixed dose. Fluorescence misses oxygen-poor depth, and later background limits interpretation; the measurement window and endpoint must be specified before inferring protection. A useful biological result would explain when visible structure predicts the measured response and when it does not. For methodological significance, it needs a new treatment of function-valued mechanistic uncertainty or transfer; a PINN fit to these movies is insufficient.

**Classical attack first:** nondimensional reaction–diffusion models, a protection-length scaling law, fitted dose-response curves and the original model may already explain the data within replicate variation. If so, the proposed ML project loses its premise.

**Scope restriction from the actual data:** the verified archive supports fixed-dose response tests. It does not independently validate arbitrary pulse scheduling. A neighboring [PNAS 2025 study](https://doi.org/10.1073/pnas.2417065122) uses a different enzyme-localization mechanism; its [Zenodo deposit](https://zenodo.org/records/14226310) contains simulator/design files, not a second raw image corpus. Those differences prevent an effortless “validated on two species” claim.

This is an attractive later test of a strong inverse/response method, and a reasonable independent candidate if a classical-model failure is established. It is not a currently verified novel solution to antimicrobial resistance.

## Shortlist E: response to antibiotic sequences with hidden adaptation

**Plain-language question:** can the history of an evolving microbial population tell us how it will respond to the next antibiotic, and when do similar growth histories hide different future responses?

This is a more direct sequence-validation opportunity than the fixed-dose spatial archive. [Batra et al.](https://elifesciences.org/articles/68876) publish measured responses to antibiotic sequences, with [source spreadsheets](https://elifesciences.org/articles/68876/figures). The table audit found 180 lineages and 8,498 growth observations in the detailed Figure 1 sheet, covering one three-drug set through 48 transfers. The headline study size must not be interpreted as 756 independent, fully accessible raw trajectories. Some further time-course tables contain summaries rather than individual trajectories; replicate lineages also share preculture founders. The [coverage appendix](evidence/coverage_energy_evolution.md) documents exact file contents and limits.

**Candidate contribution:** a physically constrained population-dynamics method that determines how much recorded history is needed for reliable predictions under withheld sequence families, while retaining ambiguity between transient physiological state and persistent adaptation. Its measured targets could be the next-transfer growth response or experimentally defined population-loss event. Growth alone does not identify genotype, viable-cell count, or a unique adaptation mechanism.

**Closest-art obstacle:** cellular hysteresis, collateral sensitivity, evolutionary treatment models and antibiotic-cycling reinforcement learning already exist. [Roemhild et al. 2018](https://doi.org/10.1073/pnas.1810004115) already combine competition, mutation, periodic dilution, an extinction cutoff and hysteresis. A [2026 experimental study](https://doi.org/10.1038/s41467-026-71178-5) examines hysteresis across broader genetic contexts; its short-switch measurements are not long evolutionary histories. [2026 stochastic birth–death optimization](https://doi.org/10.1103/zty8-yj5p) supplies a further essential baseline. The original sequence paper itself provides mechanistic and statistical explanations. A useful new result must survive those population models, memoryless/current-drug regression, recent-history models, state-space/HMM baselines and the original study's analysis. There is no new principle in merely putting an operator over drug sequences.

**First test:** hold out founder/preculture groups and complete sequence families, distinguish fast/slow regular switching from randomized sequences, and check their overlap in drug identity, cumulative exposure and time. Training-set-only normalization and growth histories are essential. Show that a claimed gain is not a memorized transfer index, founder effect, or future resistance measurement. Support for arbitrary unseen treatment policies, other species, or clinical benefit is absent. If simple hysteresis models solve the predictive task, stop the ML-method branch.

**Rank:** an additional conditional candidate, worth auditing before D when the central claim concerns changed input sequences. It does not replace A/B as the first checks because current data diversity, founder structure and hidden-state information still limit the claim. A strong result could be a general method for response prediction under adaptation; the review has not yet established that result or a unique open problem.

## The earlier rare-event idea and the vascular fallback

The existing reaction-structured operator gate is still scientifically reasonable as a **conditional numerical-method investigation**. But NeSO, DeepSKA, DeepCME, REACT, escape-DeepONet and classical importance-sampling/finite-state techniques occupy much of its claimed space. A new prefactor, log transform, positivity constraint or known generator identity is not enough. Retain it only if a precise new learning principle yields a useful probability/sensitivity/decision capability across mechanisms and its reference errors are controlled. Synthetic extremely rare probabilities and experimental cell-response prediction should remain separate validation tracks.

For vascular work, coarse-solve conditioning is the most practical continuation of your existing infrastructure. Its novelty burden is heavier than prior recommendations suggested. [Multifidelity DeepONets](https://doi.org/10.1016/j.jcp.2023.112462), [graph multifidelity models](https://arxiv.org/abs/2412.15372) and [residual corrections](https://arxiv.org/abs/2210.03008) are established. The meaningful question is whether a new transferable physical representation or functional-error method solves a demonstrated failure on independent anatomies at lower *total* cost. A clean benchmark may still be valuable, but it is a different accomplishment from a new ML principle.

## How to choose without another months-long dead end

I recommend one short selection phase, followed by one main project. Do not launch five training campaigns.

| Selection task | Evidence to produce | What changes the decision |
|---|---|---|
| A: public cell input/response audit | Exact experiments/protocols, observation variables, original baseline reproduction, one consequential held-out failure | Highest priority if a failure survives strong probabilistic and mechanistic baselines |
| B: channel protocol audit | Reproducible current predictions, artifact assumptions, grouped holdouts and a baseline failure | Prefer if measurement/transfer structure exposes a clearer new method than A |
| C: molecular kinetic check | One accessible system with independently converged kinetic references and matched memory baselines | Promote only if the computational gap is concrete; do not begin protein-scale simulation from scratch by default |
| E: antibiotic-sequence response audit | Parsed schedule and lineage tables, founder grouping, a simple history-model comparison | Promote above D for a sequence-transfer claim only if meaningful failure survives classical hysteresis/population models |
| D: microbial metadata and simple-PDE check | Confirm independent raw units and reproduce the original fixed-dose model | Promote only if data support a scientifically meaningful residual that simple models miss |

A reasonable planning budget is **two calendar weeks**, conditional on your available hours; it is not a prediction of how fast reproduction will succeed. Prioritize A and B for actual baseline work. Keep C/E/D to short data and prior-art checks unless one exposes a more compelling failure. A failure to reproduce within the available budget is a feasibility result, not permission to spend the entire fall debugging five projects.

Before selecting a project, write a contribution statement that includes: the specific failure; the strongest method that currently exhibits it; the proposed new mathematical/algorithmic element; the measured result it would enable; and an experiment that would falsify it. If the new element is still “physics + operator + UQ,” selection is premature.

Proceed only when the idea passes these independent tests:

- **Data:** the relevant measurements and interventions exist and can be used, with an interpretable holdout.
- **Need:** a simple or existing strong method leaves a meaningful unresolved problem.
- **Novelty:** a precise contribution survives comparison with the closest papers' methods, not just their titles.
- **Evidence:** a positive claim can be established with your public-data/simulation resources.
- **Breadth:** either the method has a justified domain of applicability beyond one convenient case, or the focused biological result is independently important.
- **Ownership:** you can derive, implement, explain and challenge the central contribution yourself.

These are research selection criteria, not a promise that passing them produces a journal paper or prize.

## What an ambitious positive result would look like

A result worth pursuing could establish a new way to learn physically constrained responses from partial observations, show *why* it succeeds where existing methods fail, and validate that capability on independent measured perturbations in two distinct systems. Alternatively, a new kinetic-memory representation could reveal and resolve a broadly relevant source of error in molecular reduced models. A third possibility is a sharply defined theorem or computational discovery about what biological measurements can or cannot determine, together with a useful method responding to that limit.

All are stronger than a small average-error gain on synthetic data. None requires a cure claim or an enormous organ-wide model. Broad relevance comes from a result other researchers can use, reproduce, and build on.

Your mentor fit favors scientific ML, operator approximation, optimization and numerical analysis. It does not automatically supply specialist experimental knowledge in every biological field considered here. Keep biological claims close to measured observables and published validated models; use the mentorship to challenge the proposed *new learning principle*.

## Timelines, awards and publication

**STS 2027 is a different timeline:** its [official application deadline](https://www.societyforscience.org/regeneron-sts/application-requirements/) is **5 November 2026 at 8 p.m. Eastern**, 44 days after the review date. A complete field switch with a new method and two biological validations is an exceptionally aggressive scope for that deadline. If entering that cycle, base the report on work actually completed; February findings cannot appear as existing results in a November submission. Eligibility/year was not established here.

For a February 2027 research target, a conditional schedule is: late September/early October for data/baseline selection; October for the central method and its first decisive test; November for the second validation and adversarial comparisons; December for locked evaluation and reproduction; January for analysis and a student-authored manuscript/presentation. This schedule assumes the first route yields a usable problem quickly. Exact local ISEF qualifying dates and the 2027 Davidson deadline must replace the assumed February endpoint when verified.

[ISEF](https://www.societyforscience.org/isef/grand-award/criteria/), [STS](https://www.societyforscience.org/regeneron-sts/judging-and-awards/) and [Davidson Fellows](https://www.davidsongifted.org/gifted-programs/fellows-scholarship/eligibility/) evaluate different combinations of research quality, significance, independence and the applicant's understanding. They are not interchangeable rankings of journal prestige. [Nature's editorial criteria](https://www.nature.com/nature/for-authors/editorial-criteria-and-processes) require scientific importance and interdisciplinary interest in addition to originality. None of the ideas in this report currently has evidence supporting a Nature claim or a forecast of winning an award.

The target you can control is a result with an exact contribution, convincing comparisons, sound inference and reproducible artifacts. It can be excellent research before anyone decides which journal or competition recognizes it.

## Final research judgment

**Investigate controlled single-cell responses first; keep ion-channel predictive transfer as the serious alternative.** They provide public perturbations and strong falsifiable baselines, which your previous pivots lacked. Pursue molecular memory if the aim is a more theoretical computational contribution and a real kinetic benchmark exposes a distinctive gap. Keep antibiotic-sequence response as the additional empirical candidate for history/input questions, and spatial microbial protection as the PDE candidate. Immune-force and motor-mechanics data are meaningful reserves, not dismissed fields. Retain the vascular corrector as an infrastructure-compatible fallback.

This is an ordering of investigations, not a claim that the first idea is already novel. For a methods-led project, the unresolved item is the central new learning principle. For a discovery-led project, it is the new, well-supported biophysical conclusion. Identifying that precisely—after demonstrating the problem it resolves—is the next scientific task. Choosing a fashionable biological label or an impressive network acronym would leave that task undone.
