<a id="part-1"></a>

# A fresh research-direction review: physics-informed learning for biophysics

**22 September 2026.** Prepared as research advice for Isaac Lin. This is a literature and feasibility review, not a report of new experiments, an established novel algorithm, or competition submission material.

**Recommendation:** stop treating the next project as a search for an organism or organ that has not yet received a PINN. The first problem to audit is **predicting the response of partially observed biological systems to changed inputs**, using public experiments that actually contain those inputs. Controlled single-cell gene expression and signaling are the first audit priority because they combine accessible perturbation records, mathematical structure, and manageable scope. This is a feasibility ranking: no unresolved baseline failure has yet been demonstrated here. Keep ion-channel prediction and molecular memory as distinct alternatives, and spatial microbial protection as a conditional PDE application. None yet has a verified new learning principle; the review does not manufacture one by assembling familiar components.

The important change from the previous pivots is the order of decisions: identify a measurable scientific failure in an accessible dataset, establish where the strongest existing method fails, and then derive the learning method that addresses it. The previous rare-event operator and vascular corrector remain candidates, not inherited winners.

## Scope and evidence quality

You confirmed four H100 GPUs, mentorship from Sifan Wang and Lu Lu, a February 2027 target, and **no wet lab, experimental collaborator, or unpublished biological data**. These constraints favor mathematical/computational contributions backed by public perturbation experiments. They do not rule out excellent biophysics; they rule out assuming a future experimental campaign will validate a proposed mechanism.

The review covers 40 consolidated routes, with deeper evidence files for [vascular and general methods](#part-2), [stochastic and molecular biology](#part-3), [tissue and inverse problems](#part-4), and [active matter and microbial systems](#part-5). A final challenge to the shortlist examined [immune and measurement mechanics](#part-6), [energetics and evolution](#part-7), and [motors, translation and whole-cell allocation](#part-8). The [source register](#part-10) records publication status and inspection depth. The [search protocol](#part-9) explains coverage and omissions.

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
| 1 | Geometry-to-WSS/velocity prediction | Physics-constrained vascular GNNs and operator benchmarks | Retain existing work as a comparator; reject a generic new architecture as the main contribution. [Evidence](#part-2) |
| 2 | Coarse CFD plus learned correction | Multifidelity DeepONets, graph hierarchies, residual/Newton corrections | Conditional practical fallback; must establish a new transfer/error principle and beat complete classical cost. [Evidence](#part-2) |
| 3 | What imaging can determine about shear | Inverse operators, uncertainty, profile-based observability | Conditional mathematical route; needs a credible measurement model and a useful output, not arbitrary ambiguity. [Evidence](#part-2) |
| 4 | Compliance, thrombosis, vascular treatment | Multiphysics GNNs already couple flow, platelet transport and reactions | Defer without independent endpoint validation; adding equations is not sufficient novelty. [Evidence](#part-2) |
| 5 | Microvascular cell mechanics and oxygen | Cell-deformation surrogates and multiscale models | Potential closure problem; paired data and network-scale validation remain unresolved. [Evidence](#part-2) |
| 6 | Glymphatic/CSF transport | PINN MRI inversion, moving-wall AIV, brain-wide Darcy-informed inference | Important inverse ambiguity; a new velocity-map surrogate is weak. [Evidence](#part-2) |
| 7 | Pulmonary delivery and airway mechanics | Mechanics-informed RL for surfactant protocols | Defer; treatment endpoint and independent validation are limiting. [Evidence](#part-2) |
| 8 | PK/PD and compartment dynamics | Neural/fractional compartment inference and classical analytic estimators | Reject small-ODE PINN replacement; retain only a demonstrable new inference/decision capability. [Evidence](#part-2) |
| 9 | Physical treatment fields: electroporation/ultrasound | Learned field solvers with numerical corrections | Conditional numerical-method route; field accuracy does not establish treatment success. [Evidence](#part-2) |
| 10 | Cardiac waves, reentry and pacing | Cardiac PINOs, parameter PINNs, active activation mapping | Conditional later application; event prediction and held-out hearts matter more than voltage MSE. [Evidence](#part-4) |
| 11 | Ion-channel kinetics and electrical measurements | Hybrid neural ODEs, artifact correction, multiprotocol fitting and optimal protocols | Strong empirical alternative; cheap ODEs and nuisance/kinetic ambiguity make novelty demanding. [Evidence](#part-4) |
| 12 | Tissue constitutive/elasticity inference | PINNs, experimental nonlocal operators, inverse constitutive operators | Conditional mathematical route; verify public specimen/loading data before choosing it. [Evidence](#part-4) |
| 13 | Cell forces and mechano-transcriptomics | Static/dynamic force inference and spatial transcriptomics integration | Useful inference audit; causal force mechanisms require suitable perturbations. [Evidence](#part-4) |
| 14 | Wound healing and collective migration | Biologically informed equation learning from scratch assays | Good benchmark, weak standalone novelty; migration/proliferation ambiguity already studied. [Evidence](#part-4) |
| 15 | Glioma growth, infiltration and recurrence | GliODIL, 3D inverse PINNs, PREDICT-GBM public multicenter benchmark | Strong application data, crowded methods; recurrence prediction is not validated treatment benefit. [Evidence](#part-4) |
| 16 | Microscopy-to-physical-dynamics inference | Physics-based restoration and likelihood-based diffusion inference | Useful component of another project; independent kinetic truth is the bottleneck. [Evidence](#part-4) |
| 17 | Rare biochemical events under time-varying signals | NeSO, DeepSKA, REACT, escape operators and classical rare-event solvers | Keep conditional; reject generic log-probability or reaction-prefactor novelty. [Evidence](#part-3) |
| 18 | Controlled single-cell gene expression/signaling | Deep predictive control, mechanistic/Bayesian signal inference, controlled operators | Highest priority for empirical problem discovery; new method still must be derived. [Evidence](#part-3) |
| 19 | Cell fate from snapshot transcriptomics | Physics-informed SDEs, pseudodynamics, neural transcriptional kinetics | Defer for mechanism/intervention claims unless longitudinal/perturbation information resolves ambiguity. [Evidence](#part-3) |
| 20 | Protein dynamics and thermodynamic ensemble transfer | Transfer operators, equilibrium-informed learning, temperature-conditioned models | Generic physics/temperature transfer is occupied; isolate a distinct kinetic failure. [Evidence](#part-3) |
| 21 | Non-Markovian molecular coarse-graining | Memory-aware networks and probabilistic reduced dynamics | Best computational-method stretch; prove a new kinetic capability beyond existing memory models. [Evidence](#part-3) |
| 22 | Binding/unbinding and rare molecular transitions | Learned committors, adaptive path sampling, kinetic uncertainty propagation | Scientifically valuable but demanding; force-field truth and rare-event reference cost are major limits. [Evidence](#part-3) |
| 23 | Active nematics and cell collectives | Experimental PDE discovery, activity inference and learned closures | Conditional missing-physics problem; generic forecasting/discovery is already strong. [Evidence](#part-5) |
| 24 | Condensate phase diagrams and material dynamics | Condition-aware sequence models, active phase mapping and transfer | Reject phase-label prediction as fresh novelty; kinetic observability would need richer data. [Evidence](#part-5) |
| 25 | Min/Turing/morphogen patterning | Turing-foam theory, topology theory, partial-observation inversion | Defer as main project; a pattern emulator does not explain its mechanism. [Evidence](#part-5) |
| 26 | Mechanical memory in migration/tissues | Experimental cortical memory and matrix-memory models | Compelling science; crucial raw histories/code not presently public in the key source. [Evidence](#part-5) |
| 27 | Spatial microbial antibiotic protection | Reaction–diffusion and stochastic models with real spatial/dose experiments | Strong conditional PDE testbed; first try dimensionless classical models. [Evidence](#part-5) |
| 28 | Dynamic metabolism and hidden fluxes | dAMN, flux-cone learning, supported probability models, dFBA UQ | Conditional method route; observed growth is not internal-flux ground truth. [Evidence](#part-5) |
| 29 | Microbiome, community perturbations and invasion | MDSINE2, resource-based inference and experimental interaction/dispersal models | Public data but few independent donor ecosystems; strong simple invasion models challenge ML need. [Microbiome evidence](#part-5), [invasion evidence](#part-7) |
| 30 | Cilia, pumping and intracellular transport | Waveform ML and operator-assisted physical-device design | Defer until paired motion/flow/perturbation data are verified. [Evidence](#part-5) |
| 31 | Immune recognition and force-dependent bonds | Kinetic proofreading, optogenetic lifetime tests, catch-bond models and single-molecule force data | Serious reserve; measurement-aware mechanism claims need more than pooling unlike assays. [Evidence](#part-6) |
| 32 | Mechanosensitive channels and deformation-to-calcium | Public paired mechanical stimulation/imaging, existing fits, PIEZO1 structure/perturbations | Conditional reserve; substrate displacement and fluorescence do not identify membrane tension or channel kinetics. [Evidence](#part-6) |
| 33 | Force-dependent molecular folding | Physical simulation-based inference already models landscape and instrument uncertainty | Empirical extension of molecular-memory candidate; requires a demonstrated failure beyond hidden-state baselines. [Evidence](#part-6) |
| 34 | Neural calcium/spike and perturbation inference | Joint all-optical inference, CASCADE, MLSpike/OASIS and new ground-truth benchmarks | Defer unless a paired intervention/ground-truth corpus supports the exact claim. [Evidence](#part-6) |
| 35 | Plant light-response and photosynthetic dynamics | Biochemical and dynamical photosynthesis models and mechanistic inference | Conditional; measured gas exchange/fluorescence may constrain only combinations of mechanisms. [Evidence](#part-7) |
| 36 | Mitochondrial energetics and defect inference | Mechanistic models plus experimental/ML parameter inference | Defer generic inversion; observability and experimental calibration dominate. [Evidence](#part-7) |
| 37 | Antibiotic sequence response and evolution | Cellular hysteresis, evolutionary models and antibiotic-cycling RL | Additional audit candidate with recorded sequences; genotype and adaptation cannot be inferred from growth alone. [Evidence](#part-7) |
| 38 | Molecular motors and mechanochemistry | Physical SBI, autoregressive HMM probe correction and thermodynamic inference | Serious reserve with real force traces; protein-construct changes confound some apparatus comparisons. [Evidence](#part-8) |
| 39 | Ribosome traffic and translation | Riboformer and 2026 seq2ribo already combine learned prediction with mechanistic structure | Reject generic physics-informed profile prediction; static occupancy does not identify absolute flux. [Evidence](#part-8) |
| 40 | Whole-cell resource allocation and proteostasis | Reserve/flux-parity models, folding-aware metabolism and whole-cell simulators | Defer broad operator effort; few independent shifts and strong low-dimensional models. [Evidence](#part-8) |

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

The [molecular evidence review](#part-3) identifies direct competitors including MEMnets, probabilistic coarse dynamics, transferable molecular operators, Boltzmann-informed operators, DynaMode and rare-event kinetic uncertainty methods. Several are recent preprints; their claims deserve scrutiny, but they block broad “first physics-informed kinetic operator” language.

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

This is a more direct sequence-validation opportunity than the fixed-dose spatial archive. [Batra et al.](https://elifesciences.org/articles/68876) publish measured responses to antibiotic sequences, with [source spreadsheets](https://elifesciences.org/articles/68876/figures). The table audit found 180 lineages and 8,498 growth observations in the detailed Figure 1 sheet, covering one three-drug set through 48 transfers. The headline study size must not be interpreted as 756 independent, fully accessible raw trajectories. Some further time-course tables contain summaries rather than individual trajectories; replicate lineages also share preculture founders. The [coverage appendix](#part-7) documents exact file contents and limits.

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


<a id="part-2"></a>

# Vascular alternatives, adjacent transport, and methods that cannot be claimed as new

Research date: 22 September 2026, America/Chicago. Advisory evidence, not new experimental results. Source IDs refer to `sources_root.json`. Peer-reviewed status establishes provenance, not correctness; no cited implementation was reproduced in this review.

## What the existing work supports

The current checkout contains a report documenting a 12.96% within-family WSS result and much worse whole-family transfers. `reports/family_leakage/family_leakage.tex` records both the family controls and a split overwrite that invalidated an apparent improvement. These are historical reported results checked in the current files, not rerun here. The implication is specific: the favorable test measured similarity to training anatomy. It does not prove all vascular operators fail or that all of biophysics is saturated.

The dataset paper [R01](https://arxiv.org/abs/2505.14717) describes 10,660 shapes derived from 427 original geometries. Independent parent identity, not file count, is therefore the starting sampling unit. The official [repository](https://github.com/Xigui-Li/Aneumo) now describes additional transient material and distinguishes released velocity/pressure from WSS/transient uploads. This is a living resource; a future experiment must pin the actual release, files, units and parent metadata. Old local availability statements should not be treated as current universal claims.

Earlier advisory reports also understated CFD capability. A current read of `/home/isaaclin/Downloads/const_3D_shape/pinn-aaa/cfd/DATA_NOTES.md` records eight converged OpenFOAM v2412 simpleFoam runs on one idealized AAA mesh with 1,203,840 interior cells and reported runtimes of 91–112 seconds. That is evidence of prior solver use, not a live installation, an independent-anatomy dataset, a mesh-converged wall-stress reference, or equivalent speed on other geometries. This review neither assumes CFD is unavailable nor silently converts those runs into patient-specific validation.

## Nine vascular and transport routes

| Route | Scientific question and possible contribution | Closest existing work | What would justify proceeding | Main rejection condition |
|---|---|---|---|---|
| V1. Anatomy-to-WSS surrogate | Can a transferable representation preserve wall quantities on independent anatomical families? | Physics-constrained hemodynamic GNN [R03](https://www.nature.com/articles/s41746-026-02404-z); Aneumo [R01](https://arxiv.org/abs/2505.14717) | A new representation/learning result, adequate independent parents, externally generated reference, endpoint and cost advantage | New architecture name, same solver labels, modest L2 improvement, or another contaminated split |
| V2. Coarse simulation plus learned correction | Can inexpensive physics recover transferable sufficient information for difficult wall outputs? | Multifidelity DeepONet [R05](https://doi.org/10.1016/j.jcp.2023.112462), graph U-Net [R04](https://arxiv.org/html/2412.15372v1), residual correction [R06](https://arxiv.org/abs/2210.03008) | Explain and demonstrate a new general mechanism of transfer or functional error reduction beyond existing correction schemes | Coarse solver, refinement, interpolation, or one Newton step matches the complete accuracy–cost curve |
| V3. Observation-compatible flow/WSS ambiguity | Which wall functionals can imaging actually determine despite uncertain geometry, flow and observation physics? | Existing inverse operators [R08](https://proceedings.iclr.cc/paper_files/paper/2025/file/cbe1fd3136e0f049bb8bc104231ccb99-Paper-Conference.pdf); prediction profile likelihood [R11](https://link.springer.com/article/10.1186/1752-0509-6-120) | A nontrivial ambiguity result that persists under physically justified bounds and improves an actual measurement decision | Free nuisance parameters manufacture ambiguity; no empirical measurement model; classical optimization already gives useful bounds cheaply |
| V4. Compliance, thrombus or treatment expansion | How do flow, transport and biochemical reactions change a measurable treatment endpoint? | Thrombosis multiphysics GNN [R19](https://doi.org/10.1016/j.compbiomed.2026.111649); network inverse PINO [R20](https://link.springer.com/article/10.1007/s10439-026-04219-1) | New mechanism or learning principle plus independent observable validation | Adding more equations multiplies unvalidated assumptions and presents simulator agreement as treatment benefit |
| V5. Microvascular cell mechanics/oxygen | Can a learned closure preserve network perfusion or oxygen-delivery failure across cell properties? | Platelet DeepONet [R28](https://pmc.ncbi.nlm.nih.gov/articles/PMC12467900/) is adjacent prior art, not an oxygen model | Cross-scale closure with accurate oxygen/perfusion functionals and credible cell/network references | A cell-shape predictor alone does not establish organ transport; public paired data and complete simulator budget remain unresolved |
| V6. Glymphatic/CSF transport | Distinguish flow, dispersion, permeability and tracer-measurement effects | MRI PINN [R21](https://www.nature.com/articles/s41598-022-19157-w), moving-wall AIV [R23](https://hajim.rochester.edu/me/sites/kelley/papers/Toscano2024.pdf), MR-AIV [R22](https://doi.org/10.1126/sciadv.aeb0404) | Observable functional bounds or a mechanism-discriminating result across independent tracer conditions | Another smooth inferred velocity map, without evidence that the data determine that map |
| V7. Pulmonary liquid/drug delivery | Can anatomy and mechanics explain failure of transport interventions? | Mechanics-informed RL already optimizes surfactant delivery [R24](https://doi.org/10.1371/journal.pcbi.1014629) | A new robust control/closure principle with sensitivity to the biological endpoint, validated beyond generated airways | Optimization of a convenient coverage reward alone; available public intervention validation not established |
| V8. Pharmacokinetics/pharmacodynamics | Can sparse concentration measurements support transport and response prediction? | CMINNs [R25](https://pmc.ncbi.nlm.nih.gov/articles/PMC11701831/), identifiability benchmark [R26](https://arxiv.org/abs/2606.12658) | A high-dimensional or repeated-query task where learned physics beats nonlinear mixed-effects, analytic fits and numerical ODE solvers | A two-compartment PINN, fractional derivative fit, or unidentifiable tissue concentration claim |
| V9. Physical treatment fields | Can ultrasound/electroporation/radiation models predict a useful dose functional reliably? | Hybrid neural/numerical electroporation [R27](https://doi.org/10.1016/j.cmpb.2026.109408) | New solver/uncertainty method and independent phantom or public experimental validation | Field-map speed alone or unsupported tissue-damage efficacy; equipment-free validation access unresolved |

These are route assessments, not proof that every subproblem in the domain is occupied. V5 and V9 were screened less deeply than V1–V4; their data bottleneck and weaker mentor/domain fit currently prevent promotion. Anatomy transfer remains an important problem. The review rejects its generic proposed solution, not its importance.

## What the multifidelity paper actually does

Full-text inspection of Gladstone and Meidani [R04](https://arxiv.org/html/2412.15372v1), sections 2–4, confirms an established multifidelity graph hierarchy. Fidelity is mesh resolution; information passes between graph levels; examples include elasticity and vehicle aerodynamics. It is not a demonstration that any coarse-flow conditioning solves new-patient WSS transfer. Thus it is a mandatory comparator, not a complete preemption of every possible vascular correction result. Howard et al. [R05](https://doi.org/10.1016/j.jcp.2023.112462) explicitly allow a numerical low-fidelity solver instead of a learned low-fidelity block. Simply feeding coarse CFD into a DeepONet therefore supplies no new methodological principle.

The best remaining vascular program would establish *when* a cheap physical calculation resolves geometry shift and *which* wall outputs remain unrecoverable. An informative test crosses independent parent anatomy, mesh refinement and solver configuration; compares direct coarse output, classical correction and existing multifidelity learning; and evaluates sensitivity/functional error rather than only field average. A positive general rule could be useful. It is neither demonstrated nor assured, and a clean benchmark alone is a different contribution from a new ML method.

## Prior-art barriers shared by every proposed pivot

| Attractive proposal | What already exists | What is still required |
|---|---|---|
| Infer biology with a physics-informed inverse operator | PI-DION learns inverse PDE operators and studies stability [R08](https://proceedings.iclr.cc/paper_files/paper/2025/file/cbe1fd3136e0f049bb8bc104231ccb99-Paper-Conference.pdf) | Specify a capability or analysis not furnished by existing inverse maps |
| Learn useful outputs despite unknown parameters | Prediction profile likelihood [R11](https://link.springer.com/article/10.1186/1752-0509-6-120), Profile-Wise Analysis [R12](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1011515) | New scalable representation or guarantee; the observation that outputs can be identifiable while parameters are not is old |
| Choose a better biological experiment with an operator | DINO Bayesian design [R09](https://arxiv.org/abs/2312.14810), identifiability-based minimal design [R13](https://doi.org/10.1038/s41540-023-00325-1), optimal control/model discrimination [R35](https://doi.org/10.1016/j.mbs.2026.109710) | An unresolved criterion/setting and actual data that can test it; simulator-selected experiments are not performed experiments |
| Let a neural term account for wrong physics | Gray-box identification [R14](https://arxiv.org/abs/2304.14214), discrepancy-aware active design [R10](https://arxiv.org/abs/2502.05372) | Show the discrepancy is learnable and transfers; avoid letting it absorb every mechanistic error |
| Add uncertainty and a trust gate | Physics-informed conformal/causal shift modeling [R18](https://arxiv.org/abs/2403.15025); September 2026 identifiability-aware calibrated inversion [R17](https://doi.org/10.1016/j.cnsns.2026.110801) | Explicit sampling/shift assumptions and useful widths; broad biological shift does not inherit exchangeable calibration guarantees |
| Learn transitions, branches or instability boundaries | Local equation-free operators already perform stability and bifurcation analysis [R15](https://www.nature.com/articles/s42256-026-01265-1) | New error control near instability or new biological result, compared with numerical continuation and known operator tools |
| Prove a small residual means trustworthy science | Residual correction [R06](https://arxiv.org/abs/2210.03008) and inverse stability [R08](https://proceedings.iclr.cc/paper_files/paper/2025/file/cbe1fd3136e0f049bb8bc104231ccb99-Paper-Conference.pdf) are conditional mathematical results | Demonstrate assumptions, observation fidelity and model discrepancy; sampled training residual alone is insufficient |

The recent calibrated-inversion article is a close conceptual collision located through publisher excerpts, not a fully verified theorem or reproduced algorithm. It should trigger full reading, not an unsupported assertion that the problem has been solved. The same distinction applies to every paper whose access level is only abstract/excerpt.

## Why partial-observation intervention prediction could still be worth testing

The candidate question is whether an algorithm can efficiently distinguish intervention predictions that are constrained by existing observations from those that depend on hidden, unidentifiable biology. This is an established scientific question. The *possible* new contribution is a computational learning principle that represents the relevant uncertainty without reconstructing an arbitrary single hidden mechanism, and that retains useful accuracy under specified changes of input protocol.

For data D, model class M, observation map H and predeclared noise/discrepancy allowance, define a feasible collection C(D). For a queried protocol u and biological or measured functional J, the desired response range is the infimum and supremum of J over C(D). This construction is classical constrained inference. Replacing its optimizer by a network is not automatically publishable. A substantive candidate must make the extremal problem scalable or establish a new error bound, and provide feasible witness models so predicted ranges are not just asserted.

Two cautions are decisive. First, an ensemble samples a prior/posterior; it does not prove it found all compatible extremes. Second, a feasible maximum found by local optimization is a lower bound on the true maximum, not a certified outer bound. Analogously, a feasible minimum is an upper bound on the true minimum. Learned witness pairs can demonstrate ambiguity but cannot certify that no greater ambiguity exists. Certification requires additional assumptions or optimization guarantees. Missing biology outside M remains outside any guarantee.

Public optogenetic observations [R29](https://www.nature.com/articles/s41467-024-46361-1) give a much stronger starting empirical test than arbitrary synthetic waveforms. Yet their existing neural predictor and control system already work well. The proposed method must solve a demonstrable remaining problem—such as statistically resolved protocol-dependent distribution errors—and outperform a matched probabilistic recurrent baseline and fitted mechanistic filter. We have not established that such a failure remains in the data.

There are further direct collisions: [predictive state representations](https://web.eecs.umich.edu/~baveja/Papers/uai2004psr.pdf) represent state through controlled future observations; [Rao-Blackwellized gene-network filtering](https://pmc.ncbi.nlm.nih.gov/articles/PMC11162465/) already uses master-equation structure; [SINGER](https://proceedings.iclr.cc/paper_files/paper/2025/file/5b288823575bb29654b0953a251e933b-Paper-Conference.pdf) studies structured operator evolution; and [September 2026 Chernoff/envelope operators](https://arxiv.org/abs/2609.02727) address semigroups including model uncertainty. These make a generic filtering-plus-composition proposal inadequate. A new result must be narrower and explicit. For time-dependent inputs, use an input-conditioned two-time evolution family or an augmented state; do not impose an autonomous semigroup on measured fluorescence when hidden-state memory makes that property false.

## Cost and significance tests

For amortized computation, compare total costs. If T_train includes simulations, tuning and preprocessing, and c_classical and c_learned include all per-query corrections and observation inference, the approximate break-even query count is T_train/(c_classical − c_learned), only when the denominator is positive. A 1,000-fold inference-only speedup can be irrelevant for a small number of inexpensive ODE queries. Four H100s do not change that arithmetic.

Strong computational biophysics need not include a new wet-lab experiment. It does need contact with a real scientific uncertainty: independent experimental data, a new analytical result about accepted models, or a validated computational result enabling analysis that was previously impractical. The validity claim should match its evidence. Neither simulation labels nor an important disease name validate patient outcomes.

## Publication and competition distinctions

Nature's [criteria](https://www.nature.com/nature/for-authors/editorial-criteria-and-processes) concern originality, scientific importance and interdisciplinary conclusions. No architecture family guarantees these. A strong specialist or computational-methods paper can advance the field; previous advice assigning precise venue ceilings or prize odds to unperformed projects was not justified.

[ISEF judging](https://www.societyforscience.org/isef/grand-award/criteria/) includes research quality, execution, creativity, communication and independence. [Davidson Fellows](https://www.davidsongifted.org/gifted-programs/fellows-scholarship/eligibility/) evaluates completed significant work and depth of understanding; this literature review is preparation, not itself an eligible accomplishment. [STS](https://www.societyforscience.org/regeneron-sts/application-requirements/) evaluates an independent research report as part of a broader application. Its 2027 deadline is 5 November 2026 at 8 p.m. Eastern. February 2027 is therefore not an STS 2027 research deadline. The 2027 Davidson date and the user's local qualifying-fair dates were not established here.


<a id="part-3"></a>

# Stochastic and molecular biophysics: adversarial route review

Reviewed 22 September 2026. This is a broad, targeted primary-source search, not proof that every paper or possible direction has been exhausted. Journal articles, preprints, datasets and author repositories are distinguished in `sources_stochastic.json`. The user's constraints are four H100s, no experimental collaborator or new wet-lab work, and a February 2027 target. No candidate below has established algorithmic novelty. The rank is a recommendation about what to falsify first, not a prediction of publication or competition success.

## Decision

The most actionable biological route is **prediction under previously recorded perturbation protocols when the biologically relevant state is only partially measured**. Two unusually useful public datasets contain actual inputs and longitudinal responses: optogenetic bacterial gene expression and optogenetic mammalian ERK signaling. They support separate biological demonstrations of a common mathematical method. They do not justify pooling their biology, claiming that an unperformed intervention works, or claiming new treatment schedules.

The strongest computational alternative is **knowing when learned molecular kinetics are unreliable because a reduced representation hides slow state**. This must advance observable-specific kinetic error or sample allocation, not merely add a memory network, thermodynamic constraint or uncertainty head. All three already have substantial prior art. A third, riskier branch is a reaction-network rare-event estimator whose real contribution survives strong unbiased estimators and transfers across genuinely new mechanisms. It is not favored merely because the prior project already proposed it.

## Eight routes and their actual obstacles

| Route | Why it matters | What is already done | Public-data/computation boundary | Recommendation |
|---|---|---|---|---|
| 1. Controlled, partially observed single-cell dynamics | Mechanistic forecasts often fail when a different input exposes hidden state | Deep MPC gene control, Bayesian gene-expression filtering, mechanistic Bayesian ERK inference; controlled latent operators are old | Real perturbation records exist; new prospective tests do not | First feasibility gate; method principle remains unresolved |
| 2. Rare biochemical events across reaction mechanisms | Switching, extinction and low-probability failures are expensive | DeepCME, DeepSKA, NeSO, PIPE, escape-DeepONet, neural importance sampling, REACT | Exact simulators are accessible; biological validation is the bottleneck | Reserve; generic operator proposal rejected |
| 3. Antibiotic persistence and lineage memory | Cell history influences heterogeneous survival | Gene-expression predictors, genealogical three-state models, age/pole studies | Public mother-machine data; few independent experiments and uneven interventions | Biological extension only after a much narrower supported question |
| 4. Cell fate from single-cell snapshots | Population dynamics and fate transitions have broad importance | PI-SDE, Pseudodynamics+, NeuroVelo, density PINNs | Snapshots and destructive assays do not identify individual trajectories or arbitrary interventions | Reject generic PINN/landscape proposal |
| 5. Molecular kinetics and ligand residence time | Equilibrium accuracy can coexist with wrong transition rates | ITO/TITO, MDGen, REACT, neural committors, modern AIMMD; kinetic UQ preprint | Public MD and binding rates exist but transition statistics and force-field fidelity are limiting | Conditional high-risk alternative |
| 6. Thermodynamic coarse graining with memory | Projection creates memory; matching equilibrium does not fix dynamics | MEMnets, PFCG, non-Markovian GENERIC and learned reduced stochastic dynamics | High-frequency trajectories needed; many public protein datasets are too sparsely saved | Best purely computational branch if a rigorous new error principle appears |
| 7. Condensate material properties and phase behavior | Dynamics, partitioning and material state matter beyond a phase boundary | Active learning of phase/mobility tradeoffs and sequence-to-phase free energies | Extensive simulator access; broadly comparable experimental dynamic datasets not established here | Do not commit without a concrete falsifiable data-supported observable |
| 8. Protein allostery/variant ensembles | Functional conformational changes are important | BioEmu, transferable coarse-grained models, ensemble inference and dynamics generators | Large competing models; homolog/fold leakage; few independent kinetic/mechanistic labels | Reject broad foundation-model ambition for this time budget |

### 1. Controlled single-cell forecasting: strongest data opportunity, not a discovered method

[Deep model predictive control of gene expression in thousands of single cells](https://www.nature.com/articles/s41467-024-46361-1) (Nature Communications, 2024) already trains an LSTM from light inputs and microscopy, controls expression, compares simpler models, and connects controlled tetA expression with survival/growth. Its random-input training/validation acquisitions comprise seven experiments, despite tens of thousands of cell traces. Longer history reportedly gives little gain beyond about 1.5 hours. These are serious ceiling and independence problems for a new project, not minor caveats. The original mean-prediction/control task is not an open novelty claim.

[Optogenetic actuator–ERK biosensor circuits identify MAPK network nodes that shape ERK dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC9189677/) (Molecular Systems Biology, 2022) supplies a second, more complex system: light perturbation, ERK-KTR measurements, pulse protocols and molecular perturbations. It already fits a feedback-containing pathway model, explicitly models the fluorescent observation process, and performs Bayesian inference. Therefore “physics + hidden state + observation model” is insufficient. [Data and scripts](https://data.mendeley.com/datasets/st36dd7k23/2) are publicly archived; the [LFNS model/inference repository](https://github.com/Mijan/LFNS_optoFGFR) provides a demanding mechanistic baseline.

The mathematical ancestry also matters. [Neural CDEs](https://papers.neurips.cc/paper/2020/hash/4a5876b450b45371f6cfe5047ac8cd45-Abstract.html) handle partial observations and irregular time series; [controlled Koopman theory](https://epubs.siam.org/doi/10.1137/16M1062296) incorporates inputs; [compositional Koopman models](https://koopman.csail.mit.edu/) learn shared control structure. [Conditional-Gaussian Koopman networks](https://www.sciencedirect.com/science/article/pii/S004578252500461X) already learn latent dynamics with filtering. [Bayesian stochastic gene-expression control](https://www.osti.gov/servlets/purl/1995686) already uses chemical-master-equation state estimation. Root's parallel search additionally identifies predictive-state representations, observable operator models, Rao–Blackwellized CME filters and September 2026 uncertainty-envelope operators. Any final method claim must compare against these, not just vanilla PINNs.

### 2. Rare biochemical operators: direct novelty attack

The relevant prior art forms a dense chain:

- [DeepCME](https://pmc.ncbi.nlm.nih.gov/articles/PMC8687598/) (PLoS Computational Biology, 2021) learns backward-equation solution statistics and sensitivities.
- [Neural-network solutions to stochastic reaction networks](https://www.nature.com/articles/s42256-023-00632-6) (Nature Machine Intelligence, 2023) uses autoregressive distributions for CME evolution, including multimodality and time-dependent rates.
- [PIPE](https://proceedings.mlr.press/v211/wang23a.html) (L4DC, 2023) learns generalizable risk probabilities and gradients with physics and Monte Carlo supervision.
- [NeSO](https://arxiv.org/abs/2508.20288) (2025 preprint examined) maps system dynamics to stochastic risk using constrained spline operators.
- [DeepSKA](https://arxiv.org/html/2512.06294v1) (December 2025 preprint) combines spectral reaction-dynamics approximation with simulation-based importance sampling/control variates. Parameter variation and partial-observation filtering are explicit future extensions, which makes them conceivable openings but does not make an obvious extension a substantial contribution.
- [Escape-DeepONet](https://www.sciencedirect.com/science/article/pii/S0307904X26001277) (2026 journal article; abstract/section excerpts examined) predicts escape quantities and paths across parameters, including a gene-regulation example.
- [REACT](https://arxiv.org/html/2604.13213v3) (April 2026 preprint, July revision) uses stochastic optimal control and value matching for committors, reactive sampling and rates. Its appendix already treats discrete Markov chains. “Replace diffusion with reactions” is not a sufficient delta.
- [Learning-based importance sampling for stochastic reaction networks](https://link.springer.com/article/10.1007/s11222-023-10222-6) (Statistics and Computing, 2023) learns control-based samplers. [Moment-based chemical-network control variates](https://arxiv.org/abs/1905.00854) are an additional inexpensive baseline.

The remaining bar is exact-estimator efficiency plus transfer over network structure and control protocols, with cost measured at fixed error. Positivity, probability normalization, stoichiometric conservation, semigroup consistency, parameter conditioning and an OOD split are desirable properties, not by themselves a new learning principle. A methods contribution may be valid on computational models, but claims about actual persistence or cell-fate mechanisms require observational/perturbational evidence beyond the simulator that generated training labels.

### 3. Antibiotic persistence: important biology, dangerous simplifications

[Lineage-dependent variations in single-cell antibiotic susceptibility](https://www.nature.com/articles/s41467-025-59807-x) (Nature Communications, 2025) already links kinship with response and supplies a three-state genealogical model. [A link between aging and persistence](https://journals.asm.org/doi/abs/10.1128/aac.01313-24) (2025) has public [Dryad mother-machine tables](https://datadryad.org/dataset/doi%3A10.5061/dryad.7d7wm3845), about 1.28 MB, with growth, old/new-pole lineage and perturbation conditions. [Combined expression-dynamics prediction](https://www.sciencedirect.com/org/science/article/pii/S2379507725001187) (mSystems, 2025) already tests whether multiple reporters improve survival prediction.

Biological universality is unsupported. [Limited impact of Salmonella stress and persisters on antibiotic clearance](https://www.nature.com/articles/s41586-024-08506-6) (Nature, 2025) challenges some simple persistence explanations and endpoint interpretations. [A 2026 uropathogenic E. coli study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12864937/) reports survival not determined by single-cell growth rate alone. A model that labels every slow cell a persister would build the desired answer into the physics.

Leakage unit: entire experimental day, device/chamber, founder colony/lineage and antibiotic protocol; all descendants and time windows remain together. Random cells or windows leak inherited state and environmental variation. Report effective independent experiments, not only cell count. Without new experiments, estimates for protocols absent from the archives are hypotheses, not validated intervention benefits. This route is strongest as an external stress test of route 1 after confirming sufficient protocol replication and comparable metadata.

### 4. Cell-fate landscapes: reject the generic direction

[PI-SDE](https://pmc.ncbi.nlm.nih.gov/articles/PMC11373338/) (2024) already regularizes stochastic neural dynamics using a landscape equation. [Pseudodynamics+](https://www.biorxiv.org/content/10.64898/2025.11.30.691399v1) (December 2025 preprint) uses PINNs, population sizes and lineage-informed checks to separate growth from motion through cell state. [NeuroVelo](https://pmc.ncbi.nlm.nih.gov/articles/PMC13030976/) (2026) combines interpretable projections, neural ODEs and RNA-velocity physics. [Density PINNs for signaling heterogeneity](https://pubmed.ncbi.nlm.nih.gov/38370126/) (2023/2024) already solve distribution-level inverse problems.

An inferred transcriptomic potential is not automatically a physical free-energy landscape. Snapshot density change can arise from transport, birth/death, selection or measurement. An operator trained on pseudotime generated from the same cells cannot independently establish true trajectories. Split by donor, experimental batch, perturbation and lineage when present. A serious alternative would target an identifiable intervention response or a rigorous non-identifiability result with lineage/absolute-count validation; a generic new landscape architecture should be rejected.

### 5. Molecular kinetics and binding: high value, equally dense competition

[ITO](https://arxiv.org/abs/2305.18046) (NeurIPS 2023) learns transition distributions over multiple timescales. [Boltzmann-prior ITO](https://arxiv.org/abs/2410.10605) (ICLR 2025) adds equilibrium priors. [TITO](https://arxiv.org/abs/2510.07589), published in Science Advances in April 2026 (DOI 10.1126/sciadv.aed2333), transfers molecular transition models across molecules and timesteps. [MDGen](https://arxiv.org/abs/2409.17808) (NeurIPS 2024) generates trajectories and conditional paths. [DynaMode](https://arxiv.org/abs/2607.04134) (July 2026 preprint) uses spectral temporal representations and temperature-conditioned protein dynamics. Equilibrium/flexibility performance is not identical to kinetic-rate accuracy, but these papers kill broad “first physics-informed transferable molecular operator” claims.

Uncertainty is not untouched either: [Girsanov reweighting for rare-event kinetic uncertainty](https://arxiv.org/abs/2607.13757) (July 2026 preprint) combines adaptive multilevel splitting, path reweighting, uncertain interaction models and rate bounds. [Accelerated descriptor-free binding path sampling](https://arxiv.org/abs/2607.15101) (July 2026 preprint) uses a shared equivariant committor, basin-restricted bias and AIMMD; it reports rates over an enormous residence-time range. These claims need reproduction rather than uncritical acceptance, but they must be confronted.

Public binding-rate resources such as [KOFFI](https://academic.oup.com/database/article/doi/10.1093/database/baz101/5585575) are useful but heterogeneous. Binding affinity is not a dissociation rate; assay temperature, construct, buffer and method matter. [Experiment-guided milestoning refinement](https://pubs.acs.org/doi/10.1021/acs.jctc.4c01436) (JCTC, 2025) already addresses model discrepancy using measured kinetics. Strong baselines include milestoning/SEEKR, weighted ensemble, transition-path sampling, AMS, MSM/GME, neural variational committors, and neural DGA. Public availability of a rate table does not imply availability of sufficient unbiased trajectories for a claimed kinetic ground truth.

Leakage must group protein family/fold, homologous binding sites, ligand scaffold, trajectory parent and simulation replicas. Testing a held-out frame or homolog while training on the same binding pocket is the molecular version of the user's original family-leakage failure.

### 6. Thermodynamic memory: rigorous computational alternative

[MEMnets](https://pubmed.ncbi.nlm.nih.gov/40495006/) (Nature Computational Science, 2025) minimizes an integrated memory-kernel bound to find slow collective variables and demonstrates biomolecular examples. [Probabilistic Forecasting for Coarse-Grained Molecular Dynamics](https://pubmed.ncbi.nlm.nih.gov/42013207/) (JCTC, April/May 2026) explicitly compares Markov and finite-history probabilistic models, including kinetics. Its [public repository](https://gitlab.com/pak-group/pfcg_m01) warns that complete ensemble coverage and very finely sampled trajectories are needed. [Non-Markovian stochastic reduced dynamics](https://arxiv.org/abs/2210.05814) and [thermodynamically constrained non-Markovian learning](https://www.sciencedirect.com/science/article/abs/pii/S0021999120307567) predate both. Learning a memory kernel or enforcing energy/entropy structure alone is not open territory.

The possible scientific target is sharper: distinguish finite-sample uncertainty, force-field uncertainty, and **projection-induced kinetic bias**, then provide a computable criterion for deciding which extra observation/history/simulation would reduce a specified rate error. This is a hypothesis for further novelty search and mathematics, not an algorithm delivered by this review. A successful result could reveal why models with similar equilibrium ensembles predict different rates, and when extra history actually repairs that failure. An unsuccessful result may show available trajectories cannot identify the proposed bound.

[mdCATH](https://pmc.ncbi.nlm.nih.gov/articles/PMC11604666/) offers 5,398 domains, five temperatures and five replicas with approximately 62 ms aggregate sampling, but saved coordinates/forces are spaced at 1 ns. It cannot automatically support a method needing tens-of-femtoseconds history. [ATLAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC10767941/) offers triplicate 100 ns trajectories for many proteins, useful for flexibility but not guaranteed to contain enough slow transitions. Data volume should not be confused with rate-label information. Short new simulations of small biomolecular systems are feasible with the available GPUs; reliable long-timescale validation on many protein families is not something to promise in advance.

### 7–8. Condensates and protein ensembles

[Active learning of thermodynamics–dynamics trade-offs in protein condensates](https://pmc.ncbi.nlm.nih.gov/articles/PMC10775998/) (PNAS, 2024) already combines simulation and learning to alter sequence-dependent phase/mobility trade-offs. [Sequence prediction of disordered-protein phase separation](https://pmc.ncbi.nlm.nih.gov/articles/PMC12002312/) (PNAS, 2025) combines CALVADOS and active learning. Thus “predict phase diagrams with physics” and “find sequences with desired material properties” are already occupied. A broader contribution might involve nonequilibrium, multicomponent material response with experimentally anchored observables, but no sufficient public intervention/aging/rheology dataset was verified in this search. Simulator-only results should be labeled model-relative.

[BioEmu](https://www.microsoft.com/en-us/research/wp-content/uploads/2024/12/accepted_paper.pdf) (Science, 2025) demonstrates large-scale equilibrium protein-ensemble emulation using extensive simulation and experimental information. It does not by itself solve kinetics, but sets a formidable equilibrium-model baseline. [A transferable coarse-grained protein model](https://pubmed.ncbi.nlm.nih.gov/40681718/) (2025) further narrows generic sequence-transfer claims. A narrow mechanistic allostery or variant study could matter, but finding independent functional/dynamic validation is the principal requirement; inventing another physics-guided protein generator is not the recommended project.

## Candidate hypotheses worth a short gate

### H1. Observable- and protocol-specific prediction limits in controlled cells

**Question:** Can one determine which recorded input sequences expose unobserved biological state, and make better calibrated forecasts for held-out protocol families without pretending to identify a unique hidden mechanism?

**Hypothesized learning contribution:** learn distributions over data-consistent latent mechanisms or predictive states, propagate those through piecewise controlled dynamics, and derive a useful relation between training excitation, model ambiguity and error on a specified future observable. The relationship must be mathematically or algorithmically new; composition and Bayes filtering themselves are not. Purely attaching an uncertainty head to a generator is rejected.

**Closest-art delta that must be demonstrated:** the original deepcellcontrol LSTM learns conditional mean forecasts; LFNS ERK models already infer mechanistic parameter uncertainty; Bayesian CME filters already estimate hidden molecular counts. A proposed method must improve held-out protocol distribution/tail prediction or produce a validated diagnostic of when such prediction is not supported, beyond these baselines and modern predictive-state/control methods. Novelty is unresolved.

**Critical mathematical caution:** a controlled time-varying system uses a two-time propagator and ordered input composition. A posterior update conditioned on a new observation is nonlinear. It is incorrect to impose a stationary linear semigroup directly on observed fluorescence or on the normalized belief update just because the latent Markov process has a generator.

**Baselines:** maturation/dilution ODE with mixed effects; source-paper model; Bayesian mechanistic model averaging and particle/Rao–Blackwellized filtering where feasible; quantile/density LSTM or GRU; neural CDE; controlled neural SDE; Koopman/predictive-state model; optional DeepONet. Match conditioning variables, compute and tuning effort. Forecast distributions should be assessed with proper scores, calibration, tail-event error and experiment-level uncertainty, not MSE alone.

**Public evaluation:** separate optogenetic gene-expression and ERK tasks; whole-day and whole-protocol splits; no random windows. Cross-system reuse means the learning principle and evaluation survive two systems, not one network trained across incompatible units. Retrospective tests can use only recorded pulse frequencies, RNAi/inhibitor conditions and gene-control protocols. Designs not present in these records remain computational proposals.

**Cheap falsification:** first audit the protocol counts and held-out input support. Fit original/simple/probabilistic recurrent baselines before any new operator. If errors are already near the measurement/replicate floor, if only batch confounding explains apparent extrapolation, or if independent protocol replication is too small, stop. On synthetic paired latent mechanisms with the same training observations but different held-out responses, test whether uncertainty detects ambiguity instead of issuing a confident invented forecast. This is necessary but not sufficient for biology.

### H2. A reliable kinetic observable under unresolved molecular memory

**Question:** Can an algorithm detect and bound errors in a transition rate caused specifically by omitting slow state, and choose an economical remedy?

**Closest-art delta:** MEMnets already minimizes a memory bound; PFCG already uses history; ITO/TITO already learn propagators; the Girsanov preprint already propagates force-field uncertainty. A valid contribution would need an observable-specific, finite-data treatment of projection bias and a useful corrective decision that these methods do not supply. Establishing that delta requires a further full-text theorem/assumption comparison.

**Baselines/data:** compare MSM, GME, history-augmented MSM, tICA/VAMP/SRV, MEMnets, PFCG and appropriate rare-event estimators. Start with exactly solvable metastable systems and a small peptide with adequately sampled public or newly simulated trajectories. Split complete trajectories; eventually separate sequences/families. Test several time resolutions and state projections, not just one best collective variable. Keep force-field-relative truth separate from experimental truth.

**Cheap falsification:** construct two processes with the same stationary observed distribution but different kinetics. Any method whose assurance ignores this distinction fails. Test whether the proposed diagnostic adds information beyond lag-time/Chapman–Kolmogorov checks and held-out autocorrelation. If its bound is vacuous or simply restates an existing generalized-memory result, kill or narrow it. Larger protein kinetics are contingent on sufficient observed transitions.

### H3. Unbiased rare-event transfer over controlled reaction mechanisms

**Question:** Can a learned shared estimator reduce total simulator work at fixed accuracy when reaction topology and intervention histories change?

**Closest-art delta:** DeepSKA provides spectral approximation plus correction; NeSO provides functional risk operators; REACT provides control-based rare-event learning including discrete chains. A topology-aware representation or hard generator constraint is not enough. The measurable result must be stronger estimator efficiency/generalization with exact or explicitly controlled bias, not smoother neural curves.

**Baselines:** SSA with exact binomial confidence intervals; finite-state projection/uniformization on tractable cases; weighted ensemble/splitting; control variates; neural importance sampling; DeepSKA correction and NeSO/PIPE where scope matches. Include pretraining, label generation, adaptation and inference in cost. Compare at multiple rare-event probabilities rather than only one lucky regime.

**Leakage/falsification:** entire parent reaction mechanism and control family are the unit. Rate changes on the same graph are interpolation, not mechanism transfer. Two-week gate on a few tractable networks: if classical methods already reach the demanded accuracy cheaply, or adaptation erases amortization, stop. Biological relevance needs a demonstrable response phenomenon beyond Schlogl and toggle-switch toy labels.

## Verified public-data manifest: deepcellcontrol

[Zenodo record 8114649](https://zenodo.org/records/8114649), version 1.0.0, published 7 July 2023; the associated article is 2024. The record is approximately 2.4 GB total. Only landing pages and ZIP preview manifests were inspected; no large archive was downloaded. Actual array dimensions, tracking completeness and metadata values remain unverified.

| Archive | Size shown | MD5 |
|---|---:|---|
| datasets.zip | 357.6 MB | e43440ebb55f3b23664e1074d6b386ac |
| experiments.zip | 1.4 GB | 3c1b0a32ddaf42f3f826cad86fe6d5e1 |
| misc.zip | 473.6 MB | 42d46e3f2f931a1c01b9b2c2ff0415e2 |
| models.zip | 110.7 MB | 8761ec36e93c4eb306742c25ca848863 |

The [datasets archive preview](https://zenodo.org/records/8114649/preview/datasets.zip?include_deleted=0) lists seven acquisition directories: 2022-04-13 TrainingSet2; April15 Set3; April19 Set4; April21 Set5; April22 Set6; April23 Set7; April24 Set8. Each contains NumPy arrays for `area`, `cell_count`, `chamber_mean_fluo1`, `chamber_median_fluo1`, `chamber_std_fluo1`, `fluo1`, `length`, `neighbor_stims`, `perimeter`, `sharpness`, `stims`, `width`, plus metadata and pickle files. This confirms stimulus/readout files exist, not that their shapes are analysis-ready.

The [experiments archive preview](https://zenodo.org/records/8114649/preview/experiments.zip?include_deleted=0) lists horizon testing on 7 May; sine testing on 9, 11 and 24 May; movie experiments on 28 May, 1 and 4 June; and tetA experiments on 26 July, 1 and 2 August 2022. The tetA directories include cell fluorescence/stimulus arrays, mother-cell pickle files, settings, objectives and model configuration. The [GitLab project](https://gitlab.com/dunloplab/deepcellcontrol) is public. Public records therefore contain actual historical interventions, but not arbitrary experiments the proposed method would choose next.

## What is and is not currently justified

This review identifies testable openings and unusually useful data. It does not establish a new algorithm, a discovered biological mechanism, a universally valid error certificate, or a Nature-level claim. The fastest useful next step is a two-week data-and-baseline gate for H1, while H2 receives a short theorem/closest-art audit. H3 remains a competing option, not the default. An ambitious final project would combine a nontrivial method, hard split integrity, a meaningful biological result on more than one setting, and a documented failure boundary. A benchmark with honest negative findings may still be useful, but it should not be sold as the method breakthrough the user requested.


<a id="part-4"></a>

# Tissue, electrophysiology, imaging, and biological inverse problems

Search date: 22 September 2026. This is a scoped evidence review, not a claim to have exhausted the literature. The judgments below are reviewer inferences. The cited papers' results are not independently reproduced. Publication status and access depth are recorded in `sources_tissue.json`. Public repository descriptions were inspected, but large datasets were not downloaded or audited. No unpublished data or experimental collaboration is assumed. Four H100s and mathematical mentorship do not remove the need for independent biological tests.

## Principal finding

Moving from aneurysm flow to another organ does not by itself escape saturation. There are already cardiac PINOs, tissue-elasticity PINOs, experimental tissue constitutive operators, cell-migration equation-learning PINNs, hERG neural ODE discrepancy models, and glioma physics-informed planning systems. Several have real experimental data. The open methodological opportunity, if one survives a further precise novelty search, is learning what a partially observed physical system permits one to predict under changed conditions. Ordinary uncertainty quantification, Bayesian inference, optimal experimental design, and identifying outputs despite nonidentifiable parameters are established subjects; renaming them is not a contribution.

The strongest empirical resource in this slice is public electrophysiology with deliberately changed voltage protocols, temperatures, mutations, or recording laboratories. Its main drawback is equally important: classical ODE inference is inexpensive, so replacing its solver with a neural operator is difficult to justify. Glioma has a stronger PDE motivation and newly available multicenter data, but its biological ground truth is much weaker than the word “tumor density” suggests. Tissue mechanics is attractive mathematically but suffers from limited independent experimental specimens and already formidable operator baselines.

## Route 1: Cardiac propagation, inverse mapping, and intervention

**Collision.** [Lydon et al., L4DC 2026](https://proceedings.mlr.press/v331/lydon26a.html) already provide cardiac PINO prediction, recursive rollout, resolution transfer, and previously unseen propagation scenarios. The [repository](https://github.com/janet-9/CardiacEP-PINOS) uses the Aliev–Panfilov model and simulated planar, centrifugal, spiral, and spiral-break waves. It is not validation of personalized human arrhythmia treatment. [EP-PINNs](https://pmc.ncbi.nlm.nih.gov/articles/PMC8850959/) already infer electrophysiological parameters and heterogeneities and analyze optical mapping under two channel blockers. [Activation-mapping PINNs](https://www.frontiersin.org/journals/physics/articles/10.3389/fphy.2020.00042/full) already include uncertainty and active acquisition.

**Worthwhile question.** Can an observation-conditioned model distinguish a robust prediction of propagation or pacing response from a prediction that changes across equally compatible conduction/fibrosis models? Low voltage-field MSE is not sufficient: initiation, termination, conduction block, and reentry are threshold events.

**Data and leakage.** [EDGAR](https://www.ecg-imaging.org/edgar-database) contains geometries and several types of experimental cardiac/body-surface recordings, alongside explicitly simulated datasets. Registration is free but may be required. The catalogue includes torso-tank, animal, and some human mapping data; these are not interchangeable with transmembrane voltage movies or ablation-outcome cohorts. A test split must hold out heart/patient/experiment, with all beats, meshes, and electrode subsets from that source kept together. Additional held-out pacing sites assess intervention transfer.

**Baselines and stop gate.** Compare classical regularized ECGI inversion, eikonal/monodomain estimation with appropriate noise and geometry uncertainty, EP-PINNs, cardiac PINO, and a matched nonphysics graph/mesh model. First reproduce an existing experimental reconstruction and show a clinically relevant ambiguity at equal data fit. Stop if only synthetic Aliev–Panfilov speed or interpolated activation maps can be demonstrated. Without paired interventions, do not claim ablation guidance or treatment success. **Disposition: retain as a demanding second-stage application; reject a generic cardiac PINO pivot.**

## Route 2: Ion-channel kinetics, neuronal dynamics, and cross-protocol prediction

**Collision.** [Lei et al. 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8371386/) already replace gating dynamics with neural ODEs or learned discrepancy terms and test unseen voltage protocols; they explicitly demonstrate a failure from inadequate excitation during training. [Beck et al., June 2026 preprint](https://arxiv.org/abs/2606.16693) parameterize steady-state and time-constant functions in hybrid neuron models, including missing-current and reduced-morphology cases. [Space-filling protocol design](https://github.com/CardiacModelling/space-filling-designs) and [multiprotocol validation](https://pmc.ncbi.nlm.nih.gov/articles/PMC11904619/) are already established. An uncertainty-aware neural HH model is therefore not a clean novelty claim.

**Public evidence.** The [2019 hERG resource](https://github.com/CardiacModelling/hERGRapidCharacterisation) supplies processed current traces, voltage protocols, QC information, repeated staircase traces, and a limited raw-data subset. It reports 124 cells and eight validation protocols beyond the fitted protocol. Raw before/after blocker recordings are currently described only for the specified room-temperature staircase dataset. The [2025 multiprotocol study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11904619/) has eight stringent-QC wells and model-structure comparisons. The [R56Q repository](https://github.com/CardiacModelling/R56Q-modelling) contains 37°C HEK-cell WT/mutant protocol-separated data and model-fitting code; the associated study addresses mutant rescue by an activator, but the precise public files supporting every drug condition need inventory. A [2025 five-laboratory study](https://www.nature.com/articles/s41598-025-15761-8) reports raw source waveforms for 28-drug hERG assays at [OSF](https://osf.io/a6k5t/); OSF retrieval was blocked in this review, so availability is verified from the paper, not by downloading waveforms.

**Potential contribution.** Separate uncertainty from unknown biological kinetics, limited stimulus support, and measurement artifacts, then predict new measured waveforms with valid calibration across changed protocols and laboratories. A physically constrained state-space or controlled-dynamics learner could be useful; it need not be a PINN. Do not promise prediction for arbitrary novel drugs from predrug traces alone: binding information is absent.

**Identifiability attack.** Commanded voltage is not necessarily the independently observed membrane voltage. Series resistance, compensation, leak and capacitance can trade off against inferred channel kinetics; allowing both the physiological and instrument corrections to be arbitrary learned functions worsens the problem. More protocols do not automatically identify the source of discrepancy. Independent circuit calibration, true-voltage information, controlled compensation variation, or sufficiently restrictive verified assumptions may be needed. These public datasets were not collected as one harmonized instrument-identification study. Without that information, the defensible goal is prediction robust across plausible nuisance models or a demonstrated nonidentifiability result, not discovery of which laboratory artifact caused a physiological discrepancy.

**Decisive comparisons.** Myokit/CVODE plus multistart CMA-ES; hierarchical Bayesian mechanistic models; profile likelihood and posterior predictive bands; published artifact models; full/discrepancy neural ODEs; the 2026 structured hybrid model; a nonphysics sequence model. [Artifact correction is itself mature](https://doi.org/10.1002/advs.202500691). Measure held-out protocol error, interval coverage and width, and failure detection, grouped by cell, plate/batch, laboratory, temperature, and drug according to the claim. Reusing another sweep from the same cell is not independent subject transfer.

**Stop gate.** In two weeks, classical and neural baselines must exhibit a reproducible, consequential failure that the proposed principle can address. If standard artifact correction and model ensembles resolve it, pursue the simpler scientific result or reject the ML pivot. **Disposition: strongest public empirical falsification testbed, conditional on a new general method and a demonstrated need for learning.**

## Route 3: Tissue elasticity, constitutive law discovery, and loading robustness

**Collision.** [Wu et al., Small Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11747890/) infer heterogeneous hyperelastic maps. The full text specifies that tissue-derived structural patterns are assigned elastic properties and FEniCS generates reference strains. These are not measured full-field tissue mechanical ground truths. Its inverse-FEA comparison also reports early termination from divergence, which should not be treated as a universal classical baseline limit. [MICCAI 2025](https://papers.miccai.org/miccai-2025/0699-Paper2595.html) already amortizes tissue-elasticity inversion with an operator on box/abdomen simulations. [HeteroPNO](https://www.aimsciences.org/article/doi/10.3934/fods.2024041?viewType=HTML) already learns anisotropic heterogeneous tissue laws from measured DIC and compares inferred fiber organization with independent polarized imaging. [PANO/CANO, July 2026 preprint](https://arxiv.org/abs/2607.15049) directly map displacement and reaction-force data to admissible hyperelastic strain-energy functions. [September 2026 work](https://link.springer.com/article/10.1007/s00466-026-02850-2) addresses constitutive discovery from partial/boundary observations using differentiable FEM.

**Scientific opening.** Which load-response predictions are identifiable when different material laws explain all observed deformation? Which additional loading mode would distinguish them? The question is useful for biomechanical characterization, but [tissue parameter identifiability](https://doi.org/10.1016/j.actbio.2021.01.006) and experiment design are not new.

**Validation.** Train on one set of loading modes; predict an entirely held-out mode and an entirely held-out specimen, with force and deformation observations. Random image-patch or frame splits are unacceptable. Compare inverse FEM with multistart regularization, virtual fields, constitutive neural networks, HeteroPNO, and PANO/CANO when code is available. A new claim requires a quantified ambiguity-aware benefit across constitutive families, especially anisotropy, viscoelasticity, and boundary uncertainty. Public experimental data access and sufficient independent specimens were not established for HeteroPNO in this review. **Disposition: retain for theory and simulation plus a later verified public-data package; do not base February biological validation on assumed access.**

## Route 4: Cellular forces, morphogenesis, and spatial mechano-transcriptomics

**Collision.** [VMSI, Physical Review X 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7989596/) already jointly constrains geometry and force balance and uses Drosophila imaging. [ForSys, iScience 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12556342/) includes dynamic stress inference from time-lapse microscopy under an overdamped model. [Hallou et al., Nature Methods 2025](https://www.nature.com/articles/s41592-025-02618-1) combine cell segmentation, force inference, and spatial transcriptomics, including spatial-confounding analysis. Their validation regions come from two embryos; thousands of cells are not thousands of independent developmental experiments. Forces are inferred up to tension-scale and pressure-offset freedoms, not directly measured absolute forces.

**Potential question.** Can physical inference propagate uncertainty in segmentation, topology, drag, and force-scale freedoms into stable biological conclusions about boundary mechanics? A reliable change in an inferred conclusion under segmentation uncertainty is more substantive than a prettier force map. Causal gene-to-force claims require perturbation data; gene-expression association does not establish a mechanism.

**Data and baselines.** Hallou et al. release data and code through Zenodo, making reanalysis feasible. ForSys provides code but states that all article data are available on request; a video supplement is not the full reusable experimental dataset. Compare VMSI, ForSys, Bayesian/static force inference, and vertex-model fits before introducing a graph operator. Hold out embryo/animal and acquisition, not cells or adjacent sections. A positive result should survive alternative segmentation and reasonable violated-equilibrium assumptions. **Disposition: valuable audit/method route but not presently a strong independent mechanistic biology project without public perturbations.**

## Route 5: Wound healing, collective migration, and equation discovery

**Collision.** [BINNs, PLOS Computational Biology 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7732115/) already learn diffusion, growth, and delayed response from real scratch assays. [Public code and data](https://github.com/jlager/BINNs) are directly available. [Practical-identifiability work](https://pmc.ncbi.nlm.nih.gov/articles/PMC7115235/) predates this and analyzes scratch-assay reaction–diffusion models. An [April 2026 preprint](https://arxiv.org/abs/2604.18548) extends biological equation learning to 2D+t lung-cancer time-lapse observations. [Bayesian continuum growth inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC10354467/) already treats tissue shape/collision and model identifiability.

**Opening and limit.** Distinguish migration from proliferation or delayed response using sparse observations, and predict entirely unseen perturbations or geometries. A scratch-gap curve alone may not separate these processes. The existing data provide density/time information and initial-density variation, not necessarily independently randomized motility/proliferation perturbations. Spatial density is an observation-derived quantity, not a direct molecular mechanism.

**Baselines/test.** Fisher-KPP/Porous-Fisher parameter fits, profile likelihood, Bayesian model comparison, weak-form sparse discovery, original BINNs, 2D+t BINNs, and a matched neural PDE. Hold out experimental replicate, plate, initial-density condition, and perturbation according to claims. Require held-out measured trajectories, not only reproducing the fitted wound shape. Stop if a proposed “new principle” is merely positivity plus a learned diffusion function or if all tests recycle one assay. **Disposition: good small-scale benchmark; too crowded and underdetermined to select as the flagship on its own.**

## Route 6: Glioma growth, invisible infiltration, recurrence, and treatment planning

**Collision and useful resource.** [Zhang et al., Medical Image Analysis 2025](https://doi.org/10.1016/j.media.2024.103423) already calibrate a 3D tumor-growth PINN from multimodal imaging. [GliODIL, Nature Communications 2025](https://www.nature.com/articles/s41467-025-60366-4) fits discretized states and parameters with data/physics soft constraints; its public resource includes 152 patients and 58 pretreatment PET scans. [PREDICT-GBM, 9 September 2026](https://www.nature.com/articles/s41746-026-03194-0) adds an open multicenter evaluation platform with 243 patients and an nnU-Net recurrence predictor. The paper reports modest geometric-coverage gains for both neural and biophysical approaches. The [Hugging Face dataset page](https://huggingface.co/datasets/LZimmer/PREDICT-GBM) resolves publicly.

**What the measurements mean.** MRI/PET and recurrence segmentations are observables. They are not voxelwise histological tumor-cell-density ground truth. Recurrence is observed after actual surgery and chemoradiotherapy, so it is not an untreated trajectory or a randomized counterfactual for alternative plans. Clinical benefit, survival improvement, and safe dose planning cannot be inferred from geometric recurrence coverage alone.

**Potential project.** A model-discrepancy-aware operator could learn transportable recurrence risk while retaining physically interpretable, falsifiable constraints. The proper test is external-center performance at equal treated volume and clearly specified image availability, with calibration and normal-tissue cost. Strong baselines are the public PREDICT-GBM nnU-Net, GliODIL, a properly fitted reaction–diffusion model, anatomical distance/geodesic margins, and the guideline comparator from the published benchmark. The existing nnU-Net uses center-stratified pooled folds; truly held-out-center evaluation is a potentially useful stricter test, not itself algorithmic novelty.

**Leakage and stop gate.** Keep every pretreatment/post-treatment/follow-up image from one patient together; explicitly check overlap across TUM/GliODIL/PREDICT and any foundation-model pretraining. First obtain manifests and reproduce baseline coverage. Stop the operator direction if calibration and equal-volume external performance do not improve on nnU-Net or if gains require recurrence information in the input. **Disposition: strong public-data application, difficult novelty; plausible second demonstration after a general method, not a fresh “PINN for cancer” project.**

## Route 7: Microscopy inverse problems and observation-aware biophysics

**Collision.** [ZS-DeconvNet, Nature Communications 2024](https://www.nature.com/articles/s41467-024-48575-9) already combines imaging physics and zero-shot restoration. A [2026 fluorescence restoration foundation model](https://www.nature.com/articles/s41467-026-70307-4) makes generic denoising/superresolution an especially crowded direction. More importantly, [image-based diffusion inference with profile likelihood](https://pmc.ncbi.nlm.nih.gov/articles/PMC3750519/) already shows that the imaging/noise model and practical identifiability must be part of mechanistic inference.

**Potential contribution.** Learn a physical latent-dynamics operator through a calibrated microscope observation model, and explicitly measure whether image restoration changes estimates of diffusion, reaction, transport, or topology. The scientific target should be a downstream physical observable with an independently measured reference, not perceptual image quality. Joint estimation may still be nonidentifiable: blur, motion, reaction, diffusion, photobleaching, and expression changes can mimic one another.

**Baselines/test.** Conventional deconvolution plus PDE-constrained inference; joint likelihood optimization; profile likelihood; self-supervised/zero-shot restoration followed by inference; end-to-end neural dynamics and image models. Hold out microscope/acquisition settings and biological preparation, not adjacent frames. Synthetic rendering must include realistic observation mismatch, but synthetic-only identifiability under the generating model is not biological validation. No specific broad public dataset with independent kinetic ground truth was verified in this subreview. **Disposition: retain as a methodological axis shared with other routes, not as an image-restoration project.**

## Route 8: Morphogen gradients, Turing mechanisms, and mechanochemical patterning

**Collision.** [Bayesian stochastic morphogen inference](https://pmc.ncbi.nlm.nih.gov/articles/PMC2848629/) already treated Bicoid data and exposed parameter-scale ambiguities in 2010. [Turing-system inverse design with PINNs](https://arxiv.org/abs/2211.13464) appeared in SSCI 2022. [Network-topology theory](https://doi.org/10.1103/PhysRevX.8.021071) supplies strong non-neural structural baselines. A steady final pattern can leave timescales and distinct mechanisms unresolved; a model reproducing spots or stripes has not discovered their biological cause.

**Opening.** Predict which spatiotemporal perturbations would distinguish reaction transport from tissue advection/mechanical feedback, and learn only mechanisms distinguishable from available observables. It could connect transport, developmental biology, and inverse learning. But without public perturbation time series, the project risks becoming a synthetic pattern-inversion exercise.

**Baselines/test.** Numerical continuation/linear stability, adjoint PDE fitting, Bayesian inference, sparse equation discovery, and published PINN inversion. Entire embryos, conditions, temporal series, and simulator mechanism families must be held out. A useful falsification is an alternate mechanism giving the same initial patterns but a contradictory withheld response; output uncertainty must cover both until informative observations arrive. This is an identifiability requirement, not yet a novel algorithm. **Disposition: defer as flagship under the no-lab constraint; promising long-term science if a suitable public perturbation resource is found.**

## Three hypotheses worth a bounded feasibility test

These are hypotheses, not assertions that the gaps are open.

**H1 — Predictive transfer under physiological and observation-model ambiguity.** For controlled biophysical dynamics, can a learner represent families of compatible physical/measurement models and produce measurably sharper, calibrated predictions for new inputs than classical model ensembles and neural ODEs? The strongest first benchmark is hERG. The novelty would need to be an identifiable mathematical or algorithmic advance in transporting predictive sets under model and observation mismatch, with demonstrable value beyond existing prediction-profile likelihood and amortized Bayesian inference. It must show transfer across systems or experimental domains. A four-H100 speedup of a cheap ODE is not that advance. Kill if classical baselines obtain equivalent reliability/cost or if interval calibration fails on held-out protocols/labs.

**H2 — Learning which physical constraints remain useful under distribution shift.** In glioma, can a new constrained learner distinguish transport structure supported by images from untestable growth-model detail, preserving calibration and equal-volume recurrence coverage at a withheld center? The required novelty is a general learning principle for partial observability and model discrepancy, not a new residual-weight schedule. Compare both physics-free nnU-Net and flexible non-neural GliODIL. This route can demonstrate a prediction benefit on public data. It cannot establish clinical treatment improvement. Kill if the only gains occur in pooled center splits, if a distance prior explains them, or if physical constraints do not contribute under ablation.

**H3 — Material-response prediction without false recovery of a constitutive law.** Can an operator learn the set of admissible load responses from incomplete deformation/force observations, with explicit invariance to equivalent material descriptions and error control under new loading? Existing constitutive inverse operators and identifiability literature are direct competitors. A positive result needs a precise advantage over posterior ensembles, profile likelihood, inverse FEM, and PANO/CANO, plus a public experimental held-load test. Until a multi-specimen dataset is verified, this is a theoretical/computational hypothesis, not a credible promise of biological discovery by February.

## Common evidence requirements

1. State the actual measured observable and its noise/processing model before writing the loss.
2. Construct two plausible hidden mechanisms that fit the observed data but disagree on the proposed use. This checks whether the problem is algorithmic or informational.
3. Establish a classical baseline with comparable observation models and adequate optimization; failed optimization is not proof of an impossible classical approach.
4. Test the need for learning against total data generation, fitting, training, and deployment cost. Four H100s are a resource, not a scientific justification.
5. Predeclare independent units and holdouts. More patches, frames, meshes, sweeps, or synthetic variants do not increase the count of independent biological systems.
6. Distinguish waveform/field prediction, mechanism identification, and intervention efficacy. Success at one does not establish the others.
7. Keep a method only if it improves a meaningful scientific decision or inference, with failures reported. A new architecture name, lower synthetic MSE, or an organism-specific PINN is insufficient.

## Limits of this subreview

This review did not verify the complete source code of every paper, reproduce baselines, perform a legal/data-use audit, obtain protected data, or establish a theorem of novelty. Abstract-only evidence is explicitly flagged in the source registry. OpenReview pages for two 2026 inverse-pattern papers were browser-blocked, so they are not used as confirmed novelty evidence. A search result for a November 2026 wound-healing PINN paper was excluded because the publication date is beyond the review cutoff and earlier availability was not verified. The absence of a found paper does not establish that an idea is new.


<a id="part-5"></a>

# Active matter, patterning, metabolism, and spatial microbial systems

Review date: 2026-09-22. Constraints: four H100s, Sifan Wang/Lu Lu mentorship, February 2027 target, no wet lab, no experimental collaborator, no unpublished data. This is a primary-source reconnaissance and feasibility audit, not a claim of exhaustive coverage or proof of novelty. Source identifiers refer to `sources_active.json`. Publication dates below were taken from source pages, not search-engine relative dates. Search results through September 2026 were included; no later publication was used as established prior art.

**Finding:** none of these branches currently has both a verified new ML principle and a demonstrated biological discovery. Spatial microbial antibiotic protection has the strongest immediately usable experimental data among the branches reviewed here. It deserves a short data/classical-model gate, not commitment to a named neural architecture. Dynamic metabolism is a second possible methods testbed. Generic active-nematic learning, phase-diagram prediction, Min-system inversion, and neural dFBA are substantially occupied.

## Route atlas

| Route | Important scientific question | Closest existing work | What could still be worth testing | Main failure mode / present disposition |
|---|---|---|---|---|
| A1. Active nematic dynamics and constitutive inference | Which continuum laws survive changes in driving, confinement and coarse-graining? | Colen PNAS 2021 estimates spatial activity/elasticity and forecasts; Joshi PRL 2022 discovers PDEs; Golden Science Advances 2023 SPIDER infers a full experimental model; JCP 2024 learns invariant closures. [AE01–AE04] | Learn a demonstrably transferable missing constitutive term or memory kernel and predict a held-out physical perturbation. | Merely replacing SINDy or a simulator with an operator is weak. Source observations do not necessarily include all latent velocity/chemical states. Public independent perturbation campaigns were not verified. Conditional, low priority. |
| A2. Cell force inference and spatial mechano-transcriptomics | Which inferred stresses are actually observable and which correlate with state changes? | Nature Methods 2025 already combines force inference and spatial transcriptomics. [AE06] | Observation-aware bounds on a specific force-dependent biological conclusion across segmentation and force-balance ambiguity. | Stress gauge/constitutive assumptions and transcriptomics correlation do not establish causation; a generic force PINN is not new. Needs tissue expert and independent mechanical validation. |
| A3. Mechanical memory and migration | Can confinement or loading history predict future migration/activation? | Nature Physics 2025 demonstrates cortical memory with geometry and drug perturbations; PNAS 2025 models cell–matrix stretch memory. [AE07–AE08] | Infer a transferable history-dependent constitutive law across protocols; distinguish internal memory from cell heterogeneity and environmental tracks. | Appealing biology, but the most relevant Nature Physics raw data **and code are upon request**, verified from the full paper. Source-data plots are insufficient for a broad history operator. Do not make this the main project with current access. |
| A4. Condensate phase landscapes and dynamics | Can measured conditions determine coexistence, material state, and response to perturbation? | PNAS 2025 combines coarse-grained simulation/active learning to predict free energy and saturation concentration; LLPSense Nat Commun July 2026 conditions on environment; automated active learning and PhaseTransfer already map/transfer phase diagrams. [AE09–AE12] | Separate equilibrium free energy, mobility and driven reactions using genuinely time-resolved, multi-observable data. | Condition-aware prediction and active mapping are occupied. A phase label is not a constitutive law; snapshots do not identify mobility. June 2026 phase-field PINN work is additional computational prior art. No sufficiently rich open dynamics/perturbation set verified. |
| A5. Min/Turing patterning and topology | How do local reaction cycles select robust global morphology and wavelength? | Nature Physics 2025 develops effective interfacial tension/Turing foams; CLIP Jan 2026 learns partially observed Min reaction–diffusion dynamics. [AE14–AE15] | A theorem-backed method for structural alternatives under partial observations, tested beyond Min and beyond one simulation model. | Generic hidden-state Min PINN is preempted. MinE branch stabilization remains a scientific issue, but lack of unique identifiability and independent interventions makes a neural explanation easy to overstate. A foam surrogate is not a new biological result. |
| A6. Spatial microbial cross-protection and antibiotic response | When does neighboring resistant biomass protect susceptible cells, and what measurements predict failure of protection? | Jin/Riedel-Kruse Nat Commun 2024 has patterned dose/time experiments plus a fitted RD model; Denk-Lobnig/Wood PNAS 2025 already predicts new conditions with a stochastic cell model plus antibiotic diffusion. [AE16–AE19] | A data-grounded method to propagate partially observed geometry/kinetics into **testable fixed-dose response uncertainty**, with a biological result that survives alternative mechanisms. | Best data access in this atlas, but simple dimensionless PDE models may already suffice. Holdout dose **cannot validate arbitrary schedule optimization**. Promote only after classical and observability tests. |
| A7. Dynamic metabolism / metabolic transport | Which extracellular outcomes are predictable despite unobserved intracellular fluxes? | dAMN Bioinformatics 2026 already combines NN and dFBA; FCL learns deletion phenotypes from flux cones; convex-polytope flows and fast dFBA UQ exist. [AE23–AE27] | A new way to propagate the **set** of admissible fluxes across changing networks and input functions, with calibrated exchange-metabolite/biomass predictions. | Growth curves cannot validate thousands of internal fluxes. Stoichiometric constraints, positivity, and a normalizing flow are known ingredients. Promising mathematical testbed only if a stronger algorithmic/theoretical delta is established. |
| A8. Microbial ecosystem perturbation dynamics | Can community responses transfer across donors, compositions and resource changes? | MDSINE2 Nature Microbiology 2025 models absolute-abundance measurement noise, perturbations and modules; PRX Life 2025 infers resource competition from temporal spectra. [AE28–AE29] | Resource-explicit, measurement-aware transfer with experimentally held-out perturbations and independent communities. | Same-donor leave-mouse-out does not establish new-donor transfer. Relative abundance alone leaves scale ambiguities. New PINN on gLV is a crowded application. |
| A9. Cilia / intracellular transport | Can small waveform changes predict pumping or clearance failure? | Cilia.io Dec 2025 preprint uses ML to quantify zebrafish waveforms and a genetic perturbation; catheter FNO design already demonstrated physical anti-infection devices. [AE22, AE30] | Waveform-to-transport model with uncertainty over unobserved 3D motion and fluid rheology, validated against paired flow measurements. | No paired public waveform/rheology/transport benchmark verified here. Waveform classification is not transport validation. Wet-lab dependence and access make this a reserve branch. |

## High-value data access audit: spatial microbial protection

**BioImage Archive S-BIAD1341** [AE17] was checked using the live study API, `/info` endpoint, and public file manifest, not only the article statement. The manifest lists 348 files totaling 116,687,598,636 bytes (116.7 GB decimal). Of these, 162 entries are raw time-lapse TIFFs in six groups, each with 27 files: resistant-only, susceptible-only and co-culture, each under ampicillin or kanamycin. Each group has PBS, zero-antibiotic and seven nonzero concentration conditions, with three explicitly labeled replicates per condition. Other files include projections and examples: raw and projected versions must be treated as the **same experimental unit**, not independent samples. File contents were not downloaded/decoded in this reconnaissance; replicate labels do not yet establish independence of preparation days or plates.

Manifest paths include `confocalImaging/successionTimelapse/J4K5succ250_ampGradwithReplicates_tif/raw/` and corresponding single-strain/kanamycin groups. The archive descriptions label dose units mg/mL. These are not clinical dosing recommendations; units and stock/final concentration conventions must be reconciled against original methods before numerical use.

The associated publication supplies important observation limitations: fluorescent proteins miss deeper oxygen-poor regions; time-lapse front analyses were restricted to early hours because planktonic background grows. Its code/data repository was inspected through the GitHub tree and contains analysis notebooks, imaging files and extensive simulation CSVs. Simulation parameter sweeps must not be mistaken for experimental sample counts. [AE16]

**PNAS 2025 resistance dataset caveat:** the article reports experiments across density, resistant fraction and ampicillin, with 3–6 replicates for a main endpoint analysis. Its Zenodo 14226310 record was inspected through the live API. It contains **six files**: four MATLAB simulator files, one 3D-printing OBJ, one RTF README. There are no raw experimental images in that deposit. The article says other data are in the manuscript/supporting information. The external experimental validation dataset is therefore less immediately usable than the paper's broad data-availability sentence suggests. [AE18–AE19]

The two studies cannot be pooled as one invariant mechanism. The E. coli model has secreted/diffusing beta-lactamase; the E. faecalis study deliberately uses cell-associated enzyme and neglects extracellular enzyme diffusion. That distinction should be an explicit mechanism variable or model class. Both already include biophysical models, so re-demonstrating spatial protection is not new. [AE16, AE18]

## Conditional program 1: predict antibiotic protection only to the extent the observations support it

**Biology:** determine whether visible initial community geometry predicts a subsequent protection length, susceptible growth-front shift or population fraction under an unseen fixed dose, and quantify when multiple physically admissible explanations disagree. An interpretable result might expose which spatial summaries actually control predictability across a mechanism change. This matters for microbial ecology and resistance, but remains an in-vitro result; it does not establish a patient treatment rule.

**First classical kill test:** fit the original reaction–diffusion model before building a neural network. Nondimensionalize it using growth and diffusion time scales; compare a simple protection-length scaling, a Monod/Hill response model, a calibrated finite-difference/finite-volume PDE and a small stochastic lattice model. Evaluate whether a few dimensionless groups already explain all held-out outcomes within replicate variation. If yes, ML has no demonstrated role here.

**Potential methodological target, not established novelty:** a function-valued inverse operator that outputs bounds or distributions of a requested experimental outcome over all model/observation alternatives consistent with the images, rather than a single inferred kinetic field. The demanding extension would be transfer across geometry and nonlinear constitutive-function uncertainty with a sound inclusion or calibration result. Generic identifiability awareness, posterior ensembles, positivity, or active experimental design are **not** novel. Prediction profile likelihood, PDE-constrained Bayesian inference, simulation-based inference, and robust experiment design must be comparators. No exact new algorithm beyond those was established in this review.

**Evaluation units:** group an entire raw movie, its projections, every crop, every channel and every time point. Audit preparation/plate/day labels. Hold out complete dose levels across all replicates; separately hold out an experimental configuration. Reserve the alternative-species mechanism for external stress testing, allowing a predeclared small calibration subset. Do not call different crops of one patterned community new geometries.

**Baselines:** original model/code; dimensionless empirical law; solver plus maximum likelihood/profile likelihood; solver plus posterior ensemble; matched-capacity CNN/FNO; generic PINN; a learned residual closure only if a repeatable residual survives observation-model checks. Compare total data-generation/training/calibration cost, not just inference latency.

**Two-week falsifiers:** (1) metadata cannot establish independent units; (2) three replicate movies do not permit credible uncertainty evaluation; (3) measurement nuisance dominates the claimed spatial effect; (4) the simple model falls within empirical replicate variation; (5) flexible closure can fit everything but predicts incompatible held-out outcomes; (6) no exact ML contribution survives prior-art comparison. Passing means keep investigating, not that the project is publication-ready.

**Scope constraint:** these accessible dose experiments support held-out **fixed-concentration responses**. They do not validate a learned optimal pulse schedule, clearance protocol, arbitrary antibiotic combination, or in-vivo eradication claim. Such outputs would be simulator-based hypotheses unless a public intervention dataset containing those actions is found.

## Conditional program 2: learn observable metabolic dynamics without inventing internal flux certainty

The live dAMN repository includes E. coli and P. putida media/growth files, SBML networks, and a small concentration-based Millard dataset. Its README explicitly distinguishes OD-only measurements from direct extracellular metabolite concentrations. The public file tree was verified, but dataset independence, exact experiment counts and raw processing provenance were not reconstructed. [AE23–AE24]

**Biology:** determine which nutrient-transition or knockout outcomes are constrained by observed exchange metabolites and which depend on unverified flux-selection assumptions. The resulting rule could matter for metabolic engineering and microbial adaptation across multiple organisms.

**Possible mathematical target:** an operator over stoichiometric feasibility sets and time-varying inputs that propagates only observable exchange-state uncertainty, while retaining alternative intracellular fluxes that are experimentally indistinguishable. A stronger contribution would handle topology changes caused by knockouts without retraining and provide a nontrivial error bound under hidden flux ambiguity. This is a **research requirement**, not a verified unoccupied niche.

**Prior-art collision:** dAMN already provides neural/stoichiometric temporal prediction; Flux Cone Learning already turns feasible flux geometry into deletion-phenotype prediction; flows on convex polytopes already learn supported distributions; dFBA uncertainty propagation predates these neural methods. “Thermodynamic + neural + flux polytope + uncertainty” is not a novelty statement. [AE23, AE25–AE27]

**Baselines and gate:** COBRA/dFBA with alternative optima, flux variability analysis, measured-exchange constraints, classical uncertainty propagation, dAMN, FCL for deletion endpoints, ordinary neural ODE and stoichiometric neural ODE. Split by complete medium, biological batch, strain/knockout family, and entire experimental study. Score measured biomass/exchange metabolites and held-out transitions. Do not score estimated internal fluxes against the same FBA solver used to create training labels and call this biological validation. Reject if the only endpoint is growth in already occupied media prediction tasks, or if no public dynamic intervention dataset supports the desired transfer claim.

## Why not the attractive alternatives yet?

Active nematics already have quantitative discovery from experimental movies, not only toy simulations. Reinforcement learning control of defects also exists. An opportunity may remain in prediction across changes of experimental preparation or missing motor chemistry, but the reviewed papers do not establish an accessible test set for that claim. [AE01–AE05]

The Min foam paper provides a real unresolved microscopic question; its main advance is a physical theory. A new neural solver that reproduces that theory inherits rather than creates the novelty. Partial-observation Min parameter inversion is also directly occupied by CLIP. [AE14–AE15]

Condensate “condition awareness” ceased to be a safe novelty claim. The 2025 automated phase-map paper makes most full confocal images available only upon request and reports standardized snapshots; a static archive of phase labels cannot independently validate inferred kinetics. PhaseTransfer already incorporates locally reliable prior phase diagrams, including experiments. These are strong competitors, not evidence that phase diagrams are solved. [AE09–AE13]

Mechanical memory is scientifically compelling, particularly because history dependence can make ordinary state-only surrogates fail. But a five-month project cannot assume access to unpublished measurements or recover full history-dependent constitutive laws from representative movies and plot summaries. The primary source explicitly requires author requests for raw data and code. [AE07]

MDSINE2 has real public perturbation data and a strong inference baseline. Its effective number of independent donor ecosystems is much smaller than the number of ASVs, fecal samples or mice. A same-donor study can validate within-donor forecasting but cannot validate broad community transfer. A physics-informed framing does not fix that family problem. [AE28]

## Verification and limits

- Verified primary-source titles and substantive claims through publisher/arXiv/PMC/PubMed pages. Some publisher pages were indexed but intermittently blocked on `open`; such sources are marked accordingly in the registry.
- Verified BIA manifest and two GitHub repository structures; verified actual Zenodo file listing rather than assuming it held images. No large image corpus downloaded, no scientific baselines rerun, no source-code reproduction completed.
- Queried nine route families and followed recent prior-art collisions. Search can miss papers and cannot certify exhaustive novelty. Current rankings are feasibility judgments under the user's constraints.
- Memory was used only as a lightweight pointer to prior reaction-operator work; scientific assessment here uses current primary sources. Relevant registry lines: MEMORY.md:16–24 and 48–49; thread 01a0b284-2823-7e10-8dfa-d66d5aeedef0. Parent final should include the required memory citation if using this context.


<a id="part-6"></a>

# Coverage challenge: immune mechanics, force spectroscopy, and neural observations

Cutoff: 22 September 2026. Primary-source scoping search; four additional routes. These findings broaden the review but **do not clearly displace the controlled-cell or hERG audit priorities**. They do reveal worthwhile public data, and stronger prior art than a superficial PINN search suggests. Dataset pages/manifests were checked; large archives and model results were not downloaded or reproduced. Scientific opportunities below are hypotheses, not established novelty.

## 1. Immune recognition, force-dependent bonds, and kinetic proofreading

This is important biology: receptor binding must produce selective immune activation. It is not an empty mathematical niche. [Britain et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9536835/) already combine optogenetic binding-lifetime control, receptor occupancy and multiple signaling reporters. Public figure CSVs contain per-cell/condition output, occupancy and binding half-life; a second archive contains tracked reporter-cluster lifetimes. Their assay measures steady responses because binding-start timing is not precisely controlled. These data cannot simply be described as arbitrary controlled ligand-input trajectories.

Mechanical interpretation is contested across systems and measurement arrangements. [Pettmann et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10068313/) report impaired discrimination under force, whereas [catch-bond models](https://www.nature.com/articles/s41467-023-38267-1) analyze force-lifetime curves supporting amplification. These are not automatically contradictory measurements of an identical system. The latter paper supplies models and summarized force-lifetime data through a checked [GitHub repository](https://github.com/Chengzhulab/Catch-bond-model_TCR-pMHC).

A particularly useful newer resource accompanies [Schrangl et al., Nature Communications 2025](https://www.nature.com/articles/s41467-025-62104-2): raw single-molecule force-sensor and bond-lifetime microscopy plus derived tracks. The original deposit accidentally omitted a processed archive; the [corrected version](https://researchdata.tuwien.ac.at/records/y5yw4-ggn77) was checked and lists 551.4 GiB overall, including a 24.0 GiB processed force archive and 176.3 MiB lifetime archive.

**Conditional project:** determine whether an observation-aware physical model predicts measured lifetime/discrimination changes across receptor/ligand and force-registration conditions, and which claimed mechanical conclusions survive censoring, photophysics and assay differences. Compare existing catch/slip-bond models, survival/HMM analysis and kinetic-proofreading fits before learned inference. Hold out receptor–ligand pairs, preparation runs and instruments; molecules/frames within a preparation remain clustered. Do not pool CAR optogenetics with native TCR force data as one mechanism. This could produce substantive mechanobiophysical inference, but no need for a neural operator or new learning principle is yet shown. Retain as a serious additional audit candidate, not a superior ready-made project.

## 2. Mechanosensitive channels and the mapping from deformation to calcium

[Peussa et al., Advanced Science 2023](https://doi.org/10.1002/advs.202206190) use light-responsive substrate deformation to elicit calcium responses. The checked [Zenodo manifest](https://zenodo.org/records/8215150) lists 46.2 GB: raw MDCK epithelial calcium imaging, AFM/DHM deformation measurements, raw images, analysis code and a small existing model-fit archive. Stimulation follows ten frames; the imaging description gives approximately 1.23 seconds per frame. This is an unusually concrete public mechanically perturbed cell dataset.

[Roettger et al., 26 August 2026](https://www.nature.com/articles/s41467-026-76927-0) add PIEZO1 mutagenesis, pressure-clamp/poking, calcium and structural observations. Their paper links raw MINFLUX data/code and an XLSX for other modalities. That statement does not establish availability of all raw current waveforms; the spreadsheet was not inspected.

**Conditional project:** can a model predict calcium response to withheld deformation conditions while representing uncertainty between external substrate displacement, membrane tension, channel gating and intracellular calcium handling? The unmeasured membrane-force transfer is the core obstacle. A fluorescence transient is neither membrane tension nor single-channel current. Begin with continuum/deformation models, low-dimensional gating/calcium ODEs, the published fit and a matched nonlinear state-space predictor; only then compare a constrained neural dynamics/operator method. Hold out preparation, field of view and stimulus condition, and test illumination/photophysical confounding. A single stimulus regime cannot establish arbitrary waveform transfer. Attractive as a later cross-physics test; current uncertainty about paired calibration and independent regimes prevents promotion above A/B.

## 3. Single-molecule force spectroscopy under changed inputs

[Jacobson and Perkins, PNAS 2024](https://doi.org/10.1073/pnas.2313818121) measure light-triggered changes in bacteriorhodopsin energetics. The checked [Dryad deposit](https://datadryad.org/dataset/doi:10.5061/dryad.z08kprrm1) contains figure-associated CSVs, including time/contour-length traces for identified molecules and analyses across illumination, pH and mutant conditions. It is a concrete perturbation resource, but completeness of all per-molecule raw trials and intervention metadata still needs auditing.

The closest collision is exceptionally direct: [Dingeldein et al., PRL, published 19 August 2026](https://doi.org/10.1103/yltb-6jkj) already combine physical folding dynamics with deep simulation-based inference to recover landscape, diffusion and linker/instrument uncertainty from short traces. Their published implementation assumes one-dimensional Markovian dynamics. The paper cites a code/data Zenodo deposit; direct retrieval failed here.

**Conditional project:** can a memory-aware physical inference method predict new force/light protocols when projected folding is not Markovian, with a falsifiable gain in transition-time distributions? Compare Bell/Dudko-type force-dependent rates where appropriate, diffusion-landscape inference, HMM/semi-Markov models and the new SBI framework. Hold out whole molecules, acquisitions and protocol families; shared overlapping windows are not independent molecules. A richer state model alone is an existing alternative, not proof that neural memory is required. This is the strongest addition to the molecular-memory route, particularly because it connects simulation ideas to measured dynamics; it does not outrank A/B until sufficient independent trajectories and an actual Markov-model failure are verified.

## 4. Calcium imaging, latent spikes, and neural perturbation responses

This is saturated more deeply than generic neural forecasting. [Aitchison et al., NeurIPS 2017](https://papers.nips.cc/paper_files/paper/2017/hash/f80bf05527157a8c2a7bb63b22f49aaa-Abstract.html) jointly infer activity/connectivity from all-optical perturbations, including common input, off-target stimulation and photostimulation artifacts. [CASCADE](https://www.nature.com/articles/s41593-021-00895-5) supplies paired electrical/calcium ground truth and strong learned inference. A [27 July 2026 Nature Methods benchmark](https://www.nature.com/articles/s41592-026-03183-x) explicitly compares adapted CASCADE, OASIS and MLSpike on GCaMP8 and demonstrates the importance of indicator linearity. The checked [repository](https://github.com/HelmchenLabSoftware/Cascade) provides data/model resources and records corrections to mislabeled or misaligned historical ground truth.

**Conditional project:** propagate the uncertainty of the calcium observation process into predictions under held-out neural stimulation, rather than declaring inferred spikes or connectivity true. Compare joint Bayesian models, tuned MLSpike/OASIS, CASCADE and a matched latent-dynamics predictor. Ground-truth spike datasets are not automatically causal circuit-intervention datasets. One apparently promising [2025 optogenetic memory deposit](https://datadryad.org/dataset/doi:10.5061/dryad.xsj3tx9q0) illustrates the trap: inspection reveals only epoch-aggregated inferred firing rates and behavior; raw traces are on request. It cannot validate a new hidden-time-dynamics learner as deposited. Hold out animal/session/indicator and reserve direct electrical observations for validation. No verified intervention-plus-electrical-ground-truth corpus found here makes this an easier choice than hERG.

## Brief query log and outcome

Searched: `T cell mechanobiology kinetic proofreading optogenetic public data signaling 2024 2025`; `single molecule force spectroscopy deep learning public dataset protein unfolding 2025`; `calcium imaging optogenetic perturbation public dataset inference dynamics 2025 neural`; `mechanosensitive ion channel force spectroscopy machine learning public data Piezo 2025`; follow-ups on exact titles plus `data availability`, `github`, publication dates, `mechanosensitive data Zenodo Piezo1 pressure patch clamp`, and `CASCADE calcium imaging spike inference ground truth dataset 2021 Nature Neuroscience`.

Primary pages and official repositories supplied scientific evidence. No post-cutoff paper was retained. The main additions are immune force/lifetime data, deformation-to-calcium data, and force-spectroscopy intervention data. The main negative result is that each attractive interpretation problem already has strong classical or neural competitors, and several archives contain processed proxies rather than the hidden-state ground truth their descriptions might suggest.


<a id="part-7"></a>

# Coverage challenge: energy conversion and experimental evolution

Checked 2026-09-22. Four additional directions were screened against the user's actual resources: four H100s, SciML mentors, February 2027 target, no experimental collaborator or unpublished data. Seventeen primary articles, preprints, datasets and author repositories are registered in `sources_energy.json`. This is an additional coverage pass, not a claim that every subfield or paper has been exhausted.

**Decision:** antibiotic sequence experiments deserve a fifth conditional audit candidate. They provide measured input sequences that the spatial biofilm dataset lacks. They do not yet establish a new learning principle. Plant dynamics, mitochondrial energetics and ecological invasion are scientifically important, but none clearly outranks the existing shortlist under the public-data constraint.

## 1. Photosynthetic memory under changing light and temperature

The scientific target would be forecasting carbon assimilation and water loss after realistic illumination histories. Energy balance, electron transport, Calvin-cycle activation and stomatal kinetics supply useful constraints. A network fitting fluorescence alone cannot establish improved carbon fixation, crop yield, or the correct hidden photochemical mechanism.

The 2026 [concurrent light/temperature experiment](https://doi.org/10.1111/pce.70509) already demonstrates interacting thermal and illumination effects on gas exchange and stomatal opening, including history dependence. Its individual time series are **available upon request**, so the strongest directly relevant experiment is not a verified public training resource. A concrete [Zenodo dataset](https://zenodo.org/records/15920747) has 20 tomato plants measured over two days using one standardized ascending/descending light protocol. Its verified version 1 contains two files totaling 429,555 bytes; the README describes reflectance and PAM-derived quantum yields/NPQ. This is neither 20 independent light-protocol families nor simultaneous ground truth for carbon assimilation.

The closest inexpensive methods include kinetic photosynthesis/stomatal models and classical system identification. A [2025 preprint](https://arxiv.org/abs/2511.04330) already obtains second-order transfer functions and a linear parameter-varying representation from Basic DREAM simulations. A physics-informed neural operator must beat these on genuinely new forcing histories, temperatures and plants. A possible research question is which history summaries permit reliable joint assimilation/conductance forecasts; neither the requisite open multi-observable experiment nor a new learning mechanism is established here. **Defer unless a public raw gas-exchange archive with independent plants and forcing families is secured.**

## 2. Mitochondrial energy conversion and defect ambiguity

Predicting ATP supply from perturbations to respiration is broader than classifying disease labels. Thermodynamic potentials, proton/charge balance and conservation constrain the model. However, oxygen consumption, membrane-potential dyes and NAD(P)H signals are distinct observation processes. Respiration alone does not uniquely determine ATP production or a molecular defect.

This direction has substantial direct prior art. [Chenna et al. 2026](https://doi.org/10.1371/journal.pone.0339326) already integrate mechanistic simulations and experimental OCR/membrane-potential responses to infer candidate defects in Parkinson's disease models. Their [public repository](https://github.com/SandeepRed/MitoExperiments_Interpret) contains mechanistic code and many simulated outputs; these are not independent experimental cells. [Integrated mitochondrial models](https://pmc.ncbi.nlm.nih.gov/articles/PMC2793388/) have fitted multiple calcium, volume and energetic datasets since 2009. A PINN reproducing these equations adds little.

A [public patient-fibroblast Seahorse deposit](https://data.mendeley.com/datasets/8jch3rtcb2/1) is real, but this pass verified its metadata, not file inventory, donor counts or synchronized ATP/potential traces. A defensible future project might bound measurable perturbation responses across observationally indistinguishable energetic mechanisms. That requires a methodological distinction beyond existing identifiability and experimental-design methods, plus leave-donor/laboratory validation. **Defer:** attractive physics, weaker verified intervention support than the leading controlled-input datasets, and particularly strong nearest prior art.

## 3. Antibiotic sequences: conditional shortlist E

This is population biophysics with controlled histories: growth, death, phenotypic adaptation, mutation and serial-dilution bottlenecks. The honest question is whether measured population histories predict outcomes under withheld sequence families despite unobserved evolving mixtures. It is not a claim to optimize clinical treatment.

[Batra et al. 2021](https://doi.org/10.7554/eLife.68876) studied multiple antibiotic triplets with 16 protocols: three monotherapies, one untreated control, three fast periodic, three slow periodic and six irregular sequences. Each treatment uses six biological precultures with two technical replicate populations. The paper measured OD every 15 minutes and transferred cultures every 12 hours; that measurement frequency is not the temporal resolution of the inspected public table. The article reports 756 populations across its study, but **756 open independent trajectories is not verified**.

Four source workbooks were downloaded, decoded and retained. The [Figure 1 workbook](https://cdn.elifesciences.org/articles/68876/elife-68876-fig1-data1-v2.xlsx), sheet `Fig1_C`, actually supplies 8,498 rows from 180 lineage IDs, all experiment 3, CAR/DOR/CEF, transfers1–48. It contains 15 drug-treatment IDs, six culture IDs, plate/reader/well, growth summaries and extinction labels. Of 180 lineages, 174 have 48 observations and six are incomplete. Figure 2's trajectory sheet extends to 96 transfers as mean/SD/CI summaries; it cannot replace missing individual trajectories. Its resistance sheet contains isolate measurements at transfers 12/48. Genomic snapshots likewise do not provide genotype-frequency histories.

The closest baseline is unusually strong: [Roemhild et al. 2018](https://doi.org/10.1073/pnas.1810004115) already combines antibiotic hysteresis with logistic genotype competition, mutation, periodic dilution and an extinction cutoff, supported by experiments and genomics. [Weaver et al. 2024](https://doi.org/10.1073/pnas.2303165121) learns cycling policies from noisy population fitness using measured fitness landscapes, although the policy evaluation is simulated. A [2025 preprint](https://doi.org/10.1101/2025.11.21.689767) also covers feedback control of phenotypic heterogeneity. Neither “history matters” nor “physics plus partial-observation RL” is an original principle.

Two 2026 results narrow the gap further. [Buchholz et al., Nature Communications](https://doi.org/10.1038/s41467-026-71178-5) tests hysteresis across strain diversity, resistant strains and patient mixtures, with 121 significant cases among 412 switches and a Cpx-mediated mechanistic account. Its public source XLSX was fetched (3,451,709 bytes; 26 worksheets); original bytes and SHA256 are retained under `data_audit/evolution_71178/`. This could support external validation of short-switch responses, but does not automatically supply new long evolutionary histories; per-strain independence remains unaudited. [Molina-Hernández et al., Physical Review E, May 2026](https://doi.org/10.1103/zty8-yj5p) already models sequence-dependent extinction using a four-genotype stochastic birth–death process and a geometric per-switch approximation. Include this stochastic comparator; outperforming only a deterministic model would not establish a needed new method.

**Audit design:** reconcile culture/lineage genealogy and plate assignments; keep paired descendants together; fit normalization using training data only; distinguish endpoint extinction from low OD. Hold out entire slow-periodic or irregular protocol families and all descendants of selected precultures. The six irregular schedules and three slow schedules create an actual, though small, family-level test; rotated versions of the same cycle are not three independent kinds of forcing. Cross-drug-triplet transfer remains unverified because the decoded individual histories cover one triplet. Baselines should include the published mutation/hysteresis model, a switching population model, and autoregression using drug identity, recent transitions and cumulative exposure. Compare multi-transfer growth distributions and extinction calibration, not only per-row MSE.

**Potential delta requiring proof:** learn transferable population-response representations under known dilution and nonnegative population dynamics while remaining explicitly uncertain about whether a latent response reflects transient physiology or heritable change. This is a methodological challenge, not an established new algorithm. Sparse snapshots may make that decomposition impossible. Stop if a compact hysteresis/transition model explains held-out schedules, if protocol effects are inseparable from batches, or if uncertain latent mechanisms imply incompatible forecasts. Observed schedules can validate retrospective prediction; they cannot certify arbitrary newly optimized schedules. **Priority:** below the best controlled-cell and ion-channel audits, alongside molecular-memory exploration, and above fixed-dose spatial biofilms specifically for sequence validation.

## 4. Ecological invasions and resource-mediated resilience

Public controlled microbial communities offer a route to predicting colonization or ecological collapse. [Hu et al. 2025](https://doi.org/10.1038/s41559-024-02618-y) already connects invasion outcomes to dynamical regime and survival fraction using experiments and generalized Lotka–Volterra theory. Its [Dryad archive](https://doi.org/10.5061/dryad.8gtht76xz) lists a 1.93 GB FASTQ archive and README; the archive was not decoded into abundance trajectories here. Multiple invaders exposed to the same resident community cannot be treated as independent resident ecosystems; relative 16S abundance is not absolute biomass.

An even stronger simplicity challenge is [Ye et al. 2025](https://doi.org/10.1038/s41467-025-59285-1): measured interaction maps plus known dispersal already predict consistent, pulsed and pinned invasion fronts without fitted free parameters. A learned interaction/dispersal operator must show an experimentally supported failure of this composition rule, for example persistent history dependence across perturbations, then correct it across communities. **Reserve candidate, not a promoted winner:** real interventions exist, but simple published coarse-grained physics already accomplishes the headline task.

## Reproduction and access boundaries

Run `python evidence/data_audit/evolution_68876/audit.py` from the dated review directory. The script downloads exact publisher bytes and uses ZIP/XML parsing; `manifest.json` records source URLs, filenames, SHA256, worksheet dimensions and population counts. Four preserved workbooks total 1,281,513 bytes. The scientific gate must additionally inspect missingness, normalization, ancestry and duplicated observations; this inventory is not that completed audit. Roemhild supplemental TXT links were found but returned an HTML download interstitial, so their numeric contents were not counted. Mendeley's attempted API path returned 404; no inferred file inventory is claimed.

Search families used: `photosynthesis fluctuating light dynamic model dataset Zenodo 2025 2024`; `Concurrent Temperature and Light Intensity Fluctuations data`; `Data-Driven Modeling Photosynthesis Part II`; `mitochondrial bioenergetics data availability model`; `mitochondrial public Seahorse ATP membrane potential perturbations`; `antibiotic sequences evolution dataset`; `reinforcement learning optimal treatment strategies antibiotic resistance`; `microbial invasion collective dynamical regimes Dryad`; `biotic resistance invasion regimes`. Searches included 2025–2026 material; all cited dates fall on/before 2026-09-22. Preprints are marked explicitly.


<a id="part-8"></a>

# Coverage challenge: motors, translation and whole-cell allocation

Cutoff: 22 September 2026. These three additional routes were searched independently of the initial shortlist. None currently demonstrates a new learning principle or materially outranks the controlled-cell direction. **Single-molecule mechanochemistry adds the strongest reserve option**, because public raw perturbation traces and physically explicit measurement dynamics exist. The claims below distinguish archival experiments from interventions that cannot be performed under the user's constraints.

## 1. Single-molecule motor/enzyme mechanochemistry

**Biological importance and exact corpus.** Motor coordination determines intracellular transport. [Hensley and Yildiz](https://elifesciences.org/articles/109012) (eLife version of record, July 2026) showed that changing assay radial forces substantially changes conclusions about kinesin processivity and collective force. The associated [Dryad archive](https://datadryad.org/dataset/doi:10.5061/dryad.44j0zpcvz), released February 2026, contains a 16.07 GB ZIP and a detailed public README. Fixed-trap measurements include single motors and two/three-motor chassis, with direct versus DNA-tether attachment. Force-feedback arms cover +0.5, +2, +3, +4, −1, −2, −4, −6 and −10 pN. CSV channels include time, axial force or displacement, transverse signal and trap position. Only metadata/README were inspected; trace counts and calibration files remain unverified.

**Crucial confound.** Force-feedback high-radial-force experiments use bead-bound k560, whereas low-radial-force experiments use full-length KIF5B and a DNA tether. A direct cross-arm test therefore changes protein construct and apparatus. Fixed-trap k560 experiments offer a cleaner attachment comparison. The archive does not establish a broad substrate/ATP-perturbation corpus for generic single-enzyme inference.

**Possible method need, not established novelty.** Infer which mechanochemical predictions remain supported when hidden chemical state, bead dynamics and force geometry are jointly uncertain. The scientifically useful result would distinguish motor coordination from measurement-induced kinetics across recorded conditions. “Add a physical observation model” is already occupied: [simulation-based single-molecule force-spectroscopy inference](https://arxiv.org/abs/2209.10392) (MLST, 2023) uses mechanistic simulation and probabilistic deep learning for non-Markovian measurements. [Autoregressive HMM analysis](https://www.sciencedirect.com/science/article/pii/S0006349524040578) (Biophysical Journal, 2025) explicitly corrects probe memory. [Martingale motor inference](https://journals.aps.org/pre/abstract/10.1103/3htj-mzk3) (PRE, 2025) already estimates thermodynamic quantities under limited information. Local detailed balance alone is not a novel architecture.

**Information limits and falsifier.** Position traces do not necessarily identify ATP turnover, hidden cycle topology or total dissipation; model-dependent estimates must remain model-dependent. Split whole molecules, assay days/calibrations, constructs and force conditions, keeping all trace windows together. In a one-week gate, compare a calibrated bead-plus-Markov-cycle model, Bayesian/arHMM inference, survival analysis and the existing SBI approach. Require held-out force/attachment improvement on detachment-time distributions or joint stepping statistics beyond calibration uncertainty. If simple force-dependent detachment models explain the residuals, or calibration/provenance is inadequate, stop. This could rival the molecular-memory reserve on tractability, but currently has less verified cross-system breadth than optogenetic gene/ERK prediction.

## 2. Ribosome traffic and translation dynamics

**Exact corpus and significance.** Translation controls protein production, collision-triggered quality control and cellular resource competition. [Genetic circuit characterization by inferring RNA polymerase movement and ribosome usage](https://www.nature.com/articles/s41467-020-18630-2.pdf) (Nature Communications, 2020) deposits raw/processed RNA-seq, ribosome profiling and circuit/genomic protein summaries at **GSE152664**. Its three-input circuit provides eight induction states. These are real perturbations, but not a densely sampled transient-response experiment. The accession was verified in the original paper; GEO's direct page intermittently returned a browser challenge. Do not confuse GSE152664 with GSE98664, another synthetic-circuit accession appearing in later literature.

**Strong competitors.** [Riboformer](https://pmc.ncbi.nlm.nih.gov/articles/PMC10915169/) (Nature Communications, March 2024; an earlier preprint is not the publication date) already predicts context-dependent ribosome profiles, corrects preparation artifacts, studies the eight circuit states and predicts collision patterns. More decisively, [seq2ribo](https://doi.org/10.1093/bioinformatics/btag296) was published in Bioinformatics in July 2026: it combines structure-aware TASEP simulation with learned profile correction. “Physics-informed sequence-to-translation prediction” is therefore directly occupied. Classical competitors are inhomogeneous extended-object TASEP, finite-ribosome-pool models and ribosome-flow approximations; data-driven baselines include sequence/context predictors and original Riboformer.

**Potential remaining question.** Can a mass-conserving model separate initiation, elongation, collision and shared-resource effects sufficiently to predict a withheld resource perturbation? This is not yet an unfilled algorithmic gap. It requires showing why existing mechanistic inference and seq2ribo cannot solve the specifically defined task. Snapshot occupancy generally does not determine absolute flux: changing all rates can preserve density while changing the clock. Translation arrest, lysis, read assignment and RNA abundance further affect measured profiles. A physics penalty cannot create the missing time/flux information.

**Cheap falsifier.** Reproduce circuit-condition and gene-level baselines; group homologous genes, overlapping codon windows, operons and complete experimental conditions. Construct different initiation/elongation parameter sets matching training occupancy and test disagreement on withheld conditions. If total protein synthesis or transient measurements cannot discriminate them, narrow the claim to occupancy prediction. If TASEP plus a small hierarchical correction matches the neural method, an operator project is unjustified. The domain has broad significance, but the available perturbation count and direct 2026 competitor make it weaker than the current first gate.

## 3. Whole-cell resource allocation and proteostasis

**Exact corpus.** [Wu et al.](https://escholarship.org/uc/item/8h5111s1) (Nature Microbiology, 2023) measured E. coli proteome recovery after an amino-acid downshift and supplied a coarse-grained recovery model. Raw and processed quantitative proteomics are public as [PXD035278](https://proteomecentral.proteomexchange.org/cgi/GetDataset?ID=PXD035278); the study reports two biological time-course replicates. Source data and code for [dynamic cell-size/proteome allocation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10163005/) (Communications Biology, 2023) are at BanerjeeLab/DynamicCellSize. These are valuable measured nutrient changes, not a comprehensive arbitrary-input whole-cell training set.

**Why this could matter.** A transferable account of recovery lag, protein reserve investment and stress adaptation would connect microbial physiology to engineered production and survival. However, [flux-parity allocation](https://pmc.ncbi.nlm.nih.gov/articles/PMC10110240/) (eLife, 2023) already explains diverse growth perturbations using a low-dimensional model compared with approximately 60 datasets. [Bacterial proteostasis modeling](https://escholarship.org/uc/item/42s2k1qw) (PNAS, 2017) already couples folding, aggregation, chaperones and energetic costs. [FoldME](https://pmc.ncbi.nlm.nih.gov/articles/PMC5664499/) (2017) couples genome-scale folding/chaperone constraints to temperature-dependent growth. [Public whole-cell E. coli releases](https://github.com/CovertLab/WholeCellEcoliRelease) provide powerful mechanistic simulators; replacing their numerical solver with a neural surrogate is not automatically a biological advance.

**Remaining need and information boundary.** A defensible target would identify a systematic failure of these allocation laws across withheld nutrient-shift families, then learn a minimal physically constrained correction that transfers between experiments. New method novelty remains unestablished. Protein abundance is not enzyme activity, flux or folded fraction; the cited nutrient-shift corpus does not directly observe the full proteostasis network. Simulation labels are conditional on the simulator. Group strain, study, nutrient transition, time-course replicate and whole simulated lineage; thousands of proteins or descendants are not independent environments.

**Cheap falsifier and rank.** Fit the published reserve model, flux-parity model and simple mixed-effects ODE before proposing a whole-cell operator. Hold out complete shifts/studies and evaluate recovery times and allocation trajectories. If apparent neural gain disappears when final-state proteomics is withheld from inputs, the model may simply have received privileged future information. If simple models fit within replicate variation, stop. This is the weakest of the three for a five-month ML-method project: calibration and observability dominate, while biologically credible new prospective perturbations are unavailable.

**Final comparison:** add motor mechanochemistry as a conditional reserve and keep translation/allocation in the rejected-or-deferred map. None licenses replacing the current shortlist with a confident “novel project.” These routes strengthen the conclusion that a verified method gap and an information-rich perturbation task must precede choosing a PINN/operator architecture.


<a id="part-9"></a>

# Search protocol, coverage and limits

Review date: 22 September 2026, America/Chicago (some tool timestamps fall on 23 September UTC).

## Objective

Compare research directions for a substantive physics-informed ML/operator contribution in biophysics, with four H100 GPUs, scientific-ML mentors, public data/simulation only, and a February 2027 research target. The user explicitly requested breadth beyond previous aneurysm and rare-event pivots. The review therefore continued across domain families after identifying plausible candidates.

## Search design

Four parallel domain reviews covered vascular/transport and general methods; stochastic/molecular systems; tissue/electrical/imaging inverse problems; and active matter/microbial/metabolic systems. A subsequent challenge to the provisional shortlist added immunity/measurement mechanics, energetics/evolution, and motors/translation/whole-cell resource allocation. Forty consolidated routes in `REVIEW.md` avoid counting overlapping cell-force and morphogenesis routes twice. The domain appendices contain additional distinctions within those routes.

Each domain used combinations of the biological system with `physics informed`, `PINN`, `neural operator`, `DeepONet`, `inverse`, `control`, `identifiability`, `memory`, `uncertainty`, and `public data`. Searches expanded to non-neural numerical inference and control when a candidate depended on those claims. We followed references/companion repositories and explicitly searched competing concepts after a proposal appeared promising.

The root additionally searched classical prediction-profile likelihood, predictive state representations, chemical-master-equation filtering, operator semigroups, residual error correction, Bayesian experimental design and model discrepancy. This was necessary because an apparent gap in biology-specific neural-operator papers can be an old result in statistics, numerical analysis or control.

## Sources and inclusion

- Scientific claims rely on original papers, official proceedings, author-hosted manuscripts, or original data/code deposits. Reviews/aggregators may aid discovery but are not used as independent verification of technical claims.
- Recent work through the date cutoff is included alongside foundational older methods. Preprints and journal pre-proofs remain labeled as such. A preprint may be relevant to novelty without having passed peer review.
- Search-engine relative dates are not treated as publication dates. Where a later journal issue appeared, earlier public availability had to be established before treating it as current prior art.
- Source registers distinguish full-text section inspection, abstract inspection, indexed excerpts, and repository/manifest access. “Full text inspected” does not mean every proof, experiment or code path was checked.
- Current official award/editorial pages were consulted only for criteria and timelines. They do not support prize probabilities or project-specific venue predictions.

## Data-access checks

The review went beyond “data available” statements for selected shortlist resources. It inspected the deepcellcontrol Zenodo archive listing, BioImage Archive S-BIAD1341 study/file manifests, PNAS spatial-resistance Zenodo file inventory, and several GitHub repositories. Further checks inspected immune-force, mechanically stimulated calcium and motor-force archive metadata. Small source spreadsheets for the antibiotic-sequence study were downloaded and decoded to audit accessible trajectory counts and protocol definitions; that is a metadata/table audit, not a reanalysis of its scientific conclusions. No large imaging/trajectory corpus was downloaded or decoded; no literature baseline was reproduced.

Negative access findings affect ranking: mechanical-memory raw data/code were described as available on request; one spatial-resistance deposit contained simulators but no raw image corpus; the hERG multicenter OSF record could not be fetched here. Those conditions are not silently replaced by assumed access.

## Evaluation questions applied to every candidate

1. What is the measured scientific target, and why does it matter?
2. Is the bottleneck missing information, missing physics, computation, or evaluation?
3. What exact existing method is the nearest competitor?
4. What would be the new learning/mathematical principle, beyond combining known modules?
5. Which classical solution might make ML unnecessary?
6. What public experiment, validated simulator or theorem can establish the claim?
7. What is the independent sampling unit, and what shift does the holdout test?
8. What result would stop or downgrade the project?

## Stopping and completeness

Breadth searching stopped after the route atlas covered molecular, intracellular, cellular, tissue, organ and microbial-community scales, and each shortlisted proposal faced additional prior-art and data-access attacks. This is a coverage-based stopping decision, **not** proof of database saturation or exhaustive literature retrieval. The review is not PRISMA-style, did not use a subscription bibliographic index, and did not retain a deduplicated screening record for every rejected search hit. It therefore does not report a fabricated number of all papers screened.

The registries contain selected useful source records; the same scientific work can appear in multiple domain registries or in both paper and code/data records. `SOURCES.md` reports record counts and deduplicates exact URLs for convenience, without equating that with a count of independent papers read in depth.

The final coverage challenge explicitly searched plant/photosynthetic dynamics, immune mechanobiology, mechanosensitive channels, molecular motors and measured antibiotic evolution rather than leaving them as unexplored labels. Depth is still unequal: the photosynthesis and mitochondrial routes received less examination than controlled cells or molecular dynamics. Remaining lower-depth boundaries include biomechanics of whole plants, developmental biology beyond the reviewed patterns, evolutionary biophysics beyond microbial treatment sequences, and specialized single-molecule instrumentation. These are not proven unpromising. The broad scale coverage does not imply exhaustive coverage of each specialty.

## Logs

- [Root vascular/methods searches](evidence/search_log_root.md)
- [Stochastic/molecular searches](evidence/search_log_stochastic.md)
- [Tissue/inverse searches](evidence/search_log_tissue.md)
- [Active/microbial searches](evidence/search_log_active.md)
- Additional queries are recorded inside [immune/mechanics coverage](#part-6) and [energetics/evolution coverage](#part-7).
- [Mechanochemistry coverage searches](evidence/search_log_mechanochemistry.md)

Search omissions, inaccessible full texts, untested methods and unresolved novelty are part of the result. A further exact claim search is required when a concrete algorithm exists.


<a id="part-10"></a>

# Annotated source register

Review cutoff: 22 September 2026. See [search protocol](#part-9) for scope and limitations.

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

