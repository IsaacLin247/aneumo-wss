# Search log: stochastic and molecular biophysics

Search date/cutoff: 22 September 2026. Scope: stochastic biochemical networks, controlled single-cell dynamics, antibiotic persistence, molecular kinetics, coarse graining/memory, condensates and protein ensembles. No source published after this cutoff was intentionally included. This records query families, important follow-up decisions and remaining verification boundaries; it is not represented as a PRISMA systematic review or a complete raw search-engine export.

## Search progression

| Query family / representative literal terms | Follow-up and decisive result |
|---|---|
| `NeSO Neural Spline Operators Risk Quantification`; `PIPE physics informed risk probability`; `DeepSKA stochastic reaction` | Opened primary abstracts, PIPE proceedings, and full DeepSKA HTML. Generic reaction/risk-operator novelty substantially occupied. |
| `DeepCME chemical master equation`; `neural network stochastic reaction networks rare events`; `chemical master equation neural operator` | DeepCME author code/manuscript and later PMC; NMI 2023 autoregressive CME; 2025 large-network/rare-event preprint; Nessie mixture-distribution approach. |
| `DeepONet escape dynamics mean first exit time`; `REACT stochastic optimal control rare events` | Opened publisher abstract/section excerpts for escape-DeepONet; full REACT v3 HTML, including discrete-chain appendix. Rejected diffusion-to-discrete as sufficient novelty. |
| `learning importance sampling stochastic reaction networks`; `control variates chemical reaction networks` | Found neural optimal-control importance sampling and older moment control variates. Exact SSA versus tau-leap discretization distinguished. |
| `physics informed neural SDE single cell`; `pseudodynamics physics informed`; `NeuroVelo` | PI-SDE, Pseudodynamics+ preprint and NeuroVelo verified through primary articles/abstracts. Snapshot-to-landscape route is crowded and identifiability-sensitive. |
| `density physics informed neural network cell heterogeneity signal transduction` | Existing density-PINN inverse signaling work found, preventing a broad first-distribution-learning claim. |
| `single cell optogenetic control deep learning public data`; `Deep model predictive control gene expression` | Full Nature Communications deepcellcontrol article and Zenodo archive. Real intervention data became leading feasibility lead. |
| `Bayesian filtering model predictive control stochastic gene expression single cells` | Author manuscript for Physical Biology 2023 CME/filtering control. Deterministic LSTM is not the only baseline. |
| `optoFGFR ERK KTR optogenetic dataset`; `Optogenetic actuator ERK biosensor circuits` | Full MSB primary article, Mendeley v2 dataset, GitHub LFNS inference/model repository. Second public input/output system; already explicit mechanistic observation model and Bayesian inference. |
| `antibiotic persistence single cell lineage data`; `aging persistence mother machine Dryad` | Nature Communications lineage study, three-state genealogical model, AAC age/persistence data. Public tables verified; independent experimental families remain small. |
| `gene expression dynamics antibiotic survival`; `growth independent antibiotic single cell`; `Salmonella stress persisters clearance` | Existing expression-history prediction and conflicting biological evidence invalidate a universal slow-growth/persister model. |
| `non Markovian coarse graining neural networks memory thermodynamics`; `MEMnets`; `Probabilistic Forecasting Coarse Grained Molecular Dynamics` | MEMnets NCS 2025, PFCG JCTC 2026, earlier generalized Langevin/GENERIC work. Generic memory or thermodynamic constraint is not new. |
| `Implicit Transfer Operator`; `Boltzmann priors Implicit Transfer Operators`; `TITO molecular dynamics`; `MDGen`; `Spectral Diffusion Protein Dynamics` | ITO, BoPITO, published TITO, MDGen and 2026 DynaMode preprint. Transfer across timesteps/molecules is a crowded frontier. |
| `Girsanov uncertainty rare event kinetics`; `kinetic uncertainty machine learned potential` | July 2026 uncertainty-propagation preprint directly attacks generic kinetic UQ novelty. |
| `mdCATH dataset`; `ATLAS protein molecular dynamics dataset` | Dataset articles and public repository links verified. mdCATH 1 ns storage is inadequate for methods requiring high-frequency short-memory trajectories. |
| `BioEmu equilibrium ensembles`; `transferable coarse grained protein model` | Science 2025 BioEmu and transferable coarse-grained protein work. Equilibrium data/model scale high; not automatically a rate model. |
| `active learning thermodynamics dynamics condensates`; `phase separation propensity disordered protein sequence CALVADOS` | PNAS 2024 phase/mobility tradeoff design and PNAS 2025 phase free-energy prediction. No sufficient comparable public nonequilibrium-material-response dataset established. |
| `neural controlled differential equations partially observed systems operator semigroup composition controlled Koopman Markov generator`; `neural operator controlled stochastic systems Chapman Kolmogorov partially observed filtering generator`; `neural operator chemical master equation time dependent control semigroup compositional` | Controlled Koopman, compositional Koopman, neural CDEs and conditional-Gaussian Koopman filtering found. Composition/filtering alone not a novel method. |
| `protein ligand binding kinetics machine learning milestoning 2025 2026`; `protein ligand residence time database kinetic public koff kon 2025 SKEMPI KOFFI` | KOFFI primary database article; experiment-guided milestoning; July 2026 descriptor-free AIMMD preprint. Broad binding-kinetics route also highly occupied. |
| `controlled stochastic neural operator semigroup composition hidden state inference observability`; `learning controlled Markov generators neural networks partially observed biochemical reaction network input` | Reinforced classical system-identification and hidden-state baselines; did not establish a new controlled-composition principle. |

## Primary-source follow-up and temporal checks

- Journal and proceedings pages, arXiv/bioRxiv primary manuscripts, PMC primary full texts, author-hosted accepted papers, public dataset records and author code repositories form the evidence registry.
- Reviews and aggregators were used only for navigation, not as primary evidence for the route assessments. Search results for a September 2026 molecular-kinetics review were not counted as a primary discovery.
- DeepSKA, NeSO as examined, REACT, Pseudodynamics+, DynaMode, Girsanov kinetics and descriptor-free AIMMD are explicitly labeled preprints. Publication of a preprint does not validate its empirical claims.
- TITO's original arXiv posting is October 2025; author-hosted published-paper metadata identifies the April 2026 Science Advances article. The report distinguishes these dates.
- The deepcellcontrol archive appeared in 2023 and its journal article in 2024. ERK data v2 was posted June 2022. Archive publication date and experiment date are not interchanged.
- Physical Biology Bayesian control was checked through the primary author manuscript rather than relying on a secondary description.
- MEMnets and PFCG publication metadata were verified through primary indexed records. Some PMC/publisher pages were intermittently blocked; the access level in the registry says when only abstracts/indexed excerpts were available.

## Data verification actually performed

The Zenodo record was opened. `datasets.zip` and `experiments.zip` public preview pages were inspected. When web rendering failed for the former, a small HTTP request and HTML parsing retrieved the preview successfully; no ZIP was downloaded. Archive sizes, MD5 values, seven dated acquisition folders, per-folder input/observation array names and ten historical control-experiment folders were recorded. The detailed evidence document provides the manifest. Actual NumPy shapes, inclusion masks, track censoring and experiment metadata values have **not** been audited.

The Mendeley ERK v2 landing page was opened and its date/license/data-and-code description verified. LFNS GitHub README/model directory was inspected. The exact ERK file manifest and array-level metadata remain a next-step check. The Dryad aging/persistence dataset landing page and small-file manifest were read; tables were not analyzed. mdCATH and ATLAS article/data descriptions were verified, not downloaded. PFCG repository README was inspected; linked high-frequency peptide trajectories have not been individually downloaded or qualified for the proposed kinetic question.

## Kill-search conclusions

1. A physics-informed operator for stochastic risk is not novel in the broad form: NeSO, PIPE, escape-DeepONet and DeepSKA are direct neighbors.
2. A new rare-event network is insufficient without total-cost comparison to simulation correction, importance sampling, splitting and finite-state methods.
3. Hidden-state dynamics plus controlled composition is not automatically novel: controlled Koopman, neural CDEs, predictive-state methods and Bayesian filtering precede it. Root's parallel search adds observable-operator/predictive-state history representations, Rao–Blackwellized CME filters and September 2026 uncertainty-envelope operator work.
4. A new observation model is not sufficient for ERK: the existing study already contains one.
5. Memory and thermodynamic structure are not unoccupied molecular ideas: MEMnets, PFCG and earlier non-Markovian constrained learning are direct comparators.
6. Uncertainty for rates is not an untouched opening: the July 2026 Girsanov preprint is a close threat.
7. Shared, descriptor-free learned binding committors already appear in July 2026 AIMMD work.
8. Protein/ligand family splits and complete trajectory grouping are necessary scientific hygiene; they do not on their own establish a new learning principle.

## Remaining work before a project commitment

No full algorithmic novelty theorem has emerged. The two feasible next gates are public controlled-cell baseline reproduction/protocol qualification and a full-text mathematical comparison for projection-induced kinetic error. A new source may still remove an apparent gap. Prospective intervention validation cannot be supplied under the current no-wet-lab constraint; retrospective held-out public interventions must be clearly named as such. Nothing in this search establishes award odds or a guaranteed prestigious-journal outcome.
