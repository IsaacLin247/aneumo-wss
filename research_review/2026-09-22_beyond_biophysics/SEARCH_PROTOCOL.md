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

This protocol was assembled from the actual [environment search log](evidence/search_log_environment.md), [methods search log](evidence/search_log_methods.md), and [energy/materials report](evidence/energy_materials.md), together with the root's eight-route coverage inventory. The detailed query records in those logs are stronger provenance than a generic account of what a literature review could have searched. The energy report documents exact primary-source comparisons and access checks; its separate search log/source registry are companion artifacts as they are assembled. Root-route coverage is reported by the root synthesis, not independently reconstructed from a nonexistent query log here.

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
