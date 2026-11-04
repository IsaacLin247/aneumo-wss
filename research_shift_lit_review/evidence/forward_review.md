# Four direct forward-surrogate precedents

Verified on 17 September 2026 through exact DOI/title searches and primary metadata. This is a bounded supplement to the methods and hemodynamics reviews. Bibliographic details are in `forward_references.bib`. Reported error percentages below have different definitions, anatomy distributions and test protocols; they do not form a common leaderboard.

## Suk et al. (2024), `suk2024equivariant`

**Mesh neural networks for SE(3)-equivariant hemodynamics estimation on the artery wall.** Julian Suk, Pim de Haan, Phillip Lippe, Christoph Brune, Jelmer M. Wolterink. *Computers in Biology and Medicine* **173**, 108328. DOI **10.1016/j.compbiomed.2024.108328**. Published journal article; early online 19 March, issue May 2024.

Primary access: [publisher abstract](https://www.sciencedirect.com/science/article/pii/S0010482524004128), [full author manuscript](https://arxiv.org/html/2212.05023), [institutional final PDF](https://pure.uva.nl/ws/files/182453236/Mesh_neural_networks_for_SE_3_-equivariant_hemodynamics_estimation.pdf); DOI/authors also checked against publisher-deposited Crossref metadata.

Sections 4.1–4.6 evaluate equivariant mesh graph networks for vector-valued WSS, pulsatile flow, inflow conditioning, remeshing and a real coronary bifurcation. The abstract reports 7.6% approximation error and 0.4% NMAE on synthetic coronary arteries. Section 4.6 finds qualitative directional agreement but substantial quantitative degradation on one real anatomy.

**Implication:** equivariant WSS prediction, inflow conditioning, transient WSS and remeshing robustness are established. This is a coronary, predominantly synthetic evaluation, not a large independent intracranial-patient validation. It supports using equivariance as a baseline property instead of claiming it as the new project.

## Lannelongue et al. (2026), `lannelongue2026physics`

**Physics constrained graph neural network for real time prediction of intracranial aneurysm hemodynamics.** Vincent Lannelongue, Paul Garnier, Pablo Jeken-Rico, Aurèle Goetz, Philippe Meliga, Yves Chau, Elie Hachem. *npj Digital Medicine* **9**, 212. DOI **10.1038/s41746-026-02404-z**. Journal article, published 6 February 2026; publisher lists version of record 13 March.

Primary access: [publisher full text](https://www.nature.com/articles/s41746-026-02404-z), directly retrieved successfully through HTTP after web-tool redirects; [PubMed record](https://pubmed.ncbi.nlm.nih.gov/41652107/). Crossref independently verifies metadata.

Results/Dataset describes **105 semi-idealized geometries**, combining patient-derived bulges with toroidal parent arteries. Results/Numerical performance and Methods/Evaluation metrics derive WSS from predicted velocity, evaluating TAWSS and sac-averaged WSS. Local reported WSS errors use ground-truth maximum normalization, not relative L2. Discussion reports average 50-step velocity error of **11% across four real held-out cases versus 1.6% in the original test set**.

**Implication:** transient physics-constrained aneurysm GNNs and velocity-derived WSS already exist. The remaining opportunity is measurement reliability under anatomical shift, not first full-field transient prediction. Its semi-idealized training data and small real-case panel limit clinical-generalization claims.

## Sheng et al. (2026), `sheng2026pointnet`

**Geometry-aware PointNet for rapid prediction of cerebral aneurysm hemodynamics.** Yiying Sheng, Chengjiaao Liao, Weiran Li, Enyu Yang, Yinling Zhu, Hao Sun, Hwa Liang Leo. *Computer Methods and Programs in Biomedicine* **279**, 109308. DOI **10.1016/j.cmpb.2026.109308**. Journal article; PubMed article date 6 March, issue 15 May 2026.

Primary access: [PubMed structured author abstract](https://pubmed.ncbi.nlm.nih.gov/41825291/); publisher full-text access failed. Exact authors/title/volume checked through Crossref. **Evidence level is abstract, not a full methods audit.**

The study generates **984 idealized middle-cerebral bifurcation aneurysms**, uses pulsatile CFD but predicts **peak-systolic snapshots**, and augments its point network with wall distance. The abstract reports WSS rL2 **23.9%**, velocity rL2 **19.2%**, and substantial non-idealized OOD degradation. Its reported OOD error pair is not unambiguously assigned to a field in the abstract, so it should not be relabeled as WSS-specific without the full paper.

**Implication:** geometry/wall-distance point networks for aneurysm velocity/WSS are already directly published. Snapshot prediction is distinct from complete pulsatile dynamics. Reliability under new geometry is explicitly unresolved by its authors.

## Weidner et al. (2026), `weidner2026inpainting`

**Inpainting physics: self-supervised learning for context-driven fluid simulation.** Jonas Weidner, Yeray Martin-Ruisanchez, Daniel Rueckert, Benedikt Wiestler, Julian Suk. **Preprint**, arXiv **2605.08832v3**, 14 August 2026; first submission 9 May. [Full text](https://arxiv.org/html/2605.08832v3).

Section 3.1 trains on Aneumo mass flows `{2,2.5,3,3.5}` and holds out `{1,1.5,3.75,4}`. To reduce nearby-shape leakage, sequential geometry indices are split as test **1–1093**, validation **1094–2158**, training **2159–10660**; test evaluation samples 100 geometries. This is a deliberate proximity-aware split, not demonstrated patient-parent independence. External AneuG evaluation time-averages the transient data and fits a constant velocity scale (**86.97**) to Aneumo; these qualifications matter when interpreting domain transfer.

Methods/Experiments demonstrate context-conditioned velocity completion and local geometry edits. The Limitations paragraph explicitly excludes pressure, WSS, forces and derived endpoints.

**Implication:** local-geometry hemodynamic reuse and boundary-context shift are already explored on this exact dataset. The new project's wall-measurement consistency and correction questions remain distinct from this velocity-only inpainting result. It is not evidence of biological growth prediction.

## Search/access record for this bounded supplement

Exact queries executed: `S0010482524004128`; `s41746-026-02404-z`; `10.1016/j.cmpb.2026.109308`; Suk's complete paper title; publisher-specific queries for `105` and `four`; PubMed-specific query for `23.9`. Opened all four requested primary URLs, then primary author manuscripts or NLM records where needed. Direct HTTP retrieval confirmed the full publisher Lannelongue article and exact Weidner Section 3.1 split. No evaluation numbers were taken from secondary narrative reviews. This supplement verifies bounded claims; it does not assert an exhaustive field-wide novelty search.
