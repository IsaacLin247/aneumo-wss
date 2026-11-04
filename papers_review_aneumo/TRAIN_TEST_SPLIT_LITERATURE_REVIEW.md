---
title: "Train–test splitting for related geometries and scientific machine learning"
subtitle: "A critical literature review with recommendations for Aneumo"
date: "1 October 2026"
lang: en-US
---

**Main conclusion.** For a surrogate intended to predict flow in previously unseen source anatomies, the primary benchmark should separate authoritative anatomical parents, including all their descendants and simulation conditions. Stratification can balance those groups; it cannot establish their independence. Similarity-based splitting adds a different test: performance on shapes deliberately separated from the training distribution. Neither the easiest nor the hardest split is automatically the right estimate of deployment performance.

**Scope.** This is a targeted narrative review, not a systematic review or meta-analysis. It connects research on repeated observations, structured cross-validation, biomolecular similarity, distribution shift, and CFD surrogates. Searches and source checks were performed on 1 October 2026, starting from DataSAIL and following relevant methodological references. Twenty scholarly records, including an addendum and explicitly identified preprints, and official software documentation are cited. Recommendations for Aneumo are our synthesis, not claims that the cited splitting algorithms have been validated on this dataset. No new splits or training results were generated.

# 1. The prediction question determines the split

The first decision is what must be new at prediction time. A vascular dataset can contain many mesh points from one simulation, multiple flows for one geometry, and many geometries descended from one patient anatomy. These are different units of novelty. Holding out points, simulations, geometries, parents, or entire acquisition sites answers different questions.

Saeb et al. demonstrate why record-level validation can be optimistic when repeated measurements from the same individual appear in training and testing. Their recommendation depends on the use case: prediction for new individuals requires subject-level separation, whereas prediction of future states for an already observed individual requires an appropriate temporal design. This is closely analogous to the distinction between new-parent prediction and predicting additional variants or conditions of a known parent. [Saeb et al., 2017](https://doi.org/10.1093/gigascience/gix019)

The accompanying perspectives by Little, Varoquaux and colleagues caution against interpreting this as a universal rule that subject-wise splitting solves every evaluation problem. Sampling, confounding, the target population, and the information available at deployment remain relevant. A parent-exclusive benchmark can still be unrepresentative of future patients. [Little et al., 2017](https://doi.org/10.1093/gigascience/gix020)

Rabinowicz and Rosset formalize the issue for correlated data: validity depends on matching the relationship between training and test observations to the relationship expected at prediction time. Correlation alone does not invalidate every cross-validation procedure. Their covariance-based corrections are developed under specified statistical settings, rather than providing a universal correction for neural-operator benchmarks. [Rabinowicz and Rosset, 2022](https://arxiv.org/html/1904.02438)

For Aneumo, the useful distinction is therefore between **unacknowledged overlap that contradicts a claim** and **intentional reuse that belongs to the task**. Sibling anatomies in both partitions are incompatible with a claim of unseen-parent prediction. They may be appropriate for a separately labeled experiment on local modifications of familiar anatomy. Similarity between unrelated parents is not, by itself, proof of improper information leakage.

# 2. A comparison of splitting techniques

The following table translates the literature into the hierarchy of a CFD dataset. The last column states the limit of the inference, not necessarily a defect in the technique.

| Technique | What is separated | Question it can answer | Main limitation for Aneumo |
|---|---|---|---|
| Random point or patch split | Locations within fields | Can a fitted model interpolate missing field values? | Same simulation and anatomy can occur in both sets. |
| Random simulation split | Geometry–condition records | Can a model predict withheld records from this collection? | Identical geometry at other flows, or sibling geometries, may remain in training. |
| Geometry-disjoint split | Exact geometry identifiers | Can it predict an unobserved mesh/shape realization? | Synthetic descendants of the same parent may cross partitions. |
| Ordinary stratified split | Records, with balanced categories | Are categories represented in each partition? | Category balance does not prevent shared ancestry. |
| Parent-grouped holdout | Complete ancestral groups | Can it predict new source anatomies from the sampled population? | Does not guarantee distant morphology or external validity. |
| Stratified grouped split | Whole parents, with category balance | Same question with improved anatomical coverage across folds | Rare categories and large families can make balance infeasible. |
| Grouped K-fold / leave-one-parent-out | Parents across repeated evaluation folds | How stable is new-parent performance within the available cohort? | Few parents still imply weak population-level evidence. |
| Similarity-cluster or threshold split | Morphologically related groups | Can it transfer beyond a specified neighborhood of training shapes? | Depends on the descriptor, distance and threshold. |
| Condition or parameter holdout | Flow rates, waveforms or other parameters | Can it interpolate or extrapolate in operating conditions? | Does not imply new-anatomy generalization. |
| Temporal / trajectory-blocked split | Future records or entire simulated trajectories | Can it forecast without access to unavailable future information? | Chronology and trajectory novelty are separate from parent novelty. |
| External domain holdout | Dataset, site, solver or acquisition pipeline | Does it transfer to a specified new domain? | Several changes may occur together, obscuring the cause of failure. |
| Nested grouped cross-validation | Outer evaluation parents and inner selection parents | How does the entire model-selection procedure generalize? | Computationally expensive; cannot manufacture anatomical diversity. |

This taxonomy combines the use-case analysis above with structured cross-validation, molecular benchmarks and domain-shift evaluation. [Roberts et al., 2017](https://doi.org/10.1111/ecog.02881), [MoleculeNet](https://doi.org/10.1039/C7SC02664A), [WILDS](https://proceedings.mlr.press/v139/koh21a.html), [Cawley and Talbot, 2010](https://jmlr.org/papers/v11/cawley10a.html)

# 3. What the methodological literature establishes

## 3.1 Grouping and stratification address different problems

Grouping constrains which observations must remain together. Stratification attempts to preserve selected category proportions. A stratified random split can place variants from every parent into every partition, producing excellent category balance while failing an unseen-parent evaluation.

Official scikit-learn documentation distinguishes `GroupKFold`, which prevents group overlap, from `StratifiedGroupKFold`, which additionally attempts to balance class proportions. Balance is approximate, and the grouping variable must be supplied correctly. Neither function discovers ancestry. For regression, continuous WSS values are not directly suitable class labels; predefined anatomical categories or a separately justified binning scheme are needed if stratification is desired. [scikit-learn documentation](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)

Our implication is to make ancestry separation a hard requirement and anatomical balance a secondary objective. If both cannot be achieved, report the imbalance or reduce the number of folds. Do not split a family merely to obtain an exact 80/10/10 ratio. Stratification on known labels is not automatically leakage, but choosing bins or partitions after inspecting model performance creates a different selection problem.

## 3.2 Blocking must be matched to the intended extrapolation

Roberts et al. examine temporal, spatial, hierarchical and phylogenetic dependence. Their simulations and examples support blocking when random validation fails to reproduce the intended prediction setting. They also show why blocking and extrapolation should be distinguished: a block can accidentally exclude an entire region of predictor space, making an interpolation assessment unnecessarily pessimistic. [Roberts et al., 2017](https://doi.org/10.1111/ecog.02881)

Applied to vascular geometry, leaving out an unrelated parent does not necessarily create an unusual morphology. Conversely, leaving out all highly tortuous or very large aneurysms creates a deliberate morphology shift even if all parents were already disjoint. Report these separately. Spatially withholding part of one simulated vessel tests within-vessel reconstruction, not transfer to another patient.

## 3.3 Scaffold and homology splits motivate shape-aware evaluation

MoleculeNet helped establish that molecular benchmarks require alternatives to random partitioning. It describes random, scaffold and temporal splits, among other task-specific choices; a scaffold split groups molecules by a shared structural framework. The analogy is useful but imperfect: a molecular scaffold is a structural category, whereas an anatomical parent is provenance. Similar-looking vessels can have unrelated origins. [Wu et al., 2018](https://doi.org/10.1039/C7SC02664A)

GraphPart addresses a stronger requirement in sequence datasets: preventing pairs above a specified identity threshold from occurring in different partitions. It combines clustering with reassignment and removal of sequences to resolve remaining conflicts. This exposes two limitations of generic clustering: separate cluster labels need not imply sufficient pairwise separation, and enforcing a threshold can require discarding data. Its guarantees concern the supplied sequence comparison, not unknown biological relationships or arbitrary geometric distances. [Teufel et al., 2023](https://doi.org/10.1093/nargab/lqad088)

Lo-Hi distinguishes lead optimization around familiar compounds from identifying structurally novel hits. It argues that conventional scaffold benchmarks need not reproduce either practical setting and develops a graph-based split for hit identification. The transferable lesson is to define the required novelty before selecting a grouping rule. Its chemical similarity thresholds have no direct numerical interpretation for vascular shapes. [Steshin, 2023](https://arxiv.org/html/2310.06399)

For Aneumo, similarity should be measured with descriptors relevant to the intended claim: topology, vessel caliber, sac/neck geometry, centerline curvature and surface shape are possible candidates. This is a proposed analysis, not a validated metric. Rotation should not create artificial anatomical novelty; removing scale entirely could hide physically important size differences. A learned shape embedding also requires an explicit account of the data used to fit it.

## 3.4 DataSAIL: the paper that motivated this review

Joeres, Blumenthal and Kalinina formulate splitting as minimizing aggregate similarity across partitions subject to size and class-balance constraints. Their scalable approach clusters observations and applies integer linear programming. Experiments cover molecular properties and paired biomolecular inputs; lower cross-split similarity often accompanies worse measured predictive performance. The result concerns evaluation difficulty, not an automatic improvement in the trained model. [DataSAIL, 2025](https://www.nature.com/articles/s41467-025-58606-8)

Three qualifications matter. Its objective is not a guarantee that every cross-split pair lies below a similarity threshold. Its biological demonstrations do not establish an appropriate vascular similarity metric. In two-entity splitting, some observed pairs are discarded because their constituent entities receive incompatible partition assignments. Applying the approach to Aneumo therefore requires task-specific choices and a retention audit. [DataSAIL, 2025](https://www.nature.com/articles/s41467-025-58606-8)

The **13 February 2026 addendum** compares against published dataset partitions, including PINDER and PLINDER. PINDER's curated split has lower leakage under the reported similarity score than the tested DataSAIL split. This limits any interpretation that the optimizer universally produces the best benchmark; optimizing a particular similarity score is also not proof of matching a deployment population. [DataSAIL addendum, 2026](https://www.nature.com/articles/s41467-025-67495-w)

## 3.5 Temporal realism can differ from maximum dissimilarity

SIMPD studies medicinal-chemistry projects with actual chronological data and constructs simulated temporal splits. Its evaluation uses 138 project datasets and finds its simulated splits generally more predictive of temporal performance than random or neighbor splits. The paper also documents why random splits can be optimistic and chemically separated splits can be pessimistic for the intended project setting; neither direction is universal. [Landrum et al., 2023](https://doi.org/10.1186/s13321-023-00787-9)

For a vascular project, timestamps can mean acquisition date, disease progression, CFD time, or file-generation order. These are not interchangeable. A numerically consecutive block of geometry IDs does not establish temporal realism or ancestry separation. For pulsatile data, overlapping time windows from the same trajectory should not be treated as independent new simulations. A forecasting evaluation may legitimately use an observed prefix, provided its permitted context is specified.

## 3.6 Multiple novelty axes require multiple evaluations

Park and Marcotte show that pair-input prediction has distinct test settings depending on whether both, one, or neither constituent entity appeared during training. Random pair splits can predominantly measure the easiest entity-overlap setting and conceal weaker performance in the others. [Park and Marcotte, 2012](https://doi.org/10.1038/nmeth.2259)

Our adaptation is a parent-by-condition evaluation matrix:

| Anatomy status | Familiar condition values | Withheld interior condition values | Values outside the training range |
|---|---|---|---|
| Familiar parent | Withheld variant/pair interpolation | Condition interpolation on familiar anatomy | Condition extrapolation on familiar anatomy |
| Unseen parent | New-parent prediction | Joint anatomy and condition interpolation | Joint anatomy and condition extrapolation |

Every evaluated case must itself be withheld. For the new-parent row, no descendant of a scored parent enters fitting or model selection. A withheld rate within the numerical training range is interpolation, even though its exact value was unseen. For multivariate boundary conditions, being within each marginal range does not guarantee coverage of the joint combinations. Unlike a protein identifier, flow rate is continuous and ordered; numerical distance and operating range must be reported.

## 3.7 External validation tests additional forms of shift

WILDS benchmarks naturally occurring changes across domains such as hospitals, camera locations and time periods. Its relevance is the explicit specification of the source and target domains, rather than treating every test set as the same generalization task. [Koh et al., 2021](https://proceedings.mlr.press/v139/koh21a.html)

For Aneumo, an external vascular collection may simultaneously change anatomy, segmentation, meshing, solver, rheology and boundary conditions. A performance drop establishes a transfer problem, but does not isolate which change caused it. A successful transfer remains specific to the external cohort and reference quantities tested. CFD-to-CFD agreement does not independently establish in-vivo WSS accuracy or clinical usefulness.

# 4. Evidence specific to CFD and vascular surrogates

PDEBench covers multiple equations, initial conditions, boundary conditions and parameters. It also illustrates a frequently overlooked distinction: its conventional PINN baseline is fitted for a specific sample/problem instance, whereas an operator is trained to transfer between instances. Holding out collocation coordinates in one PINN solution and holding out geometries from an amortized operator are different experiments. Test-time fitting and its cost must be disclosed in comparisons. [Takamoto et al., 2022](https://arxiv.org/html/2210.07182)

The May 2025 Aneumo benchmark describes its validation split in terms of geometric deformations and sampled CFD cases. This prose is insufficient to reconstruct a verified parent-disjoint manifest; the terminology should not be treated as evidence of either confirmed parent separation or confirmed leakage. The actual case-to-parent assignments remain necessary. [Li et al., 2025, benchmark section](https://arxiv.org/html/2505.14717v1)

The revised equivariance paper, **When Does Equivariance Help?**, was posted as version 2 on 28 September 2026; version 1 was titled **Symmetry in the Wild**. Its Appendix B still describes the Aneumo split as stratified according to underlying base anatomies. That statement alone does not establish whether a base anatomy is confined to one partition. Grouping and stratification should be reported as separate operations, with ancestry intersections checked directly. [Rygiel et al., 2026, v2](https://arxiv.org/html/2605.18816v2)

A particularly relevant example is Rygiel et al.'s abdominal-aortic WSS study. It describes 10-fold evaluation on 100 anatomies, with each training fold containing 90 unique geometries and four simulations per geometry. It additionally evaluates an ensemble on 118 external anatomies and studies boundary-condition variation, remodeling, topology and mesh sensitivity. This is a useful example of evaluating several transfer axes. Its external ensemble and internal fold models are different prediction procedures, however, and its anatomy/physics differ from Aneumo. [Rygiel et al., 2025, Sections 3 and 3.5](https://arxiv.org/html/2507.22817v1)

Taken together, these papers support a more informative benchmark than a single random-versus-family comparison. They do not provide a universal percentage by which grouping should worsen WSS or velocity error, and their scores should not be pooled across different targets, metrics or information budgets.

# 5. Model selection can leak even when parents are separated

Cawley and Talbot show that optimizing a noisy model-selection criterion can create selection bias large enough to distort comparisons between learning algorithms. A final test set repeatedly consulted to choose architectures, losses or split settings becomes part of the selection procedure. Nested evaluation separates inner tuning from outer assessment. [Cawley and Talbot, 2010](https://jmlr.org/papers/v11/cawley10a.html)

Kapoor and Narayanan place split-related problems within a broader taxonomy of leakage in scientific ML, including errors elsewhere in the analysis pipeline. Their work motivates recording information flow, not just listing a train/test ratio. Bernett et al.'s perspective similarly emphasizes hidden dependencies in biological data and structured questions for detecting leakage. The latter is cited here at the level supported by its publisher abstract; its full subscription text was not used. [Kapoor and Narayanan, 2023](https://doi.org/10.1016/j.patter.2023.100804), [Bernett et al., 2024](https://www.nature.com/articles/s41592-024-02362-y)

Our application is to include normalization, feature selection, learned geometry encoders, tokenizers, calibration and checkpoint selection in the partition audit. An encoder trained on final-test geometries introduces target-domain exposure even if velocity labels were absent. That can be valid in a declared transductive or adaptation setting, but differs from a zero-exposure claim.

Constructing a benchmark using geometry descriptors from the available pool is not automatically the same as training the predictive model on that pool. State what the split designer used, freeze the procedure before comparing model outcomes, and keep its role distinct from model fitting. In particular, do not search for a geometry metric or split threshold that makes the preferred model win.

# 6. Recommended evaluation design for Aneumo

The following is a proposed protocol derived from the review. It is not an already validated split or a claim that one published tool solves all of its steps.

## 6.1 Define and preserve authoritative ancestry

Create a manifest linking source patient, anatomical parent, synthetic variant, simulation condition, mesh realization and any repeated trajectory. Where one patient contributes multiple related anatomies, use the patient as the outer grouping unit for a new-patient claim. Where synthesis uses several parents, shared ancestry can connect larger groups; preserve the ancestry graph rather than assigning an arbitrary single parent.

For the primary new-parent benchmark, every descendant and flow condition inherits the parent's role. Preserve separate training, validation and final-test parents. Dataset size should be reported at each level: patients/parents, variants, simulations and points. A million mesh nodes do not constitute a million independent anatomical examples.

If ancestry is unavailable, similarity clusters provide a provisional assessment, not an authoritative reconstruction of lineage. Report the experiment as cluster-held-out, disclose the metric and examine sensitivity to clustering choices.

## 6.2 Maintain a primary benchmark and separate stress tests

Use a **parent-exclusive, anatomically balanced benchmark** as the main estimate for new anatomies drawn from the represented population. Select a few relevant categories in advance; avoid so many strata that each contains only one parent. Give parent counts and category distributions for every partition.

Keep separate evaluations for known-parent interpolation, deliberately distant morphology, withheld flow conditions, remeshing and an external cohort. These may share a training model where appropriate, but should not be averaged into an unexplained headline score. If an experiment changes the training-condition set, it is a separate training protocol and should be labeled accordingly.

For a morphology stress test, keep parents intact and then apply predefined geometric separation. Audit nearest-training-parent distances, both typical and extreme, rather than relying on a two-dimensional embedding plot. Report which families or rare categories are excluded by the construction and the resulting data retention.

## 6.3 Decide between holdout and nested grouped validation

With enough independent parents, reserve a final cohort and perform grouped validation within development data. With a smaller cohort, nested grouped cross-validation can evaluate a specified tuning procedure more efficiently in terms of data usage: the inner loop chooses settings and the outer loop measures performance on unseen parents. Test labels must remain unavailable to each fold's model-selection process.

Leave-one-parent-out can expose case-specific failures, but one difficult parent is not a population estimate. Repeated grouped holdouts help reveal split sensitivity; overlapping test sets across repetitions are not independent replications. Report the split seed separately from the optimization seed. Repeating training on the same parents measures optimization variability, not new anatomical evidence.

## 6.4 Match metrics and uncertainty to the anatomical unit

Predefine volume-weighted velocity error and area-weighted WSS error, alongside any paper-compatible metric needed for replication. First compute simulation-level scores, then an explicitly weighted parent-level score, then summarize across parents. Equal parent weighting and equal simulation weighting answer different population questions when family sizes differ. Specify the treatment of near-zero denominators.

Report per-parent results, central tendency, difficult cases and paired model differences. A parent bootstrap on a fixed held-out cohort can describe uncertainty across sampled anatomies; it does not by itself include retraining uncertainty. With very few parents, its intervals are also unreliable. For nested folds, overlapping training sets complicate simple independence assumptions.

Varoquaux shows that small samples can produce large uncertainty in cross-validation estimates and that standard errors calculated across folds can substantially understate it. The general lesson applies here, but numerical error bars from neuroimaging should not be transferred to WSS. [Varoquaux, 2018](https://doi.org/10.1016/j.neuroimage.2017.06.061)

## 6.5 Use a controlled study to quantify the effect of related training examples

A random-split score minus a parent-held-out score is not automatically a causal estimate of leakage: the test population, training coverage and sample counts may all change. A more focused experiment fixes the scored cases and compares access to their siblings against a control with a matched simulation budget drawn from unrelated parents. Keep conditions, model selection and computation comparable, repeat the control sampling, and describe the remaining change in anatomical coverage.

Such a study estimates the benefit of related examples under its chosen intervention. It does not establish a universal leakage penalty. Include a geometry-retrieval baseline to test how much of the task can be solved by reusing nearby training solutions. A similarity-based retrieval result is evidence about task difficulty, not proof of a neural model's internal mechanism.

## 6.6 Publish enough information to reconstruct the experiment

Release the source version, ancestry evidence, exact partition manifests, missing-case handling, descriptor and threshold definitions, preprocessing scope, permitted test-time information, tuning protocol and per-parent predictions. Check ancestry overlap across training, validation and testing, including pretraining and calibration. Save the actual loaded cohort inside every run, since intended manifests and successfully loaded data can differ.

No fixed ratio is intrinsically correct. The number and diversity of independent parents, the intended population, and the precision needed to compare methods should determine the allocation.

# 7. Implications for the scientific contribution

This literature changes how the project should frame its contribution. Correct grouping is necessary for a credible unseen-parent claim, but is an established evaluation principle. Ordinary stratification alone cannot repair shared ancestry. Similarity optimization supplies an additional benchmark design choice, not a biological certificate of independence or an automatic improvement in the predictor.

A useful research contribution could be a reproducible evaluation of how ancestral overlap, morphological distance and condition shift independently alter model rankings and WSS accuracy. A stronger methods claim would additionally require a distinct predictive or evaluation advance that survives comparison with these established approaches. The review supports a concrete evaluation framework; it does not establish that implementing DataSAIL or introducing another named split is itself novel.

# References and reading guide

The first five entries are the most useful starting sequence. Titles link directly to the source. Publication details distinguish journal articles from the specific preprint versions examined.

1. **Joeres, R., Blumenthal, D. B., and Kalinina, O. V. (2025).** [Data splitting to avoid information leakage with DataSAIL](https://www.nature.com/articles/s41467-025-58606-8). *Nature Communications* **16**, 3337. DOI: 10.1038/s41467-025-58606-8.
2. **Joeres, R., Blumenthal, D. B., and Kalinina, O. V. (2026).** [Addendum: Data splitting against information leakage with DataSAIL](https://www.nature.com/articles/s41467-025-67495-w). *Nature Communications* **17**, 1597. DOI: 10.1038/s41467-025-67495-w.
3. **Saeb, S., Lonini, L., Jayaraman, A., Mohr, D. C., and Kording, K. P. (2017).** [The need to approximate the use-case in clinical machine learning](https://doi.org/10.1093/gigascience/gix019). *GigaScience* **6**(5), gix019.
4. **Roberts, D. R., et al. (2017).** [Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure](https://doi.org/10.1111/ecog.02881). *Ecography* **40**, 913–929.
5. **Rygiel, P., Suk, J., Brune, C., Yeung, K. K., and Wolterink, J. M. (2025).** [Wall Shear Stress Estimation in Abdominal Aortic Aneurysms: Towards Generalisable Neural Surrogate Models](https://arxiv.org/html/2507.22817v1). Preprint, arXiv:2507.22817v1.
6. **Little, M. A., et al. (2017).** [Using and understanding cross-validation strategies. Perspectives on Saeb et al.](https://doi.org/10.1093/gigascience/gix020). *GigaScience* **6**(5), gix020.
7. **Rabinowicz, A., and Rosset, S. (2022).** [Cross-Validation for Correlated Data](https://arxiv.org/html/1904.02438). *Journal of the American Statistical Association* **117**(538), 718–731. Linked author manuscript.
8. **Wu, Z., et al. (2018).** [MoleculeNet: a benchmark for molecular machine learning](https://doi.org/10.1039/C7SC02664A). *Chemical Science* **9**, 513–530.
9. **Teufel, F., et al. (2023).** [GraphPart: homology partitioning for biological sequence analysis](https://doi.org/10.1093/nargab/lqad088). *NAR Genomics and Bioinformatics* **5**(4), lqad088.
10. **Steshin, S. (2023).** [Lo-Hi: Practical ML Drug Discovery Benchmark](https://arxiv.org/html/2310.06399). Author preprint, arXiv:2310.06399v1.
11. **Landrum, G. A., Beckers, M., Lanini, J., Schneider, N., Stiefl, N., and Riniker, S. (2023).** [SIMPD: an algorithm for generating simulated time splits for validating machine learning approaches](https://doi.org/10.1186/s13321-023-00787-9). *Journal of Cheminformatics* **15**, 119.
12. **Park, Y., and Marcotte, E. M. (2012).** [Flaws in evaluation schemes for pair-input computational predictions](https://doi.org/10.1038/nmeth.2259). *Nature Methods* **9**, 1134–1136.
13. **Koh, P. W., et al. (2021).** [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://proceedings.mlr.press/v139/koh21a.html). *Proceedings of ICML*, PMLR **139**, 5637–5664.
14. **Cawley, G. C., and Talbot, N. L. C. (2010).** [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research* **11**, 2079–2107.
15. **Varoquaux, G. (2018).** [Cross-validation failure: Small sample sizes lead to large error bars](https://doi.org/10.1016/j.neuroimage.2017.06.061). *NeuroImage* **180**, 68–77; first available online in 2017.
16. **Kapoor, S., and Narayanan, A. (2023).** [Leakage and the reproducibility crisis in machine-learning-based science](https://doi.org/10.1016/j.patter.2023.100804). *Patterns* **4**, 100804.
17. **Bernett, J., et al. (2024).** [Guiding questions to avoid data leakage in biological machine learning applications](https://www.nature.com/articles/s41592-024-02362-y). *Nature Methods* **21**, 1444–1453. Publisher abstract consulted.
18. **Takamoto, M., et al. (2022).** [PDEBench: An Extensive Benchmark for Scientific Machine Learning](https://arxiv.org/html/2210.07182). NeurIPS Datasets and Benchmarks; linked author manuscript.
19. **Li, X., et al. (2025).** [Aneumo: A Large-Scale Multimodal Aneurysm Dataset with Computational Fluid Dynamics Simulations and Deep Learning Benchmarks](https://arxiv.org/html/2505.14717v1). Preprint, arXiv:2505.14717v1.
20. **Rygiel, P., Suk, J., Yeung, K. K., Brune, C., and Wolterink, J. M. (2026).** [When Does Equivariance Help? Canonical Alignment in Neural Fluid Surrogates](https://arxiv.org/html/2605.18816v2). Preprint, arXiv:2605.18816v2, posted 28 September 2026; v1 title: *Symmetry in the Wild: The Role of Equivariance in Neural Fluid Surrogates*.
21. **scikit-learn contributors.** [Cross-validation: evaluating estimator performance](https://scikit-learn.org/stable/modules/cross_validation.html). Official implementation documentation, grouped-data section; accessed 1 October 2026.

**Project context.** Earlier local assessments are available in [ASSESSMENT_AND_NEXT_STEPS.md](ASSESSMENT_AND_NEXT_STEPS.md) and [DETAILED_NEXT_STEPS.md](DETAILED_NEXT_STEPS.md). They provide project history, not independent literature evidence. Their historical result values were not re-estimated for this review; current paper versions were checked separately above.
