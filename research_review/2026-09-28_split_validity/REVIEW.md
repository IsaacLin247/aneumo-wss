# Stratification, ancestry separation, and Aneumo evaluation

Research checked September 28, 2026. This is a methodological review and proposed experiment, not a new training result. Sources below are primary papers, official documentation, and the authors' repository. Public split manifests for AB-GATr were not available in the inspected repository.

**Decision.** Ordinary stratification cannot establish generalization to unseen parent anatomies. Grouping all descendants of each parent into one partition addresses ancestry overlap; stratification can then balance anatomical categories across those groups. Family overlap invalidates the interpretation of an evaluation as new-parent performance, but does not make the dataset unusable or establish a universal error penalty. A known-parent geometry-edit task can legitimately allow specified same-parent context, provided the evaluation matches that task.

**The operational distinction**

| Procedure | Same parent's variants can cross partitions? | Interpretation |
|---|---|---|
| Random or ordinary stratified geometry split | Yes | Potentially measures interpolation among familiar families |
| Stratification using parent identity as the class label | Yes; it can deliberately distribute every parent across partitions | Does not establish new-parent transfer |
| Grouped split using parent identity as the group | No, when identities and implementation are correct | Removes this particular source of dependence |
| Grouped split plus balancing anatomical categories | No | Appropriate main design for new parents from a comparable population |
| Similarity-based separation of entire morphology clusters | Depends on implementation; ancestry must still be protected | Can introduce a more demanding morphology-extrapolation task |

Illustrative example, not an experiment: putting 20 variants of parent A in training and five in testing is perfectly balanced by ancestry if every parent receives that allocation, but every test family is already represented in training. Holding out all of A's variants answers a different question. Class balancing and group exclusion are separate constraints. [Official StratifiedGroupKFold documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html) explicitly preserves groups while attempting class balance; [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html) provides class balance alone. For regression, any strata require a justified discrete metadata definition; parent identity belongs in the grouping variable.

**What the research establishes**

- Joeres et al., *Data splitting to avoid information leakage with DataSAIL*, Nature Communications (2025), directly compare ordinary stratification with stratification plus similarity-aware splitting on a molecular benchmark. Additional similarity constraints reduced their leakage score and made model evaluation harder. This is evidence that stratification alone does not control similarity overlap; it is not a measurement of Aneumo's penalty. [Paper, stratification experiment and Fig. 5](https://www.nature.com/articles/s41467-025-58606-8). The [2026 addendum](https://www.nature.com/articles/s41467-025-67495-w) extends comparisons to predefined dataset splits.
- Saeb et al., *The need to approximate the use-case in clinical machine learning*, GigaScience (2017), show that mixing records from the same subjects can overstate prediction on new subjects. Their central principle is matching evaluation to intended use. [Paper](https://pubmed.ncbi.nlm.nih.gov/28327985/).
- Roberts et al., *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure*, Ecography (2017), distinguish dependence-aware blocking from holding out regions of predictor space. This supports separating ancestry exclusion from deliberate morphological extrapolation. [Author-hosted paper](https://www.biom.uni-freiburg.de/mitarbeiter/dormann/roberts-et-al-2017-ecography.pdf/at_download/file).
- *Data leakage inflates prediction performance in connectome-based machine learning models*, Nature Communications (2024), finds variable effects: biological-family overlap was small in some studied cohorts, whereas repeated-subject leakage caused larger inflation. This is a useful counterexample to assuming every type of family overlap has an enormous effect. Biological relatives are not equivalent to synthetic deformations of one anatomy. [Paper](https://www.nature.com/articles/s41467-024-46150-w). The indexed primary full-text record was accessible through search; direct PMC opening returned a browser challenge.

**Status of the AB-GATr claim**

Section 2.4 of [*Symmetry in the Wild*, arXiv:2605.18816v1](https://arxiv.org/html/2605.18816v1) describes an 8495/1072/1093 split and says it is stratified according to base anatomies. That sentence does not specify whether all descendants of an anatomy stay together. Neither the split counts nor the reported 10.4–10.9% velocity errors settle the question. These remain reported velocity benchmarks with unverified ancestry exclusivity, not independently established family-clean WSS performance.

On September 28 the [official repository](https://github.com/PatRyg99/abgatr) still marked experiment reproduction as forthcoming. Its recursive main-tree API returned commit `49acb32083d3389e57dde0f7f82703366c4cba27`; the tree contained model code but no identifiable Aneumo split manifests or experiment data loader. This is an evidence gap, not proof of leakage. A decisive author clarification would state that every original anatomy's descendants and flow cases occupy exactly one partition and provide parent mapping plus train/validation/test manifests. No author was contacted.

**What our existing evidence means**

The [historical matrix](../../reports/family_leakage/family_leakage.tex) reports 12.96% within-family WSS and 74.5–127.6% cross-family WSS. The [September audit](../2026-09-17/RESEARCH_DIRECTION.md) records that these campaign raw artifacts are missing locally, the evaluation uses one held-out family, and training populations/configurations change. Those figures motivate correction but do not isolate a universal sixfold leakage effect.

A separate surviving [retrieval audit](../2026-09-17/audit_diagnostics.json) reports 15.47% mean WSS relative L2 by transferring a similar training shape's field, versus a historical 15.99% neural result on the same nominal 32/8 split. It is exploratory, and the neural checkpoint was not reevaluated. It demonstrates that this benchmark admits a strong shape-transfer baseline; it does not prove the network uses that mechanism. These records were inspected, not rerun in this review.

The current [family splitter](../../scripts/family_split.py) clusters centered, RMS-normalized wall clouds with thresholded single-linkage Chamfer distance. That is a useful similarity audit, but it neither establishes authoritative ancestry nor guarantees that unrelated but similar parents remain separate. Its normalization does not remove arbitrary rotations. Prefer provenance-based groups, with geometric similarity as a supplementary check.

**Proposed evaluation**

1. Recover authoritative parent identities, and patient-level identity if multiple source anatomies come from one patient. Freeze a manifest linking each variant and every flow condition to the chosen independent group. Verify pairwise disjoint parent sets across training, validation and final testing.
2. Assign whole groups to partitions, optionally balancing predeclared anatomical location, topology and size categories. Fix preprocessing on training data and select hyperparameters on separate validation groups. Split at the highest ancestry level required by the deployment claim.
3. Report known-parent interpolation, new-parent prediction, and deliberately different morphology/flow/solver tests separately. Ordinary resemblance between independent patients is not automatically leakage. Do not choose a Chamfer threshold merely to maximize the performance drop.
4. To estimate sibling-exposure sensitivity, fix evaluation geometries and compare clean training with matched-budget training in which a declared portion of unrelated cases is replaced by their siblings. Never train on the evaluated geometry itself. Match training sample count, conditions, optimization budget and seeds; repeat across multiple held-out parents and training draws. This estimates the effect of that replacement policy, not a universal leakage constant.
5. Compare the existing model, geometry retrieval, and an established stronger geometry-aware baseline using identical labels and metrics. Include both velocity and WSS, aggregate first by parent, and derive uncertainty by resampling parents. Report counts of independent parents separately from morphs and mesh vertices. Additional seeds do not compensate for testing one anatomy.

This protocol is evaluation hygiene. A claim of a novel learning method or major scientific contribution still requires additional evidence beyond correcting the split.
