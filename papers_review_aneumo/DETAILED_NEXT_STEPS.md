# Detailed next steps for the Aneumo project

Prepared 28 September 2026. This is an experimental plan, not a record of completed repairs or new training. It follows [the paper assessment](ASSESSMENT_AND_NEXT_STEPS.md).

**Objective:** establish whether we can predict a specified wall-stress measurement on genuinely unseen anatomy, identify what limits accuracy, and then determine whether a new physics-informed method adds a capability beyond strong supervised models. A low error on a different paper's split is a reference point, not our acceptance criterion.

**The work has three stages:** reconstruct a trustworthy benchmark; diagnose data and representation using strong baselines; develop and validate a new contribution only if those experiments expose a worthwhile unresolved problem. Data-provenance work, numerical verification and model-adapter development can proceed in parallel. Claims of verified new-parent generalization must wait for trustworthy ancestry.

**1. Freeze the experimental contract and actual data inventory.**

Start with steady flow and known simulation boundary conditions. The first architecture comparison predicts velocity only. This makes it comparable with the strongest verified Aneumo papers and avoids confounding the comparison with our extra pressure/WSS tasks. WSS reference validation proceeds alongside it, rather than being forgotten until later. Specify the intended wall endpoint at the outset, before inspecting model errors: retain full-field WSS as a benchmark and predefine any additional regional measurement, such as sac-area mean WSS, once reliable region masks are available. Step 8 describes its final evaluation, not an opportunity to choose a favorable endpoint retrospectively.

Create a manifest with one row per geometry/flow sample: source release and archive hash; original parent ID and ancestry evidence; variant ID; mass-flow value and units; mesh, boundary and field paths; applicable material constants; target-generation version; geometry descriptors; and assigned parent partition. Keep similarity-derived groups separate from authoritative ancestry. Do not assume that consecutive numbering proves a parent relationship.

Partition parents into training, validation and reserved final test pools. All their variants and conditions inherit that parent role. Stratify whole parents using documented anatomical categories or predefined geometry descriptors where practical. Tokenizer training, pretrained weights, normalization, model selection and calibration must respect the declared information restrictions too. A model pretrained on a supposedly unseen parent or flow is not an uncontaminated holdout experiment.

Our current loader silently skips missing NPZs ([run_generalization.py](../scripts/run_generalization.py), lines 31–33), and checks only case-ID overlap. Change that behavior in the implementation phase: fail if a listed file is missing or duplicated, verify exact loaded counts and hashes, and check parent overlap. Save the loaded manifest inside each run. Dataset rebuilding must not overwrite active experiment manifests.

If authoritative ancestry is unavailable, continue unit checks, label checks and inexpensive model debugging. Label existing experiments geometry-cluster-held-out and report clustering sensitivity. An external dataset is a useful separate test but does not retrospectively verify Aneumo parent exclusivity.

Deliverable: a versioned inventory, explicit task/metric definitions, immutable parent partitions, and a loader that verifies the actual cohort.

**2. Repair and verify the numerical foundation.**

There are two different constants issues. Local code uses density 1060 kg/m³ and dynamic viscosity 0.0035 Pa·s; the [May paper](https://arxiv.org/html/2505.14717v1) states 1050 and 0.00345. Inspect the acquired release's solver settings before selecting values. These choices differ by only about 0.49% in kinematic viscosity, so they do not explain errors near 100% on their own.

The separate mass-flow-as-viscosity bug is dimensionally wrong: [train_gen.py](../src/train_gen.py), lines 25–46, uses m/rho for kinematic viscosity and Re*m/(rho*U) for length. Mass flow has units kg/s, whereas viscosity has units Pa·s. Correcting this requires explicit variable meanings, not substituting a convenient number. Verify pressure is treated consistently as pressure in Pa or kinematic pressure in m²/s².

Use meaningful small checks: integrate normal inlet velocity over mesh area to reproduce prescribed mass flow; derive inlet diameter from geometry and verify it stays fixed across flows; check derivative scaling under changes of units; recover analytic velocity gradients and known PDE residuals; verify rotation transforms geometry, normals and vectors consistently. Compare residuals across resolutions before treating a large point-cloud residual as a defect in the source CFD.

For WSS, compare our reconstructed traction with native solver wall stress and a refinement check on several unrelated development anatomies. An illustrative panel is 6–10 anatomies; this is a feasibility target, not a sufficient final validation population. Include different curvatures, branching and near-wall sampling. Study sensitivity to neighborhood size and wall normals. If native fields or refinements cannot be obtained, report that reference limitation explicitly.

Deliverable: constants provenance, verified residual/gradient operations, and an estimate of numerical uncertainty in the wall measurements. Do not claim a small model improvement when it is comparable with unresolved reference uncertainty.

**3. Establish fitting and evaluation correctness on a small development cohort.**

Use approximately 4–6 independently identified development parents if available. Fit one case, then several different anatomies. Evaluate the full small training cohort rather than the first six samples. Disable coordinate jitter initially; separate it from exact rigid rotations. Verify the supplied features and subsampling settings actually affect the executed path.

Select checkpoints on validation parents. Save both the selected checkpoint and the final checkpoint, full configuration, seed, data/manifest hashes and predictions. Confirm that reloading a checkpoint reproduces its reported metrics. Keep the reserved final test pool out of these debugging loops.

If a model cannot fit this small cohort, inspect scaling, losses, point sampling, field alignment, architecture capacity and optimization. Poor fitting is not evidence that unseen-parent prediction is fundamentally impossible. Close training fit, however, is only a prerequisite, not generalization evidence.

Deliverable: one reproducible small-cohort run with unambiguous data, full training/validation metrics, and saved predictions.

**4. Run the minimum informative supervised comparison.**

Begin at one fixed flow. A 1 g/s experiment can align the task with the symmetry paper, while retaining our separately documented parent split. It cannot also be the model used to claim later extrapolation to an unseen 1 g/s condition.

| Arm | Configuration | What the comparison identifies |
|---|---|---|
| R | Geometry retrieval plus interpolation/scaling | How much simple reuse of training anatomy explains |
| A | Current Transolver representation, repaired evaluation | A reproducible reference |
| B | Same Transolver with explicit boundary/geometric information | Benefit of additional information/representation |
| C | B plus consistent rotation-only augmentation | Benefit of learning rotation robustness |
| D | AB-GATr with the same raw geometry/boundary information as B/C | Benefit of this stronger architectural package |

Boundary/geometric information should include inlet/outlet/wall roles, inlet position/direction and prescribed flow, surface normals, and distances to wall/inlet/outlets where computable. Preserve physical scale. Encode any variable outlet conditions explicitly; fixed conditions should still be documented. Do not feed interior or outlet ground-truth velocities to a geometry-only predictor. Known measured flow is a separately labeled input resource.

Match cases, allowed input information, evaluation locations, flow conditions, physical resolution and tuning/compute allowances. Architecture-specific encodings are legitimate but must be documented. If AB-GATr wins, that alone does not isolate equivariance from every other architectural difference; add its non-equivariant counterpart if that causal claim becomes important.

Use one-seed smoke runs only to validate adapters, then three optimization seeds for the actual pilot comparison if feasible. A small illustrative pilot has 24 training and 8 validation parents, several predetermined variants each; reserve final-test parents separately before selection. These counts are starting scales, not a power calculation. Multiple seeds cannot replace multiple independent anatomies.

AB-GATr is a practical first candidate: the [symmetry paper](https://arxiv.org/html/2605.18816v1) reports 10.9% velocity error and 51 H100-hours, versus LaB-GATr's 10.4% and 226 hours. Its model code exists, but an audited data adapter is required. A properly geometry-conditioned DeepONet should also be included before making a claim that PIDON improves on DeepONet; our scalar-condition-only baseline is insufficient.

Deliverable: paired per-parent validation results and learning curves that separate missing information, rotation robustness and architecture. Do not tune against the reserved final test.

**5. Test whether data diversity is the bottleneck.**

After selecting a stable supervised model, hold the number of training geometries and flow cases constant. For example, compare 24 parents × 4 variants with 8 parents × 12 variants: 96 geometries in either arm. Use the same validation parents, point resolution and training allowance. Repeat the eight-parent subset choice; one favorable or unfavorable anatomical subset cannot establish a diversity effect. Record subset seeds separately from optimization seeds.

This equalizes case count, not necessarily CFD generation cost or runtime; report actual costs as well. Use a separate learning curve that increases independent parent count to quantify the benefit of buying more data overall.

If more parents consistently help, prioritize wider anatomical coverage over additional siblings. If neither arm transfers despite good training fit, inspect morphology coverage and input sufficiency across multiple strong baselines. If training fit deteriorates as diversity rises, fitting/optimization remains part of the problem.

Deliverable: evidence about what additional data to acquire, rather than an assumption that all extra samples are equally useful.

**6. Separate the kinds of generalization.**

The parent partition stays fixed; the following evaluations answer different questions.

| Evaluation | Allowed overlap or shift | What it establishes |
|---|---|---|
| Known-parent interpolation | Withheld variants/conditions from training parents | Performance within familiar anatomy; report separately |
| New-parent prediction | No descendant of the scored parent used for fitting, selection or pretraining | Transfer to unseen source anatomy |
| Flow interpolation | Rates inside the trained numerical range but omitted from training | Dependence on unseen intermediate flow conditions |
| Flow extrapolation | Rates outside the trained range | Transfer to more extreme boundary conditions |
| Rotation robustness | Prespecified rotations of the same cases | Consistency under coordinate-frame changes |
| Morphology shift | Prespecified anatomical categories/ranges absent from training | Transfer under a defined shape-distribution change |
| Context-assisted completion | An earlier solution or specified measurements supplied at inference | Benefit from additional flow information |

For the eight-rate dataset, a separate illustrative flow experiment trains at 1.5, 2.5 and 3.5 g/s; reserves 2 and 3 g/s for interpolation; and reserves 1, 3.75 and 4 g/s for extrapolation. Retrain without those held-out rates in pretraining. The inpainting paper's four training rates, 2/2.5/3/3.5, leave no withheld interior rate and therefore cannot test this particular interpolation question.

Report flow results separately on familiar and new parents. The rule keeping entire parents out of training applies to the new-parent claim; a separately labeled known-parent diagnostic may intentionally share ancestry. Validation on held-out rates supports selection for rate transfer, whereas a stricter zero-exposure test also withholds those rates from validation; declare which experiment is being performed.

Define morphology shift using anatomy or geometry descriptors before inspecting model errors. Keep all descendants of an excluded parent out of training, even if some variants look ordinary. Rotation replicas are repeated measurements of the same parent, not additional independent cases. Context experiments must specify exactly which velocity observations are supplied, their noise, and the cost of obtaining them; score the unknown region separately.

Deliverable: a generalization matrix, not a single number that mixes new anatomy, new flow and extra information.

**7. Add WSS and physics in controlled steps.**

Once references and velocity baselines work, give the compared models the same expanded targets. Compare direct WSS prediction, stress reconstructed from predicted velocity, and a consistency-constrained combination. For a Newtonian fluid, the wall-shear vector is the tangential part of viscous traction: mu times (I − nnᵀ)(grad(u) + grad(u)ᵀ)n. This links the wall measurement to velocity derivatives.

Use a validated mesh/discrete gradient for mesh-based outputs. For a continuous query decoder, differentiate query coordinates while holding the geometry representation fixed; moving geometry input points is not the same operation as differentiating the flow field on a fixed domain. Near-wall resolution and derivative consistency require explicit verification.

Compare the strongest supervised setup with corrected physics enabled, under the same data, boundary information and training budget. The current interior PDE residual excludes much of the near-wall region by default and does not constrain the separate WSS head directly; document any new boundary or stress-consistency terms. A general schematic loss is data fit plus boundary penalties plus PDE residuals plus, optionally, stress consistency. Every added term needs an isolated ablation.

A physics-informed DeepONet is a candidate here: geometry/boundary branch, coordinate trunk, and verified equation/boundary losses. It is not automatically preferable to an equivariant supervised network. Its value would be better wall measurements, improved transfer, or reduced independent training-data requirements at a worthwhile total cost.

Deliverable: paired evidence that physics improves the intended output. Lower residuals without improved field or wall measurements do not demonstrate the desired benefit.

**8. Define success and decide the research contribution.**

Predeclare one primary wall endpoint, such as area-mean WSS over a reviewed sac mask. Add area-weighted wall-field error, velocity error, absolute errors in physical units, and a tail statistic across parents. A low-shear-area endpoint requires a predefined threshold or threshold sweep, with no claim that it is a clinical decision threshold. WSS terciles are not anatomical sac masks. Preserve the paper-compatible metric as a secondary comparison.

Aggregate variants/flows within parents and report parent-level results and paired uncertainty. Report optimization-seed variability separately. Set the minimum practically meaningful improvement using the chosen endpoint and numerical-reference uncertainty before final evaluation. A population-wide claim needs enough test parents to estimate that improvement; choose the final cohort size from development variability and the desired precision, not an arbitrary universal count.

| Observed outcome | Next decision |
|---|---|
| Poor full-training fit | Repair fitting, implementation or label problems before interpreting transfer |
| Boundary enrichment helps | Retain it as required input/representation; it is not by itself novel |
| A strong architecture helps | Adopt it as the baseline; isolate components only for specific causal claims |
| More independent parents help most | Spend acquisition effort on parent diversity |
| Velocity improves but WSS does not | Revisit near-wall gradients, wall labels and endpoint sensitivity |
| Physics improves only residuals | Do not claim predictive or WSS benefit |
| A benefit depends on one parent/seed | Treat it as inconclusive; assess population and optimization variation |
| Better WSS or reliable error control persists across new parents at acceptable cost | Evaluate a distinct methodological contribution against broader prior art |

The ambitious candidate is a demonstrated capability such as trustworthy wall-measurement prediction, error estimation or economical correction on unseen anatomy. It remains a hypothesis. Benchmark it against strong geometric models, conventional error/correction approaches and appropriate CFD alternatives. Generic geometry conditioning, equivariance and physics-informed aneurysm prediction already have precedents; combining them or being first on a dataset is insufficient novelty.

**Immediate implementation order:** inventory and ancestry evidence; units/constants and exact-cohort loading; full-cohort metrics and validation-selected checkpoints; small-cohort supervised adapters; then the matched pilot. WSS reference work can run alongside the velocity pilot. Broader data acquisition and large training sweeps follow the evidence from those stages.
