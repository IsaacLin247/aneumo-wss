# Proposed next experiment after the completed context study

This is a recommendation, not a newly launched training queue or an already
frozen protocol. The completed 15-run experiment remains unchanged.

The immediate question is whether credible velocity prediction on unseen base
anatomies is achievable with the available data and well-trained supervised
baselines. The context correction improved training fit and prediction stability,
but failed the prespecified consistent-validation-improvement requirement.
Training on one parent does not establish a model's generalization limit.

## 1. Short data and fitting check

Use training parents only for debugging. Trace representative exact-zero
velocities to original CFD arrays and boundary geometry; check coordinate/field
alignment, prescribed inlet information and units. The old spatial diagnosis
found zero velocities that do not coincide with sampled wall vertices, but this
does not by itself establish invalid labels. Do not remove zeros automatically.

Demonstrate substantial overfitting of one training geometry for both model
families, evaluated on the same full point cloud. If either cannot fit it under
a bounded optimization screen, inspect normalization, learning rate, adapter
inputs and capacity before interpreting its held-out-parent error.

The AB-GATr adapter is the actual upstream model with local inputs; it is not
the paper's full experiment. Record its differences in features, anchors,
resolution and optimization. Freeze the acquired source version and verify
fluid settings before physics or WSS claims.

## 2. Establish the multi-parent velocity baseline

Keep the prepared parent partition unchanged: 18 training, 6 validation and
6 final-test parents, three variants per parent. The corresponding geometry
counts are 54, 18 and 18. Reserve final-test evaluation until all method,
hyperparameter and endpoint choices are frozen. Do not change the split after
seeing errors, or describe base-anatomy IDs as independently verified patients.

Start with original boundary Transolver, full-input/fixed-centroid Transolver
as an experimental ablation, and AB-GATr. Include zero and training-only
geometry retrieval references. Keep the same mass flow, allowed physical inputs,
evaluation clouds and parent-macro relative velocity L2 selection metric.

Check the new clouds' GPU memory first. A proposed main budget is 6,750 updates:
the old 2,000 / 16 = 125 visits per geometry becomes 6,750 / 54 = 125. This
matches approximate sample exposure, not compute or convergence. Report wall
time, optimizer updates, visits, and complete train/validation curves; do not
claim that different architectures received equal compute. Retain intermediate
checkpoints to expose convergence behavior rather than relying on one endpoint.

Allow a small, prespecified learning-rate screen per model family on one seed.
Choose it using training/validation parents only, then freeze configurations and
confirm with three optimization seeds. Give the two Transolver input settings
an explicit, comparable tuning allowance; neither should receive unreported
extra tuning. The precise rates, screening budget, confirmation seeds and any
bounded extension rule must be recorded before launching the new queue.

Track parent-macro and per-parent velocity errors, absolute vector RMSE,
fast-flow speed bias, direction error with a declared low-speed exclusion, and
worst-parent performance. Average siblings within each parent first. Pointwise
scores remain point-weighted unless verified mesh quadrature is introduced.

## 3. Test independent-parent diversity explicitly

Compare 18 training parents x 1 variant with 6 training parents x 3 variants.
Both arms contain 18 geometries. Use the same six validation parents, model,
point budget, optimization budget and evaluation throughout. Predetermine and
repeat parent/variant subset selections; distinguish subset randomness from
optimization-seed randomness. The existing acquired cohort supports this
comparison without further downloads.

Then compare with all 18 training parents x 3 variants. This last increase
changes sample count and must be reported separately. Moving from the old
two-parent cohort to the new cohort alone cannot prove a diversity effect,
because the validation anatomies also change.

## 4. Decide from the observed failure

| Outcome | Next action |
| --- | --- |
| Single-geometry fitting fails | Debug optimization, implementation or input/label semantics. |
| Full training fit stays poor but improves with updates | Use the prespecified bounded optimization extension. |
| Training fit is good but multiple validation parents remain poor | Investigate parent coverage and representation; use the controlled diversity comparison. |
| Diverse parents consistently help at fixed geometry count | Prioritize additional independent anatomies in data acquisition. |
| Fast-flow attenuation persists across multiple validation parents | Test inlet-speed normalization or a training-only calibration baseline as isolated interventions, then consider verified flux constraints. |
| Full input improves stability without reliable validation benefit | Retain the diagnosis; do not present it as a predictive-method advance. |

The old jet finding is from one validation parent. It motivates a check on the
new cohort, not an assumed universal failure. Standard normalization, loss
weighting, equivariance and conservation penalties are not novel contributions
by themselves. Any method claim needs a separate current-literature comparison,
including stronger contemporary operator baselines.

## 5. Development gate and WSS boundary

A proposed practical gate for a future intervention is at least 10% relative
reduction in parent-macro validation error against the strongest adequately
trained baseline, improvement in at least four of six validation parents, and
a favorable paired direction across all three confirmation seeds. This is a
proposed development threshold, not statistical proof or a clinical criterion.
Freeze it before evaluating that intervention and inspect degradation on the
remaining parents. Six validation and six test parents give limited precision.

Keep the immediate prediction task velocity-only. Before a WSS claim, obtain
native or independently validated wall-traction references, verify units and
gradient/mesh sensitivity, and define the wall endpoint. The stored WSS remains
a reconstruction from velocity; low bulk-velocity error would not validate it.

The current work supports careful benchmark development and a negative result
for the simple context-fix hypothesis. A substantial methodological contribution
would require reproducible unseen-parent accuracy or data-efficiency gains,
validated physical outputs, strong baselines and broader transfer evidence.

## Supporting records

- [Completed experiment](CONTEXT_RESULTS_20261004.md).
- [Spatial diagnosis and its limitations](SPATIAL_DIAGNOSTICS_20261004.md).
- [Frozen 30-parent manifest](ancestry30_parent_exclusive_20261004.json).
- The current [AB-GATr/equivariance paper](https://arxiv.org/html/2605.18816v2)
  uses 8,495 Aneumo training geometries and reports different per-architecture
  training budgets. Those results cannot establish what our smaller,
  ancestry-exclusive setup should achieve. Its split wording does not alone
  establish either parent overlap or parent disjointness.
- [Official Transolver implementation and successors](https://github.com/thuml/Transolver)
  provide additional baselines to audit before claiming an operator advance.
