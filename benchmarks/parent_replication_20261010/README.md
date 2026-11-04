# Parent-held-out development replication — 10 October 2026

The October 8 normalization comparison did not improve the corrected AB-GATr
baseline. This experiment keeps global target scaling, nearest eligible pooling
neighbors, geometry-based evaluation anchors, and the existing supervised
velocity recipe. It tests whether its transfer gap persists across development
parents and whether distributing the same number of training geometries across
more parents helps. It is not an independent final-test result or a new method.

## Frozen experiment

| Stage | Runs | Training data per run | Updates per run |
|---|---:|---|---:|
| Full-data fold baseline | 4 | 18 parents × 3 variants | 6,750 |
| Wide diversity | 12 | 18 parents × 1 variant | 2,250 |
| Narrow diversity | 12 | 6 parents × 3 variants | 2,250 |

Total: **28 runs, 81,000 training updates**, plus 28 discarded preflight updates.
Every run gets 125 passes through its training geometries, seed 1234,
learning rate 0.0003, 4,096 supervised interior queries per update, and evaluation
every 450 updates. There is no learning-rate screen, automatic extension, retry,
or further seed confirmation. Equal passes do not mean equal total compute for
the full 54-geometry versus 18-geometry comparison. Wide versus narrow matches both counts
and update budget.

The original 24 development parents form four predetermined folds of 18 train
and six validation parents. Fold 0 retains the original split. Each development
parent is held out once. The original six final-test parents remain reserved:
**100, 102, 128, 150, 279, 477**. All variants and flow conditions inherit their
parent's partition. Selection uses identities, not solution fields or errors.

Within each fold, the three narrow subsets partition all 18 training parents;
the wide subsets rotate through all three variants of every parent. Across
draws, every one of the fold's 54 training geometries occurs exactly once in
each arm. Each subset fits normalization using only its own training fields.
Consequently the contrast includes changes to coordinate scale, velocity scale
and physical pooling radius. These are recorded; this is a complete-pipeline
data-regime comparison, not a pure fixed-representation causal intervention.

## Measurement and safeguards

**Final-checkpoint velocity relative-L2 is primary.** Validation-selected error
is secondary. First average three variants per held-out parent; for diversity,
then average the three subset draws within that parent; finally average all 24
parents equally. Report all 12 draw-pair contrasts and all four fold means.
Overlapping folds/draws and one shared optimization seed are not independent
replicates. These previously used development parents are not newly untouched
external data.

The prespecified promising-coverage criterion requires all of: at least 10%
relative mean-error reduction, at least 16/24 favorable parent means, and at
least 3/4 favorable fold means. It only motivates a separately declared
confirmation; no extra training is launched automatically. Poor training fit
limits a negative result's interpretation and does not disprove the usefulness
of additional anatomical coverage.

Every child checks geometry-selector success on every TRAIN/VAL case under
that child's fitted normalizer, full-cloud memory on the largest eligible
inputs, and a discarded training update. Failure halts the queue without
replacing a case or silently changing the experiment. Hashes bind source,
original ancestry/cohort, prepared manifests, resolved configurations, worker
proofs and completed artifacts. Upstream revisions and runtime versions are
checked. Training weights always start fresh.

Final-checkpoint diagnostics reload the saved model and reproduce each case's
recorded score. They save velocity predictions, speed/direction errors,
near-wall-distance quantile summaries and basic geometry/inlet descriptors.
Quantiles use nearest wall vertices; speed/direction thresholds are recalculated
within each regional bin. These point-weighted diagnostics are not WSS labels,
continuous-surface distances or anatomical jet segmentations.

## Separate same-weight audit

`evaluate_anchor_policies.py` compares index and geometry-FPS evaluation using
identical saved best/last weights for seeds 2345/3456/4567. It verifies original
scores, fixed inputs/normalization, source lineage, and unchanged weights.
Relocation may change absolute data paths while preserving manifest bytes and
sample identities. It does not recover alternative checkpoint selection.

At implementation time, the previous server refused SSH and the new server had
an empty workspace. The necessary historical nearest/FPS checkpoints were not
in local backups. This audit is implemented and tested but remains unexecuted
until those exact checkpoint bytes are recovered. New-fold training is an
independent experiment and does not substitute for this audit.

## Run and backup locations

Server: user-provided SSH `root@81.27.69.179`, port 33711.
Checkout: `/workspace/aneumo-wss_replication_20261010`.
Queue: `runs/parent_replication_20261010` within that checkout.
Manifest plan: `benchmarks/parent_replication_manifests_20261010/replication_plan.json`.
Progress: queue `status.json`, then `fold0_baseline/progress.jsonl` and `log.csv`.
Completed comparison: queue `summary.json` and `summary.md`.

`backup_remote.py` runs on the workstation, polls every five minutes for at most
36 hours, and copies each completed run's actual best/last checkpoints and
diagnostic artifacts. It verifies every copied file against the completion
inventory. Local destination: `runs/parent_replication_20261010/remote_snapshot`.
The workstation must remain running and connected for these backups to occur;
remote training continues independently of that connection.

WSS reference validation and any new architecture/physics intervention remain
subsequent research tasks, guided by these results rather than launched here.
