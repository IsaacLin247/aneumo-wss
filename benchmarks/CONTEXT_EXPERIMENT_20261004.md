# Controlled context experiment and ancestry expansion

**Completed:** all 15 training runs and the automatic analysis finished on
October 4. [Results and interpretation](CONTEXT_RESULTS_20261004.md) supersede
the timestamped launch/progress observations below.

This implements the sequence in `PILOT_RESULTS_20261004.md`. The scientific
question is whether Transolver's poor validation behavior partly arises from
changing the coordinate reference or input point population between training
and evaluation. It does not establish a new method or a SOTA result.

## Frozen comparison

`CONTEXT_PROTOCOL_20261004.json` specifies all 15 runs before their results:

| Arm | Interior points seen by model | Coordinate center during training |
| --- | --- | --- |
| sampled_sampled | 4,096 sampled points | Those sampled points' centroid |
| sampled_fixed | 4,096 sampled points | Full geometry's centroid |
| full_sampled | All 30,000 points | The 4,096 supervised points' centroid |
| full_fixed | All 30,000 points | Full geometry's centroid |
| abgatr_reference | 4,096 sampled points | Those sampled points' centroid |

All arms retain every wall point. All supervise the same 4,096 interior indices
in the same order at every update for a given seed. Only the input population and
coordinate center vary within the four boundary-Transolver arms. Geometry-cache
features match uncached inputs exactly; centering remains dynamic where specified.
The full-input/sample-center arm deliberately crosses the factors rather than
implicitly changing both together.

The seeds are 1234, 2345 and 3456. Each run has 2,000 optimizer updates and
validation every 200 updates. Initialization remains eligible for checkpoint
selection, but it is labeled explicitly. Every run also reports final-update
train/validation errors. All validation uses the original full clouds and their
full-interior centroid. Normalization uses only training data. There is no final
test evaluation in this diagnostic. Equal updates do not imply equal compute;
the AB-GATr learning rate remains its previous setting.

The GPU preflight succeeded on 44,800 training input nodes, including a backward
pass and a discarded AdamW step, while supervising only 4,096 interior points.
Peak allocated memory was 3.456 GB on the RTX 4090. This is a preflight measurement,
not a complete-run timing or peak-memory claim.

## Execution and checks

New remote checkout: `/workspace/aneumo-wss_context_20261004`.
The previous checkout and completed runs are preserved. The new checkout uses
the existing pinned AB-GATr environment and the unchanged historical working set.

The queue runner is `scripts/run_context_queue.py`. It freezes source/config
hashes, the entire pilot manifest, the protocol, and resolved job configurations.
It checks these before and after each child, verifies checkpoints and completion
metadata, and requires equal ordered supervision digests across arms for each
seed. Failures stop the remaining queue rather than silently changing settings.

Queue output: `runs/context_factorial_20261004/` in the new remote checkout.
The persistent tmux session `aneumo_context_20261004` started on October 4 at
19:48:51 UTC (14:48:51 Chicago). Its launcher runs the analysis automatically
after the full queue succeeds. The control completed at 19:52:25 UTC and the
fixed-center/sampled-input arm then started. These are timestamped progress
observations, not a claim that all 15 runs have finished.
The completed control is backed up locally under
`runs/context_factorial_20261004_local/seed1234_sampled_sampled/`. Its best/last
checkpoint hashes verify; every final model tensor and every logged loss,
learning rate and validation score match the original boundary-Transolver run
exactly. See `runs/context_factorial_20261004_local/control_parity.json`.
It again selects initialization (92.03% validation error); final-update error
is 101.54% validation and 30.23% training. This establishes a faithful control,
not a performance gain from the new options.
`status.json` has a 15-second heartbeat; each child writes `progress.jsonl` every
50 updates and `log.csv` at validation. Check these and the process state when
interpreting momentary GPU utilization. Data preparation and evaluation may
still cause idle intervals.

After all 15 runs, `scripts/analyze_context_queue.py` compares all preregistered
arms, including paired factorial contrasts. It reloads hash-verified final
checkpoints and scores identical query points under all four input/center
combinations on the 16 historical training geometries. The query selection is
fixed independently of model error. This separates coordinate effects from
input-context effects at fixed weights. Seed repeats measure optimization
variability, not variation across independent parents.

## Recovered ancestry and next benchmark

The preserved author's `Connection.csv` maps all 10,660 variants to 427 base
anatomies. Existing cases 1–16 map to parent 1, and cases 17–40 to parent 2.
Recovered ancestry now appears in the new diagnostic manifests; the old run
artifacts retain their original provenance. These are base-anatomy IDs, without
independent verification of unique patient identity.

See `ancestry_recovery_20261004/ANCESTRY_RECOVERY.md` for pinned source URLs,
hashes, and acquisition evidence. A separate selection fixes 30 new parents,
three variants each, at mass flow 0.001. Parent selection excludes parents 1 and
2 and uses seed 20261004. A separate seed 20261005 fixes 18 training, 6 validation
and 6 final-test parents in `parent_split_18_6_6.json`. All sibling variants and
any subsequently added flow conditions inherit their parent's partition.

Acquisition and preprocessing completed without substitutions: 540 raw/mesh
files verified, 90 prepared samples. The new working set is
`data/ancestry30_20261004/working_set/`. Its ready-to-load manifest is
`benchmarks/ancestry30_parent_exclusive_20261004.json`, with 54 training, 18
validation and 18 test geometries. Inventory SHA-256:
`394f1f450aa9a59b60f0bd2702a13862cae3b73541515b980e6c70a547e8a401`.
This certifies dataset/split preparation; GPU memory and training on the new
cohort remain subsequent checks. Native inlet polygon area supplies inlet
diameter, rather than a convex-hull approximation.

This is an unstratified parent split; the recovered morphometric table does not
provide anatomical-location categories. The six test parents must remain unused
for model selection. Thirty parents and one flow condition are a development
benchmark, not a justified final sample size or a deliberate morphology-shift
test. Data preparation must verify every selected case and fail on missing or
corrupted files; cases cannot be replaced based on model results.

Raw velocities are released CFD fields. The shared working-set schema also
stores reconstructed WSS, calculated from full-resolution velocities and normals
from native wall polygons. Those WSS values remain derived and unvalidated on
this new cohort. The immediate task and selection metric are velocity only.

Only after the controlled comparison is complete should its selected correction
be evaluated on the new parent-exclusive training/validation benchmark against
the unchanged control and AB-GATr. Native WSS labels, units and mesh convergence
remain separate requirements before a WSS contribution can be claimed.

## Spatial failure evidence

The saved, selected AB-GATr checkpoint was analyzed on the historical validation
cohort; see `SPATIAL_DIAGNOSTICS_20261004.md`. Nearest-wall relative L2 of 108.4%
corresponds to 0.0119 m/s vector RMSE and only 0.69% of total squared velocity
error. The farthest two distance quantiles contribute 64.9%. In the fastest 10%
of reference points, mean predicted speed is about 56% too low. Thus bulk/jet
speed attenuation should be examined alongside direction error; the current
relative near-wall metric alone does not justify adding a near-wall loss.
These are diagnostics of one inspected validation parent, not new-parent results
or evidence of WSS accuracy.
