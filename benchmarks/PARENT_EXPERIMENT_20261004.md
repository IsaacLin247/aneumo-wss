# Parent-exclusive velocity experiment

This execution record follows the completed context experiment and the
[recommended next steps](NEXT_STEPS_AFTER_CONTEXT_20261004.md). The experiment
is authorized. The corrected dataset and its audit are complete. All three GPU
memory checks passed. Both Transolver fitting checks passed, and AB-GATr passed
a separately declared alternate-rate fitting check after its first failure.
The main queue then completed retrieval and its first neural child, but halted
on a configuration-default mismatch in the queue's completion check. An explicit
October 5 continuation preserves those artifacts and resumes the remaining
20 neural jobs with the scientific protocol unchanged. See the continuation
record below for current status; earlier failures remain preserved.

## Data correction before training

Checks on training geometries traced the released NPY point fields directly to
the original native `internal.vtu`. The exports contain vertices that are not
incident to a volume cell. These vertices have zero velocity in the source
export; this is not an accidental permutation introduced by our NPY sampling.
Treating them as ordinary volume targets changes both supervision and scores.
The size of the effect on prediction remains unmeasured.

The correction was fixed using training cases: retain exactly the vertices
incident to at least one three-dimensional volume cell. It does not threshold
velocity or remove valid no-slip boundary vertices. Apply this geometry-only
rule consistently to all selected cases, with exact source row alignment,
connectivity provenance and original point indices preserved. Build a separate
`working_set_active_mesh` dataset. Preserve the original dataset and all earlier
results. Removing unused vertices does not establish CFD convergence, correct
interpolation, volume-weighted quadrature or validated WSS.

The original 30 selected parent IDs, their three variants and the frozen 18/6/6
parent roles stay fixed. The source is the pinned Aneumo release and recovered
author ancestry mapping. Base-anatomy IDs are not independently verified patient
IDs. Test targets necessarily pass through deterministic dataset construction
and integrity checks; no test prediction, error analysis or model selection is
permitted during this development experiment.

Inlet flux checks support density 1050 kg/m³. Existing local inputs use a legacy
Reynolds-number convention with density 1060 kg/m³ and viscosity 0.0035 Pa·s.
That convention is retained and labeled for this velocity-only comparison;
it must not be represented as verified simulation physics. Physics losses are
disabled. Stored WSS remains a derived, independently unvalidated field and is
not a prediction endpoint in this experiment.

## Frozen comparison

All arms use the same 54 training and 18 validation geometries, one mass flow
(0.001 kg/s), 4096 supervised interior points per update, training-fitted global
velocity normalization, and no augmentation or physics loss. Parent-macro
relative velocity L2 selects checkpoints and learning rates. Initialization is
eligible and must be explicitly reported if selected.

| Arm | Input context / centroid | Screening learning rates |
|---|---|---|
| Boundary Transolver control | Sampled / sampled | 0.0003, 0.001 |
| Boundary Transolver context ablation | Full / fixed | 0.0003, 0.001 |
| Pinned upstream AB-GATr with local adapter | Sampled / sampled | 0.0001, 0.0003 |

1. Require a passing source/domain audit on the corrected dataset.
2. Check each architecture/setting on the largest relevant new-cohort GPU inputs.
3. Fit one training geometry chosen in advance by median training wall-point
   count. Each arm gets 1000 updates. Require relative L2 at most 25% and at least
   50% reduction from initialization. These diagnostic weights are discarded
   for benchmark initialization. Failure stops the stage for diagnosis.
4. Screen both rates for every arm at 6750 updates, seed 1234. Choose separately
   by validation parent-macro error; exact ties favor the smaller learning rate.
5. Confirm each selected rate with fresh seeds 2345, 3456 and 4567, 6750 updates
   each. Do not extend budgets automatically after inspecting results.
6. Compare 18 parents × one variant against six parents × three variants using
   AB-GATr, its selected learning rate, 2250 updates and fixed optimization seed
   2345. Run three predetermined data-subset replicates; these are distinct from
   optimization-seed repeats. All arms share the same validation parents.
7. Include the training-only geometry-retrieval reference. Summarize all screens,
   confirmations and diversity runs, including selected and last checkpoints.

The main queue contains 21 neural runs and one retrieval run, totaling 114,750
optimizer updates. The 6750/54 and 2250/18 budgets both correspond to 125 nominal
visits per training geometry. This does not equalize compute or prove convergence.
Historical timing suggests roughly 12–15 GPU hours; this remains an estimate
until measured on the larger corrected inputs.

## Reporting and interpretation

Report every validation parent, parent-macro error, equal-geometry mean error,
absolute vector RMSE, worst-parent performance and optimization cost. Selected
checkpoint diagnostics include a fastest-10%-of-reference-speed proxy and
direction error with explicit low-speed exclusions. The proxy is not an
anatomically segmented jet. All current point errors are point-weighted, not
volume-weighted. Sibling results are averaged within parent before parent-level
comparisons; seeds do not create additional independent anatomies.

The six final-test parents stay reserved until choices are frozen. Six validation
parents limit precision, and the fixed flow does not demonstrate flow-condition
generalization. Neither the data correction nor this baseline comparison alone
constitutes a novel predictive method or a state-of-the-art result.

## Execution and monitoring

`scripts/run_parent_stage.py` executes the memory checks and fitting gates before
calling `scripts/run_parent_queue.py`, then `scripts/analyze_parent_queue.py`.
It writes `stage_status.json` and per-child logs. A clean subprocess exit with a
failed fitting score still stops execution. The queue verifies data, source,
configuration, checkpoint and ordered-supervision hashes before and after
children. Existing output directories cannot be reused.

The original uncorrected-stage records remain under `parent_stage_20261004/`.
Corrected manifests and the execution protocol are stored separately under
`parent_active_mesh_20261004/`. The execution records below distinguish the
original halted pipeline from the explicitly amended fitting attempt.

### Completed data and initial fitting checks

The source exports contain 17,503,563 vertices across the 90 selected meshes.
The geometry-only policy retains 16,394,984 and excludes 1,108,579 unused vertices
(6.33%). These are geometry inventory counts, not held-out performance statistics.
All source XYZ/pressure/velocity rows align exactly before sampling. All 540
reacquired raw/boundary source files have the same SHA256, CRC and size as their
local originals. The corrected working set and six diversity subsets have been
copied locally and their frozen inventories verified.

The new manifest SHA256 is
`97cc32aacf7e57804d711ba5a02cdcfa61a12b9e1aabd855c91567158594de6d`;
the inventory SHA256 is
`41a149877abb6bafed70cb2cb80bc51629d7fc11bffa34551a352e21765b8de9`.
The [training audit](parent_active_mesh_20261004/data_audit.md) passes source
consistency and active-domain membership. Every original parent/case/partition
and diversity-subset assignment is unchanged.

An [independent verification](parent_active_mesh_20261004/INDEPENDENT_DATA_VERIFICATION_20261005.md)
recomputed all 90 masks directly from native connectivity with target fields
disabled, verified the local backup, and confirmed that all three fitting arms
loaded the same corrected file. It passed every check without reading held-out
target arrays.

| Arm | Best full-cloud training-fit error | Last error | Gate | Peak GPU memory in cohort preflight |
|---|---:|---:|---|---:|
| Transolver control | 14.82% | 17.00% | Pass | 1.58 GB |
| Transolver full/fixed | 4.30% | 4.30% | Pass | 3.53 GB |
| AB-GATr, learning rate 0.0001 | 43.70% | 43.87% | Fail | 18.71 GB |
| AB-GATr, declared additional fit at 0.0003 | 23.91% | 23.91% | Pass | Same unchanged model preflight |

These fitting errors are from **one training geometry**, case 4698 / parent 258,
using 1000 updates. They are neither validation nor new-parent prediction scores.
The gate requires error at most 25% and at least a 50% reduction from initialization.
The first AB-GATr attempt passed the reduction requirement but missed the absolute fitting threshold.
Its training loss also remained high, so the observed failure is consistent with
underoptimization; it does not establish an implementation defect or an
architectural accuracy limit.

The [diagnostic amendment](parent_active_mesh_20261004/fit_recovery_20261005.json)
permits exactly one fresh AB-GATr fitting attempt at learning rate 0.0003, which
was already a candidate in the main learning-rate screen. It keeps the geometry,
seed, 1000-update budget and acceptance thresholds fixed. It uses no validation
or test error and does not initialize benchmark weights. If it fails, the main
queue remains stopped; if it passes, the unchanged main protocol can proceed
using a new gate bundle and output directory. Both fitting attempts must be
reported. This diagnostic was specified after the first failure and is not
presented as part of the original preregistered fitting attempt.

The [AB-GATr contract review](parent_active_mesh_20261004/abgatr_contract_review_20261005.md)
found no output-index, velocity-unit, or supervision-index error in the inspected
paths. It did identify an order-sensitive pooling interaction between our
coordinate scale and anchor policy and the upstream capped radius graph.
Its effect on predictions has not been measured. The current adapter differs
from the published training recipe and must not be presented as an exact paper
reproduction. The model implementation remains frozen for this comparison.

### Original pipeline: halted at the first AB-GATr fitting gate

- Host: the user-provided SSH server, port 19758; RTX 4090.
- Isolated checkout: `/workspace/aneumo-wss_parent_20261004`.
- Original tmux session: `aneumo_parent_20261004` (exited after the failed gate).
- Preparation status: `runs/parent_preparation_20261004/preparation_status.json`.
- GPU stage status (halted):
  `runs/parent_preparation_20261004/experiment/stage_status.json`.
- No main comparison or analysis was launched by this original pipeline.

All paths in that list are relative to the remote checkout unless absolute.
`scripts/run_parent_preparation.py` runs the whole sequence and stops on failure.
It performed no automatic retry or training-budget expansion. The original
failure records are preserved.

### Completed alternate-rate fitting check and original main queue

The single additional AB-GATr fit began at 2026-10-05 00:17:15 UTC in tmux
`aneumo_fit_diagnostic_20261005` and completed successfully. Its artifacts are
under `runs/parent_fit_diagnostic_20261005/abgatr_lr0.0003/`. Its best and final
full-cloud training error was 23.9071% at update 1000, a 76.06% reduction from
initialization; training took 836.08 seconds. Both unchanged gate criteria passed.
The completed fit session has exited. These weights are not reused in the main
experiment.

The separately recorded recovery watcher began at 00:21:23 UTC in tmux
`aneumo_parent_recovery_20261005`. It verified the external fit completion,
unchanged source/data/protocol hashes and declared acceptance criteria, then
launched the unchanged main queue at 00:31:24 UTC. It never launches fitting
retries. Its runtime records are:

- Status: `runs/parent_fit_recovery_20261005/recovery_status.json`.
- Main queue: `runs/parent_fit_recovery_20261005/queue/status.json`.
- Final analysis, after a successful queue:
  `runs/parent_fit_recovery_20261005/analysis/summary.md`.

The recovery tmux process persisted after the SSH connection ended. The failed and
additional fitting costs are recorded separately from the main comparison.
The retrieval reference completed at 00:31:37 UTC with validation parent-macro
relative-L2 error 124.40%; the first Transolver screen started at 00:31:38 UTC.
No final-test evaluation has been performed. This single retrieval reference is
not a neural result or an estimate of the best achievable prediction accuracy.
At 00:33:04 UTC the first neural screen had reached update 1100/6750, the queue
reported `running`, and GPU utilization was 66% with 2662 MiB allocated on the
device. This is a timestamped utilization sample, not an expected constant.
The original queue subsequently halted at 00:39:25 UTC after its first neural
child completed; the recovery tmux session has exited. Its original status files
are preserved. Local copies of the completed diagnostic records and the initial recovery/queue
snapshot are under `runs/parent_preparation_20261004_records/`.

The source archive contains 78 verified files, SHA256
`12c90728fa83ed5ad5331e257341e6274fcef79828f449f0ff63f38a18b83128`.
The existing pinned training environment is reused without modification. Native
mesh processing has its own Python 3.11.13 / NumPy 1.24.4 / SciPy 1.13.1 /
PyVista 0.48.4 / VTK 9.6.2 environment; dependency checks pass.

Local verification ran 153 unittest checks: 151 passed and two VTK integrations
were skipped there. Server preprocessing verification passed 28 tests, including
the real VTK checks; its one Torch-loader skip was covered in the separate
training environment. The server training-pipeline suite passed 26 tests.
These suites overlap and must not be summed as independent test counts.

Local native acquisition was stopped after 25 verified files because direct
cloud transfer was faster. The server's 2 GiB native-request ledger carries
507,200,630 already-requested bytes, including interrupted local requests,
the original three-case audit and two bounded cloud probes. All selected source
members, parent roles and preprocessing rules remain unchanged. Raw regions and
wall/inlet meshes are reacquired from the same immutable release on the server.

The small exact-coordinate velocity conflicts in the three inspected **new
training-cohort** meshes have coordinate-only relative-L2 floors of approximately
0.914%, 0.403% and 0.881%, eliminated by the connectivity rule. These findings
neither verify source VTUs for the old pilot cohort nor explain its roughly 90%
generalization errors. The repair is a domain correction, not an established
performance improvement.

### October 5: configuration-default repair and continuation

The first Transolver control screen (learning rate 0.0003, seed 1234) completed
all 6750 updates and exited successfully. Its selected validation parent-macro
velocity error was **83.5339% at update 4950**, versus **85.1968%** at the last
checkpoint and **105.0171%** at initialization. Retrieval scored **124.4009%**.
This is one screening run, not a completed architecture comparison. The selected
training error was 27.6936%; the gap and uneven parent performance remain
substantial. No WSS result or new predictive-method claim follows from it.

The trainer materialized its default `train.selection_metric = "vel"`, but the
queue's candidate resolver had omitted that key. The post-training check therefore
reported `Child resolved configuration differs from frozen candidate`. The key
was absent in the candidate, not explicitly null. The resolver now materializes
the same default before freezing candidates; explicit values are still checked.
All other configuration, provenance, checkpoint and supervision checks remain.

The [bound operational amendment](parent_active_mesh_20261004/continuation_amendment_20261005.json)
was declared after this first validation result had been inspected. It records
exact before/after hashes for only the queue and analyzer, plus hashes of the
original queue records. No model, training implementation, source configuration,
dataset, split, normalization, learning-rate candidate, seed, budget or selection
rule changed. The pinned training environment was not modified.

Retrieval and the first screen are revalidated and copied byte-for-byte into a
new output root. Their actual original commands and artifact hashes remain
recorded separately from the continuation's planned output paths. The original
queue stays marked halted. Imported work is counted once: 6750 prior optimizer
updates plus 108,000 new updates, totaling the original 114,750 updates. There
are 20 newly executed neural jobs: five remaining screens, nine fresh-seed
confirmations and six predetermined diversity runs. Final-test evaluation stays
disabled.

The persistent continuation was launched at **2026-10-05 16:58:39 UTC**:

- Tmux: `aneumo_parent_continuation_20261005`.
- Supervisor: `runs/parent_continuation_20261005/continuation_status.json`.
- Queue: `runs/parent_continuation_20261005/queue/status.json`.
- Import provenance: `runs/parent_continuation_20261005/queue/continuation.json`.
- Automatic analysis after all jobs pass:
  `runs/parent_continuation_20261005/analysis/summary.md`.

These paths are relative to `/workspace/aneumo-wss_parent_20261004` on the server.
The launcher survives SSH disconnects, records a heartbeat, stops on failure,
and handles TERM/HUP by stopping its child process group and recording a halt.
It does not automatically retry or expand training budgets.

Before launch, an isolated checkout with the same 54 frozen source/configuration
files and the pinned Python 3.11/PyTorch 2.5.1 environment passed **182 tests**;
two native-mesh integrations were skipped because PyVista is in the separate
preprocessing environment. An additional **10 launcher tests** passed in that
same pinned training environment. Pytest was supplied only through the staging
test path; no package was added to the training environment. Initial test attempts
failed because the staging checkout lacked a protocol fixture and pytest; both
staging omissions were corrected before the passing run. A dry validation against
the real original artifacts passed before any new training was launched. Local
verification records and test logs are under `runs/parent_status_20261005/`.

After completion, use the frozen validation comparisons to decide whether input
context, architecture or parent diversity provides a reproducible gain. Any
subsequent normalization or training intervention needs a separately declared
experiment and matched baselines. Reserve the final-test parents until those
choices are fixed; do not treat this development cohort as a SOTA benchmark.

## Completed comparison and October 6 continuation

The original continuation completed all 22 jobs (21 neural runs plus retrieval)
at 2026-10-06 04:59:08 UTC; automatic analysis finished at 05:00:14 UTC. Local
copies of the verified results are in `runs/parent_final_20261006/analysis/` and
`records/`. All 42 best/last neural checkpoints are backed up under `checkpoints/`
and their hashes match the completed-run metadata.

| Arm | Selected validation error | Last-checkpoint validation error | Final training error |
| --- | ---: | ---: | ---: |
| Sampled-context Transolver | 86.37 ± 2.69% | 86.93 ± 2.44% | 30.64 ± 4.24% |
| Full-context Transolver | 81.29 ± 0.57% | 83.08 ± 2.46% | 21.34 ± 0.87% |
| AB-GATr | 61.34 ± 0.31% | 62.00 ± 0.30% | 28.92 ± 1.03% |

These are mean ± standard deviation across three fresh seeds; the error is
parent-macro point-weighted relative L2 velocity on six validation parents.
AB-GATr's selected mean is 28.98% lower than the sampled-context control, with
favorable results on all three seeds and five of six parents. Parent 186 is the
exception. AB-GATr takes approximately 89.5 minutes per main run versus 7.5 minutes
for the control. At 18 training geometries, the 18-parent/one-variant subsets
outperformed six-parent/three-variant subsets in all three prescribed subset
draws, but those draws used one optimization seed and do not establish a general
data-scaling law. No final-test or WSS result follows from these comparisons.

The next diagnostic was frozen before execution in
[anchor_order_protocol.json](parent_followup_20261006/anchor_order_protocol.json).
It used the first prescribed AB-GATr confirmation seed (2345), unchanged best
checkpoint, and training cases 1005, 4698 and 3967 selected solely by training
wall-point-count quartiles. Reversing or shuffling the same physical surface
anchors changed predictions by **6.27–13.66% relative L2**; all 12 nonidentity
case/permutation combinations exceeded the 1% materiality gate. Original-order
replay jitter was below 1e-6. Aggregate training velocity-error changes remained
below one percentage point: this diagnostic does not show that anchor order
explains the 61% validation error or that fixing it improves accuracy.

The pinned upstream radius query retains at most 32 eligible anchors for each
surface point, with membership dependent on anchor-list order. The optional
`model.pooling_neighbors: nearest32_radius` intervention selects the nearest 32
inside the same radius and includes all exact distance-cutoff ties. This changes
the physical graph, so it requires a new baseline. It addresses reordering an
identical physical anchor set; index-based selection of that set remains a
separate limitation. The default `upstream` policy remains available.

The [nearest-support replay protocol](parent_followup_20261006/nearest_pooling_replay_protocol.json)
requires exact physical-edge membership across all permutations, prediction
disagreement at most 1e-5, and replay jitter at most 1e-6. It uses the same three
TRAIN cases and fixed checkpoint; it contains no optimizer updates or validation
accuracy comparison. Production integration and replay tests passed in the
pinned training environment: 60 tests, including actual AB-GATr forward/backward
checks. The original scientific checkout and its source/configuration inventory
remain unchanged; standalone diagnostics live outside those frozen directories.

The actual CUDA replay passed: physical-edge membership was identical for every
permutation, and the largest prediction disagreement was 5.63325e-7 relative L2
(0.0000563%). Replay took 15.4 seconds and performed zero optimizer updates.
Original and corrected replay records are backed up locally in
`runs/anchor_order_20261006/` and `runs/nearest_pooling_replay_20261006/`.

If replay, cohort memory preflight and a single TRAIN-only fitting gate pass,
the [declared comparison](parent_followup_20261006/pooling_comparison_protocol.json)
executes exactly five new global-normalization runs in the separate checkout
`/workspace/aneumo-wss_pooling_20261006`: two learning-rate screens (1e-4, 3e-4;
seed 1234), followed by three confirmations (2345, 3456, 4567) at the selected
rate. Each gets 6750 updates, the original 4096 supervised queries, the same
54 training geometries and 18 validation geometries, and no physics loss or
augmentation. The one-case gate is fixed at 1000 updates, LR 3e-4, seed 1234,
maximum error 25%, and at least 50% reduction from initialization. It does not
initialize the benchmark models. There are no automatic retries or extensions.

Inlet-speed target normalization is deferred until this support-selection
baseline finishes and is reviewed. Any subsequent method needs a separately
frozen comparison; the proposed development threshold is at least 10% relative
error reduction, improvement on at least four of six validation parents, and
favorable paired results across all three confirmation seeds. This is a research
decision gate, not evidence of novelty or statistical confirmation. Six final-test
parents remain reserved throughout.

The persistent pipeline launched at **2026-10-06 06:53:29 UTC** in tmux
`aneumo_pooling_20261006`. The cohort memory/forward/backward preflight passed;
the 1000-update fitting gate started at 06:53:44 UTC. The comparison starts
automatically only if that fixed gate passes. The supervisor and comparison
runner passed another 23 tests in the pinned environment (83 follow-up tests
total); a dry check against the real reference runs and replay artifacts passed
before launch. Local verification is in
`runs/pooling_followup_20261006/verification.json`.

Live files, relative to `/workspace/aneumo-wss_pooling_20261006`:

- `runs/pooling_stage_20261006/stage_status.json`: persistent pipeline status.
- `runs/pooling_stage_20261006/fit/heartbeat.json`: training-only fit progress.
- `runs/pooling_stage_20261006/queue/status.json`: five-run status after gates.
- `runs/pooling_stage_20261006/queue/summary.md`: automatic final comparison.
- `runs/pooling_stage_20261006/logs/`: separate prerequisite and comparison logs.

The supervisor persists across SSH disconnects, records a heartbeat every 15
seconds, verifies prerequisite artifacts before proceeding, and halts without
retry on failure. A running fitting gate is not a completed validation result.

## Completed nearest-support result and October 7 attribution

The fitting gate passed at 22.07% training velocity error. All five subsequent
runs completed on October 6 at 14:37:33 UTC; the supervisor completed one second
later. A fresh analysis matched the saved summary exactly, with all source/input
hashes and paired query-sampling digests verified. The summary SHA256 is
`fafa61d57fd296341a0f5208b580619bc2ce5f632da03c31f2d19dbae3ab485c`.
Local records are under `runs/pooling_followup_20261006/remote_snapshot/`, and
all ten new best/last checkpoints were backed up with matching metadata hashes
under `runs/parent_followup_20261007/pooling_checkpoints/`.

| AB-GATr support | Selected validation | Final validation | Final training |
| --- | ---: | ---: | ---: |
| Original upstream | 61.34 ± 0.31% | 62.00 ± 0.30% | 28.92 ± 1.03% |
| Nearest support | 55.90 ± 2.97% | 56.26 ± 2.85% | 17.91 ± 0.19% |

The 8.87% relative improvement fails the declared 10% threshold. All three seeds
improve overall, and all six parents improve after averaging seeds; one seed
improves only two of six parents. Parent 186 contributes about half the aggregate
gain. Fast-region speed ratio improves from 0.610 to 0.724, and directional error
from 32.66 to 28.82 degrees, at essentially unchanged runtime (89.5 minutes/run).
These remain development velocity scores; no final-test or WSS score is available.

The equally budgeted screens selected different learning rates: 1e-4 for original
pooling and 3e-4 for nearest support. The [October 7 attribution protocol](parent_followup_20261007/matched_lr_protocol.json)
therefore prescribes exactly three fresh original-pooling confirmations at 3e-4,
using seeds 2345/3456/4567 and 6750 updates each. The same immutable original
scientific checkout, manifest, global normalization, architecture, 4096 supervised
queries and sampling sequences are retained. Comparisons to both completed
conditions separate the upstream learning-rate change from support selection at
3e-4. This is an attribution experiment, not a new tuning screen or a full factorial
interaction study. It is independently useful even if a representation issue
remains; its result cannot waive that issue.

The [constructed-batch order protocol](parent_followup_20261007/batch_order_protocol.json)
uses the first nearest confirmation checkpoint and the same three TRAIN-only
geometry-size-selected cases. It separately reorders surface rows, interior rows,
and both. Natural evaluation is compared with a control that preserves both
physical anchor sets and their order through remapping. Predictions are aligned
back to original physical query IDs. Features, geometry, weights and normalization
stay fixed. This probes model/batch order, not recomputation of preprocessing on
reordered raw meshes. Material natural sensitivity (at least 1% prediction
disagreement or one percentage point of velocity-error change) defers the planned
normalization experiment until the representation has a verified baseline.

Final-test parents remain reserved. Existing scientific checkouts and completed
results stay frozen; the new wrappers and protocols live outside their frozen
source/configuration directories. No automatic retries or budget extensions are
allowed.

The October 7 order diagnostic completed in 50.1 seconds. All 36 natural
case/region/permutation trials exceeded the 1% prediction-disagreement threshold:
surface-only permutations changed predictions by 2.21–5.04%, interior-only by
3.16–10.96%, and joint permutations by 3.48–10.91%. The largest absolute change in
training relative-L2 error was 2.98 percentage points. These are changes in fixed
TRAIN predictions, not new validation scores.

All remapped-anchor controls retained identical physical surface graph edges and
ordered physical anchor lists, with maximum prediction disagreement 3.047e-7
(0.0000305%). This isolates the measured sensitivity to index-based physical-anchor
selection in the constructed batch. It does not invalidate the reported score for
its fixed ordering, but demonstrates that the representation remains sensitive to
an arbitrary input convention. Normalization is deferred. The next representation
candidate should choose physical anchors independently of mesh-row order and pass
the same controls before a new global-normalization baseline is established.

The diagnostic's 79 output artifacts are backed up locally under
`runs/parent_followup_20261007/batch_order/`. Result SHA256:
`c3bbbcf64a09e75a28d6e64b88f04628579fdc69a2232b5556908777fafc4206`.

The matched-learning-rate queue launched at **2026-10-07 17:05:07 UTC** in tmux
`aneumo_matched_lr_20261007`, using the original scientific checkout. The new
diagnostic and attribution runner passed 19 and 18 tests respectively in the
pinned training environment. A dry validation against the real completed runs
passed, including exact configuration differences, source and dependency parity,
paired sample/query digests, and diagnostic artifact hashes.

Its status is `/workspace/aneumo-wss_parent_20261004/runs/matched_lr_20261007/status.json`.
After all three 6750-update runs pass, the runner writes `summary.json` and
`summary.md` in that directory. It preserves the failed representation-stability
gate as context; this independent attribution run cannot authorize normalization
or support a mesh-order robustness claim.

## Completed matched-LR attribution and October 8 geometry follow-up

All three matched-LR runs completed at 2026-10-07 21:33:27 UTC. Live source,
runtime, artifact, and ordered query-sampling verification passed; fresh summary
recomputation matched the saved output exactly. Summary SHA256:
`ae2c32baae7772af95e0a386c341e89982878cf64069350e990fc7929562a27f`.

| Condition | Selected validation | Final validation | Final training |
| --- | ---: | ---: | ---: |
| Upstream, LR 1e-4 | 61.34 ± 0.31% | 62.00% | 28.92% |
| Upstream, LR 3e-4 | 57.89 ± 2.54% | 58.11% | 18.78% |
| Nearest support, LR 3e-4 | 55.90 ± 2.97% | 56.26% | 17.91% |

The initial 5.44-point gain decomposes into 3.45 points from LR in upstream
pooling and 1.99 points from support selection at matched LR. All three paired
pooling comparisons improve overall, but parent 453 worsens in every seed. This
is a development attribution, not proof of a general algorithmic advantage.

The new checkout is `/workspace/aneumo-wss_geometry_20261008`. Historical
checkouts remain frozen. Its optional `geometry_fps` evaluation policy starts
with the point farthest from an accurately summed centroid, then uses float64
farthest-point selection. It rejects ambiguous choices with the fixed
`1e-10 * squared cloud radius` guard, without row or coordinate-axis tie-breaking.
The default policy and training random-anchor path are unchanged.

The [frozen replay protocol](parent_followup_20261008/geometry_anchor_protocol.json)
retains the same three TRAIN cases and first nearest checkpoint. It checks
surface/interior/joint row permutations, three prescribed proper rotations,
and raw-array permutation followed by rebuilding features. Ordered physical
anchors and graph membership must match; prediction tolerances are 1e-5 for
constructed permutations and 1e-4 for rotations/raw rebuilding, with 1e-6 repeat
jitter. These are finite checks on specified inputs, not universal symmetry or
mesh-density guarantees. A real float32 near-tie counterexample exists, so the
selector's rotation contract is explicitly conditional on separated maximizers.

Before replay, 25 pinned-environment selector/pooling/scaling tests passed,
including actual-model training forward/backward and RNG parity. A geometry-only
selector and inlet-speed audit passed on all 54 TRAIN and 18 VAL cases using the
actual full-cloud tensor builder and TRAIN-fitted normalization (33.47 seconds).
All inlet scales were finite and positive. An initial coverage wrapper failed
to resolve relative manifest paths; its failed output and implementation are
preserved. Using the standard benchmark loader corrected that plumbing issue;
the selector and scientific thresholds did not change.

After replay passes, the [bounded six-run protocol](parent_followup_20261008/geometry_stage_protocol.json)
starts three fresh global-scale runs, summarizes them, then starts three matched
inlet-scale runs. Seeds are 2345/3456/4567, LR is fixed at 3e-4, and each run gets
6750 updates with the same 4096 supervised-query sequence. There is no LR screen,
new fit gate, automatic retry, or budget extension. Each phase first performs
one exact-config CUDA preflight with a discarded optimizer update. New global
accuracy does not decide whether to start the normalization phase.

Global retraining recovers checkpoint selection under the new evaluation policy;
it does not introduce a new gradient path or learned capacity. Report final
checkpoints alongside selected checkpoints to isolate evaluation effects. Inlet
normalization changes velocity targets from v/global_std to v/U and approximately
reweights physical squared errors by 1/U²; this is not a new physics constraint.
Its development gate requires at least 10% relative mean improvement, all three
seeds favorable, and at least four of six parents improved after averaging seeds.
Final-test fields remain unused; neither phase establishes WSS accuracy or novelty.

The frozen replay **passed** in 55.06 seconds with no optimizer updates. All 36
constructed permutations, nine rotations, and 12 raw-preprocessing trials kept
identical ordered physical anchors and graph edges. Maximum relative prediction
disagreement was respectively `3.071e-7`, `5.006e-7`, and `7.367e-6`. All thresholds
remained as declared. Result SHA256:
`44976889205174aca9a155d30b1dc0fcbe7219b0f027bfdaba8332f119e249fe`.
Its evidence is backed up under `runs/parent_followup_20261008/`. The selector,
pooling/scaling, replay, and pipeline suites passed **57 tests** in the pinned
environment. This establishes the measured implementation contracts, not improved
prediction accuracy or arbitrary-mesh invariance.

The six-run queue launched at **2026-10-08 00:40:52 UTC** in tmux
`aneumo_geometry_20261008` (October 7, 7:40 p.m. Central). The global CUDA preflight
passed with finite loss and 18.715 GB peak allocated memory; its optimizer state
was discarded. The first fresh global run then started. Status and final reports
are under `/workspace/aneumo-wss_geometry_20261008/runs/geometry_stage_20261008/`.
The first three runs establish the new global baseline; inlet normalization
remains queued until that phase completes and verifies successfully.

Launch verification observed the first global seed reach update **100/6750**
with finite training loss **0.445387** and a live supervisor heartbeat. All 67
replay output artifacts were backed up locally and matched their saved hashes.
This is execution evidence; a completed new validation comparison is still pending.

## October 8 completion and retrospective assessment

The six-run queue completed at **2026-10-08 09:57:11 UTC** (04:57 Chicago time),
after 9 hours 16 minutes. All six children completed 6750 updates. Final-test
evaluations remain zero. Independent verification covers 58 scientific source
files, 545 frozen inputs, all completed run inventories, both preflights, runtime
provenance, paired query digests, and the replay/coverage proofs. Primary
aggregates, paired comparisons, and the gate recompute exactly. Per-case spatial
reductions agree within 1.443e-15 rather than bit-for-bit. Evidence is in
`runs/parent_followup_20261008/completion_snapshot/verification.json`.

| Geometry-anchor AB-GATr | Selected validation | Final validation | Final training |
| --- | ---: | ---: | ---: |
| Global scaling | 56.87 ± 3.03% | 57.79 ± 3.96% | 21.25 ± 0.37% |
| Inlet-speed scaling | 57.28 ± 2.14% | 58.24 ± 2.00% | 21.18 ± 0.93% |

Inlet scaling increased selected mean error by 0.408 percentage points (0.717%
relative worsening). Only one of three seeds and two of six mean parent errors
improved. All three declared improvement criteria therefore failed. The fast-speed
ratio improved from 0.699 to 0.734, while directional error worsened from 29.46°
to 31.09°. Retain global scaling for this tested recipe.

**Attribution correction to the earlier plan and automatic summary wording:**
the new global runs' final weights differ from the historical nearest/index
runs despite matched seeds and query schedules. The comparison is therefore a
matched-protocol rerun comparison, not an exact fixed-weight isolation of the
evaluation sampler. Early loss differences are small and later amplify; their
origin is unproven. The three-TRAIN-case frozen-weight stability replay remains
valid. A same-checkpoint evaluation under both policies is needed before a pure
accuracy attribution.

The [development log](../reports/development_log_20261008/DEVELOPMENT_LOG.txt),
[PDF](../reports/development_log_20261008/development_log.pdf), and
[LaTeX source](../reports/development_log_20261008/development_log.tex) summarize
the major decisions and recommended next sequence: keep the corrected baseline,
close this normalization arm, strengthen parent-disjoint development replication,
revalidate independent-parent coverage, and preserve the WSS reference-validation
requirement. No new training was launched to produce this retrospective.
