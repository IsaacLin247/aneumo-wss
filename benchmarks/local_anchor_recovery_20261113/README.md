# Local development recovery — 13 November 2026

This is a technical execution record of AI-assisted implementation and local
checks authorized by the user. It is not a new allocation-study result or a
competition submission. Historical data, configurations, and checkpoints remain
unchanged. The six reserved parents are excluded from every payload read by the
local recovery runner.

## Implemented

- Restored an isolated Python 3.11.18 environment with PyTorch 2.5.1+cpu,
  NumPy 1.24.4, the pinned AB-GATr dependencies, and native-mesh test support.
  `uv pip check` passes. Exact packages and hardware are recorded under
  `runs/local_anchor_recovery_20261113/environment/`.
- Final verification ran **467 tests: 465 passed and two CUDA-only checks
  skipped**, in 27.18 seconds. Native-mesh integration checks ran successfully.
  `git diff --check` passes.
- Added opt-in `source_id_fps_v1`. It selects anchors on canonical, unnormalized
  coordinates using float64 distances and a stable source-ID tie rule. Native
  interior IDs and wall source-row identities travel with the geometry. Anchor
  records bind identities, coordinates, policy, and chosen IDs by SHA-256.
- Preserved the legacy evaluation policies and random training-anchor sampler.
  Tests compare training outputs, gradients, random state, and checkpoint keys.
  Identity metadata stays aligned during sampling, augmentation, and the CLI
  preflight.
- Added exact CPU attention query chunks. Every query still sees all permitted
  keys; no points or attention keys are dropped. Numerical CPU/GPU equivalence
  requires separate measured validation. The bounds do not cap total model RSS.
- Added final-checkpoint evaluation support with configuration, iteration,
  normalization, score, and source checks. An optional frozen experiment ledger
  rejects unlisted/repeated/copied-run attempts before target loading. Historical
  source changes require an explicit amendment with hashed evidence. No final
  evaluation was executed.

## Completed geometry evidence

The original frozen queue has **28 configurations**, using **72 development
geometries from 24 parents**. Its loaded-manifest snapshots were matched against
the local master and development-file hashes. Original remote raw manifest bytes
are unavailable; the record does not pretend to reconstruct those exact bytes.

`runs/local_anchor_recovery_20261113/preflight_v1/result.json` records a successful
preflight under every planned training-subset normalizer. It built **144 anchor
records** (volume and wall for each case), verified repeat, reverse-order and
seeded-permutation identity consistency, and checked transformed selected
positions. Runtime was **74.71 seconds**. This is selector evidence; the real-data
rotation check only verifies mapped positions remain finite. Prediction rotation
equivariance is covered separately by synthetic upstream-model tests.

The unchanged historical selector reproduced the exact prior failure:

```text
fold3_baseline / case 6143 / parent 341 / training / volume
step 214: gap 3.9204017809879588e-10 <= tolerance 4.2835223633854848e-10
```

All 144 new records have `tie_steps=0`. Selecting before normalization avoids this
cohort's numerical ambiguity. The explicit stable-ID tie rule is verified on
synthetic exact and near ties, but was not exercised by these actual cases.

This guarantee covers a fixed source mesh with preserved identities and canonical
geometry. It does not imply invariance to remeshing or unrelated vertex numbering.

## Saved-model replay

The replay protocol is frozen before model predictions are computed. It compares
the surviving fold-0/1/2 **last** checkpoints under the historical and amended
selectors. Weights, inputs, and saved normalization remain fixed. The first probe
case is the first validation row of fold 0, selected without reference to scores.
Every case and parent must be reported; no failing case is replaced.

The scalar historical-score check uses relative tolerance `1e-5` and absolute
tolerance `1e-7`. Direct prediction comparison against archived CUDA fields is
also required. Repeat and row-permutation tolerances are fixed before execution.
Failures remain in a separate attempt directory and cannot be reported as a
complete replay. These checks do not recover an alternative historical best
checkpoint or establish a new training result.

The initial numerical probe **passed** on case 2077, parent 107, with 42,171 input
points. Its historical CPU/CUDA field difference was **9.0363e-7 relative L2**;
the frozen limit is 1e-5. Old and amended selectors produced bit-identical CPU
predictions on this case. Repeat disagreement was zero and row-permutation
disagreement was 3.5178e-7, both within the fixed limits. Weights did not change.
The four-forward probe took 118.34 seconds and peaked at approximately 5.35 GiB
RSS. This one-case result does not certify the remaining cases.

The **full 54-case / three-checkpoint replay was launched** as the local user
service `aneumo-anchor-replay-20261113.service`. It uses two CPU threads, at most
two cores of CPU quota, low scheduling priority, a 12 GiB memory limit, and a
three-hour time limit. The first-case/point-count estimate is approximately
50 minutes. The complete result is valid only if `replay_v2/result.json` appears
with status `complete` and all 54 cases pass. The launch snapshot is not a
completion claim.

```bash
systemctl --user status aneumo-anchor-replay-20261113.service
tail -n 3 runs/local_anchor_recovery_20261113/replay_v2/progress.jsonl
```

The service log, resource record, and exact command are
`runs/local_anchor_recovery_20261113/replay_v2.log`,
`replay_v2_resources.txt`, and `replay_service.json`. A numerical guard failure
stops the replay and preserves evidence. A system resource limit is visible in
the service status; an incomplete attempt must not be treated as a full result.
Original `freeze_v1` and geometry-preflight evidence remain preserved. `freeze_v2`
adds the archived-field and exact-anchor-record requirements before any model
probe was run.

## Local training feasibility

A separate fresh-model probe selected case **9555**, parent **528**, by largest
actual training-input count: 4,096 sampled interior points plus 16,040 wall
points, or **20,136 input points**. Its full cloud is also the largest fold-3
training cloud at 46,040 points. The probe retained the original 54-case training
cohort and geometry cache, with normalization fit only on those training cases.

The supervisor stopped the worker after **20.94 seconds** when observed RSS
exceeded the preset **12 GiB** limit (observed 12.26 GiB at the sampling check).
No optimizer update completed; no weights were saved. This is a resource-limit
result, not a model-training failure or an accuracy result. It does not prove
training is impossible with more RAM or a separately validated memory strategy.
The full training queue was not launched on this laptop under this resource
budget. The original GPU training recipe remains unchanged.

Probe records: `runs/local_anchor_recovery_20261113/training_probe_v1/`.
The executable `scripts/probe_local_training.py` caps steps, elapsed time, and
worker RSS, and records its own source hash. Its four guard tests pass.

## Preservation and practical limits

The local host has an Intel Core Ultra 7 258V, about 32 GB RAM, and no CUDA device.
CPU execution is used for correctness and measured feasibility. GPU timing from
the October runs is not treated as local CPU timing.

The environment record contains the base Git HEAD, a source archive, and hashes
of 37 historical `last.pt` files. These are on the same disk, not an off-device
backup. Existing reports, original run directories, and failure logs are preserved.

The final checkpoint/ledger implementation is infrastructure for a later frozen
comparison. Do not run its final-protocol freeze or evaluation during the current
zero-reserved-payload-access recovery phase. A source amendment cannot change a
checkpoint's saved model configuration; the dedicated development replay runner
is the explicit route for comparing the old and new anchor policies.
