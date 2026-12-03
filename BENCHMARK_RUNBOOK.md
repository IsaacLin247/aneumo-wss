# Verified generalization benchmark

The implementation supports a velocity-first comparison of geometry-only retrieval,
plain Transolver, Transolver with boundary inputs, and the actual upstream AB-GATr
model through a pinned adapter. This is benchmark infrastructure and a controlled
representation experiment. It is not evidence of a new method or improved accuracy.

## Current readiness

**November 13 local recovery:** the Python 3.11 / PyTorch 2.5.1 CPU
environment has been restored. The updated suite runs 467 tests with two
CUDA-only skips. A versioned `source_id_fps_v1` evaluation policy now carries
native vertex identities and canonical coordinates through the data pipeline,
resolving FPS ties by persistent source ID. The training anchor sampler is
unchanged. The guarantee applies to the same source mesh with preserved IDs;
it does not establish remeshing invariance. Actual development-geometry
preflight and saved-checkpoint replay are tracked in
[the local recovery record](benchmarks/local_anchor_recovery_20261113/README.md).
The earlier dated records below remain historical evidence.

**October 4 update:** the original pilot finished, the author's parent mapping
was recovered, and a separate 90-geometry/30-parent dataset was acquired and
prepared. Its frozen [parent-exclusive manifest](benchmarks/ancestry30_parent_exclusive_20261004.json)
contains 18 training, 6 validation and 6 untouched final-test parents. A controlled
15-run context/centroid diagnostic completed on the original two-parent cohort;
see [the completed results](benchmarks/CONTEXT_RESULTS_20261004.md),
see [the execution record](benchmarks/CONTEXT_EXPERIMENT_20261004.md) and
[ancestry provenance](benchmarks/ancestry_recovery_20261004/ANCESTRY_RECOVERY.md).
The corrected new cohort passed GPU memory and single-geometry fitting checks
for all three planned settings. The first Transolver control screen completed
with 83.53% validation parent-macro relative-L2 velocity error, compared with
124.40% for retrieval. A queue configuration-default bug then stopped
orchestration. The October 5 continuation preserves both completed children and
resumes the remaining 20 neural jobs; no completed architecture comparison
exists yet. The frozen scientific protocol and final-test reservation are unchanged.

The subsequent training-source audit found exported volume vertices unused by
any volume cell. The source fields themselves match the NPY files, but the main
experiment uses a separate dataset with geometry-only volume-cell eligibility;
its audit now passes. The initial training-geometry fit errors were 14.82% for
control Transolver, 4.30% for full/fixed Transolver and 43.70% for AB-GATr. Only
AB-GATr missed the 25% fitting gate on its first attempt. A separately recorded
training-only check at the other already-planned learning rate completed at
23.91%, passing the unchanged gate. The persistent main queue started on
October 5 at 00:31 UTC (October 4 locally) and halted at 00:39 UTC after the first
neural child completed. The explicit continuation launched at 16:58 UTC. See
[the parent experiment record](benchmarks/PARENT_EXPERIMENT_20261004.md) for the
correction, fixed comparison, fitting checks and launcher. Earlier datasets and
completed results are preserved. These fitting scores are not validation scores.

- Synthetic end-to-end Transolver and AB-GATr runs pass on CPU, including backward
  propagation, validation selection, checkpoint reload, predictions and final testing.
- Final verification on October 1, 2026: **64 tests passed with no skips** in the
  Python 3.11 / PyTorch 2.5.1 CPU environment containing the optional upstream
  dependencies. `git diff --check` passed. Smoke artifacts are under
  `runs/benchmark_smoke_transolver_final_20261001/`,
  `runs/benchmark_smoke_abgatr_20261001/`,
  `runs/benchmark_smoke_retrieval_20261001/`, and
  `runs/benchmark_smoke_deferred_test_verified_20261001/`.
  The last run also verified that a second final-test attempt is refused.
- The local inventory contains **120 samples, 40 geometries, three mass flows**:
  `0.001`, `0.0035`, `0.004`. Its frozen file hashes are in
  [benchmarks/local_inventory_20261001.json](benchmarks/local_inventory_20261001.json).
- Recovered `Connection.csv` confirms that the original 40 geometries descend
  from only two base anatomies. Those two parents cannot populate three nonempty,
  disjoint partitions. The new 30-parent cohort resolves that software/data blocker;
  it does not independently establish patient identity or an adequate final study size.
- This local host has no available CUDA device. The remote RTX 4090 passed
  full-cloud forward/backward/optimizer checks for the historical cohort:
  3.46 GB for full-input Transolver and 17.42 GB for sampled-input AB-GATr.
  These checks do not certify memory requirements for the new geometries.

The initial October 1 implementation checks did not launch real-data training.
On October 2, a separately labeled two-cohort diagnostic queue was started on the
user-provided RTX 4090 server; see
[the remote run record](benchmarks/REMOTE_PILOT_20261002.md) for scope and monitoring.
The October 4 ancestry recovery and separate acquisition supersede the original
missing-parent-map blocker. New-parent development performance is now measured
for one neural screen; multi-arm confirmations and final-test performance remain pending.
Existing data, historical splits, checkpoints and research reports were not replaced.

## Environment and engineering checks

Use Python 3.11 in an isolated environment. The minimum Transolver environment is:

```bash
python3.11 -m venv .venv-benchmark
. .venv-benchmark/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-benchmark.txt
python -m unittest discover -s tests -v
python scripts/smoke_benchmark.py --output-dir runs/smoke_transolver_new
```

Choose a compatible CUDA wheel instead of the CPU wheel on the GPU host. For a fair
comparison, run both neural architectures with the same Python/PyTorch stack.
AB-GATr additionally needs the dependencies in `requirements-abgatr.txt` and its
pinned upstream Git revisions. CPU installation in a separate environment:

```bash
python3.11 -m venv .venv-abgatr
. .venv-abgatr/bin/activate
python -m pip install uv
uv pip install --python .venv-abgatr/bin/python torch==2.5.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-abgatr/bin/python \
  -r requirements-abgatr.txt -r requirements-benchmark.txt \
  --overrides requirements-abgatr.txt \
  --find-links https://data.pyg.org/whl/torch-2.5.0+cpu.html
uv pip check --python .venv-abgatr/bin/python
python scripts/check_abgatr.py
python scripts/smoke_benchmark.py --model abgatr --output-dir runs/smoke_abgatr_new
```

The optional environment uses NumPy 1.24.4 because of the pinned upstream stack.
Do not install those constraints into the existing system Python. On CUDA, use
the upstream-supported PyTorch 2.5.1/cu124 stack and matching PyG wheels instead.
The CPU adapter uses PyTorch attention with bounded query chunks for large
requests. Every query retains all keys; this controls individual attention
allocations, not the entire model's memory footprint. Explicit dense-mask size
limits remain. Historical CUDA predictions require a numerical replay check
before comparison with CPU results. GPU execution uses upstream attention.

For native-mesh integration tests, install compatible visualization dependencies
without changing the pinned NumPy version:

```bash
uv pip install --python .venv-abgatr/bin/python pyvista \
  matplotlib==3.9.4 contourpy==1.3.2 \
  --constraint requirements-benchmark.txt --overrides requirements-abgatr.txt
uv pip check --python .venv-abgatr/bin/python
```

Every smoke output directory must be new. Generated pipe fixtures are explicitly
marked synthetic; their scores are not Aneumo results. The suite skips actual
AB-GATr integration when optional dependencies are absent. In the full optional
environment, those integration checks must run rather than skip.

## Freeze the real split

Create `benchmarks/parents.csv` with one row for every case in the selected dataset
root. Do not infer these entries from nearby case numbers or Chamfer similarity:

```csv
case_id,parent_id,ancestry_evidence
<geometry id>,<original parent id>,<source release and mapping row>
```

Create `benchmarks/parent_groups.json`, listing whole parent IDs:

```json
{"train": ["<training parent IDs>"], "val": ["<validation parent IDs>"], "test": ["<test parent IDs>"]}
```

These are format examples, not usable ancestry assignments. Choose parent groups
before inspecting test errors. If anatomical balancing is justified, balance those
whole groups. Every geometry variant and all available flow conditions for a
parent stay together. The builder requires complete case/condition coverage and
rejects overlap, duplicate identities, missing files and changed content.

```bash
python scripts/prepare_benchmark.py --dataset-root working_set \
  --mapping-csv benchmarks/parents.csv \
  --split-json benchmarks/parent_groups.json \
  --output benchmarks/parent_v1.json
```

Manifests are never overwritten. Evidence fields record supplied provenance; code
cannot independently prove that a supplied parent map is authentic. Review it
against the original release. `--mode geometry_cluster_diagnostic` is available
with `case_id,group_id,group_evidence` CSV columns, but does not certify ancestry.
The historical `scripts/family_split.py` now labels its outputs accordingly.

The current training CLI deliberately supports group-exclusive experiments only.
Known-parent interpolation and deliberately shifted morphology require separately
specified protocols; they must not be relabeled as this parent-exclusive result.
Historical training queue scripts that call the old two-way CLI must be migrated
to these manifest commands. `physics_overfit_gate.py` also still uses the former
shared train/validation API and is incompatible with the new overlap guard; use
the engineering smoke checks here for this release, not that historical gate.

## Run the controlled pilot

First validate setup with a bounded forward pass on the requested device:

```bash
python scripts/run_generalization.py --manifest benchmarks/parent_v1.json \
  --model transolver --condition 0.001 --boundary-features --device cuda --preflight
python scripts/run_generalization.py --manifest benchmarks/parent_v1.json \
  --model abgatr --condition 0.001 --device cuda --preflight
```

Then run four arms using the same manifest and condition. The neural pilot below
uses 2,000 optimizer updates, 4,096 sampled interior points during training, the
complete wall cloud, and full-resolution validation. It is a debugging/learning
pilot, not a converged SOTA comparison. Default architectures have different sizes
and costs; record both and later give each a comparable validation-tuning budget.

```bash
python scripts/run_retrieval.py --manifest benchmarks/parent_v1.json \
  --condition 0.001 --run-dir runs/retrieval_velocity_seed1234

python scripts/run_generalization.py --manifest benchmarks/parent_v1.json \
  --model transolver --condition 0.001 --iters 2000 --eval-every 200 \
  --n-sensors 4096 --seed 1234 --tag plain_velocity_seed1234

python scripts/run_generalization.py --manifest benchmarks/parent_v1.json \
  --model transolver --condition 0.001 --boundary-features \
  --iters 2000 --eval-every 200 --n-sensors 4096 --seed 1234 \
  --tag boundary_velocity_seed1234

python scripts/run_generalization.py --manifest benchmarks/parent_v1.json \
  --model abgatr --condition 0.001 --iters 2000 --eval-every 200 \
  --n-sensors 4096 --seed 1234 --tag abgatr_velocity_seed1234
```

Full-resolution validation may be the memory bottleneck. Complete one evaluation
on the intended GPU before queuing long jobs. Do not subsample validation for one
model alone or silently change the evaluation cloud. No rotation augmentation,
coordinate jitter, Fourier features or PDE residual is enabled in these commands.
Those should be separate ablations after this comparison works.

Boundary inputs use wall membership, distances to wall/inlet/outlet vertices,
vectors to inlet/outlet centroids, the prescribed mean inlet velocity, mass flow
and Reynolds number. Interior/outlet solution fields and WSS labels never enter
these inputs. Geometry-only retrieval chooses a training reference at the same
flow using centered-wall Chamfer distance, then transfers velocities by nearest
interior neighbors. It has no rotation registration and is a simple baseline.

The AB-GATr adapter uses the real pinned architecture but a local boundary-feature
interface and deterministic evaluation anchors. Its anchor counts and inputs
differ from the paper's experiment; **this is not an exact paper reproduction**.
Velocity is the only supported target for this adapter. Other output slots are
placeholders and are excluded from loss and metrics.

## Selection, final testing and artifacts

Training fits normalization on training samples only. Checkpoints are selected
exclusively by validation **group-macro relative velocity L2**. The group key is
the supplied parent, or the explicitly diagnostic group. Scores are first
computed per sample, averaged within each group, then averaged across groups.
Every flow is retained in the manifest even when `--condition` selects a fixed-flow
pilot. Train/validation/test identities and file hashes are recorded per run.

`best.pt` and `last.pt` are separate. The selected checkpoint is reconstructed and
its validation score checked before saving final metrics. Runs include configuration,
normalization, model/source provenance, per-case/per-group metrics, complete-cohort
training metrics and selected predictions in physical units. Metrics are currently
**point weighted**, not cell-volume or surface-area weighted: NPZ files do not
contain the necessary mesh quadrature weights.

The commands above do not evaluate the test set. After choices are frozen, evaluate
an existing neural checkpoint once without retraining:

```bash
python scripts/evaluate_benchmark.py --run-dir runs/gen_boundary_velocity_seed1234 --device cuda
```

The final evaluator revalidates the original manifest and reserves `final_test/`
exclusively; an existing final evaluation is refused. A fully prespecified training
run can instead use `--evaluate-test`, which evaluates the reloaded best checkpoint
once. The retrieval command also supports explicit `--evaluate-test`. These guards
prevent accidental reuse within a run; research discipline is still needed to
avoid repeatedly probing a test set through separately named runs.

Report individual parents and uncertainty across held-out parents, rather than
treating variants or flow conditions as independent subjects. Multi-seed runs,
parent-level confidence intervals, native mesh-weighted metrics and external
validation are later research requirements, not implemented statistical claims.

## Numerical and WSS limits

Mass flow `m` is conditioning, never viscosity. The legacy local constants are
`rho=1060 kg/m^3`, `mu=0.0035 Pa s`, `nu=mu/rho`. Characteristic diameter is recovered
as `D=Re*mu/(rho*U)` with `U` from the known inlet. These constants are recorded as
unverified legacy assumptions. Custom overrides are refused because stored Reynolds
numbers were built with those constants; independently sourced diameter/fluid
metadata must be recovered before changing them consistently.

PDE loss is off. It is rejected with velocity-only targets, augmentation or interior
subsampling because pressure is required and cached derivative stencils would no
longer match the cloud. These restrictions prevent a misleading physics run; they
do not establish that the retained residual is accurate on every geometry.

Do not launch the WSS claim experiment yet. Recover native solver WSS and surface
mesh/units, check the reconstructed labels against them, verify mesh convergence
and near-wall error, and then define a surface-area-weighted endpoint. `--targets all`
retains an exploratory Transolver path, but passing a synthetic smoke test does not
validate the real reconstructed WSS labels or establish clinical WSS prediction.

## October 6 support-selection follow-up

The parent comparison completed; the subsequent training-only anchor-order
diagnostic exposed capped-neighbor sensitivity. The verified nearest-support
intervention and its five-run protocol are described in the
[parent execution record](benchmarks/PARENT_EXPERIMENT_20261004.md). Its scientific
checkout is `/workspace/aneumo-wss_pooling_20261006`; the original completed
checkout `/workspace/aneumo-wss_parent_20261004` remains frozen.

The pipeline runs in tmux `aneumo_pooling_20261006`. To inspect it:

```bash
ssh -p 19758 -i ~/.ssh/id_ed25519 root@69.145.85.70
cat /workspace/aneumo-wss_pooling_20261006/runs/pooling_stage_20261006/stage_status.json
tail -n 5 /workspace/aneumo-wss_pooling_20261006/runs/pooling_stage_20261006/logs/fit.log
```

After prerequisite checks pass, `queue/status.json` tracks two learning-rate
screens and three fresh-seed confirmations. Completed comparison reports are
`queue/summary.json` and `queue/summary.md`. Both support policies use global
normalization and the same supervised-query sequences; this is not the deferred
inlet-speed normalization experiment. Do not edit source, configuration, input
proofs or original reference artifacts while the frozen pipeline is running.
Any failed gate halts the pipeline; there is no automatic retry or budget extension.

## October 7 matched-learning-rate attribution

The five-run support comparison completed at 55.90% selected validation velocity
error versus 61.34% previously. The selected learning rate differed between arms,
so three additional original-pooling confirmations at 3e-4 now isolate the support
comparison at the same learning rate. Tmux: `aneumo_matched_lr_20261007`.

```bash
cat /workspace/aneumo-wss_parent_20261004/runs/matched_lr_20261007/status.json
tail -n 5 /workspace/aneumo-wss_parent_20261004/runs/matched_lr_20261007/logs/confirm_seed2345_upstream_lr0.0003.log
```

The queue performs 20250 new optimizer updates across three seeds and writes
`summary.json` and `summary.md` after all three results pass validation. It uses
the original frozen scientific checkout; do not edit its source/configuration or
either historical reference's frozen artifacts while it runs.

The separate TRAIN-only constructed-batch ordering diagnostic is complete at
`/workspace/aneumo-wss_pooling_20261006/runs/batch_order_20261007/results.json`.
It found 2.21–10.96% prediction sensitivity through changed physical anchor sets;
remapped-anchor controls stayed below 3.047e-7 relative disagreement. Inlet-speed
normalization is deferred until an order-independent anchor-selection policy and
its global-normalization baseline are verified. The matched-LR attribution is
independent of this gate and cannot establish representation robustness.

## October 8 geometry anchors and matched normalization

Matched-LR attribution is complete: upstream at 3e-4 scored 57.89% selected
validation error versus nearest support at 55.90%. The remaining measured
row-order dependence comes from choosing evaluation anchors by row indices.
The new candidate is `configs/abgatr_geometry_fps.yaml`, in the separate remote
checkout `/workspace/aneumo-wss_geometry_20261008`.

The implementation and evidence are detailed in the
[parent execution record](benchmarks/PARENT_EXPERIMENT_20261004.md). Twenty-five
pinned-environment tests passed. The selector/inlet audit passed on all 72 allowed
TRAIN/VAL clouds. Before any new training, the frozen replay must also pass its
prespecified permutation, rotation, and raw-preprocessing checks.

The frozen pipeline has six fresh 6750-update runs: three with global velocity
scaling, then three with inlet-speed scaling, all at LR 3e-4. It creates a complete
global report before normalization and runs an exact-config CUDA preflight before
each phase. Each preflight's single optimizer update is discarded. The pipeline
has no automatic retry, LR search, or final-test evaluation.

The replay passed all 57 prescribed transformations, and the full implementation
and pipeline suites passed 57 tests. The global CUDA preflight passed. The queue
launched at 2026-10-08 00:40:52 UTC in tmux `aneumo_geometry_20261008`.
Inspect the persistent queue with:

```bash
cat /workspace/aneumo-wss_geometry_20261008/runs/geometry_stage_20261008/status.json
tail -n 5 /workspace/aneumo-wss_geometry_20261008/runs/geometry_stage_20261008/logs/global_seed2345_geometry_fps.log
```

Reports are `summary_global.json/.md` and `summary_persample.json/.md` in that
queue directory. Keep all sources, configs, helpers, protocols, and input proofs
frozen while it runs. Global retraining changes evaluation/checkpoint selection;
the training sampler stays unchanged. Inlet target scaling changes loss weighting.
Neither change establishes novel physics-informed learning or WSS accuracy.

The queue completed on October 8 at 09:57:11 UTC. Global scaling scored
56.87 ± 3.03% selected validation velocity error; inlet scaling scored
57.28 ± 2.14% and failed the predefined gate. Final-test parents remain reserved.
The global reruns did not reproduce identical learned weights, so their score
change versus the earlier index-based evaluator does not isolate evaluation at
fixed weights. See the [current development log](reports/development_log_20261008/development_log.pdf)
and completion verification in `runs/parent_followup_20261008/completion_snapshot/`.
