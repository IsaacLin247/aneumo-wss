# Remote diagnostic training started October 2, 2026

**Completion verified October 4:** all four arms finished successfully on October
2 at 15:34 UTC (10:34 a.m. Chicago time). Artifacts are backed up locally under
`runs/remote_cluster_pilot_20261002/`. See
[the results and next-step analysis](PILOT_RESULTS_20261004.md).

The comparison queue started at **14:51:37 UTC (09:51:37 America/Chicago)** on
`root@69.145.85.70`, SSH port `19758`. It runs independently of the SSH connection
inside tmux session `aneumo_pilot_20261002`.

Remote checkout: `/workspace/aneumo-wss_20261002`.
Remote outputs: `/workspace/aneumo-wss_20261002/runs/cluster_pilot_20261002`.
Hardware: one NVIDIA RTX 4090, 24,564 MiB.
Environment: isolated `.venv-abgatr`, Python 3.11.13, PyTorch 2.5.1+cu124,
NumPy 1.24.4 and the pinned AB-GATr/GATr/LaB-GATr dependencies. The resolved
environment is recorded remotely in `setup_logs/environment.lock.txt`.

## Scope

This is a **two-cohort developmental velocity experiment**, not a certified
new-parent benchmark. Authoritative ancestry is still unavailable. The historical
cohorts are cases 1–16 for training and cases 17–40 for validation. The latter were
already inspected in previous experiments and are explicitly repurposed as
validation. There is **no independent final test**.

The full 120-file inventory was transferred and its SHA-256 inventory digest
matched the local snapshot:
`9f37b7137bd0a840778dc9a50ff0ce829106c10a6c290e0694d4d73435361f99`.
All three flow conditions remain assigned to their geometry's cohort; this pilot
loads only mass flow `0.001`. The separate `aneumo_two_cluster_pilot` manifest kind
cannot pass the strict three-partition parent-benchmark loader.

The saved historical split's note says Chamfer threshold 0.08. A fresh audit found
that its 16/24 grouping matches the current code at 0.10, whereas 0.08 produces
three clusters. The pilot preserves the historical cohorts and explicitly marks
that old threshold note as unverified; it does not use cluster count as ancestry.

## Queue and verification

The sequential queue is retrieval, plain Transolver, boundary-informed Transolver,
then the upstream AB-GATr adapter. Each neural run uses 2,000 optimizer updates,
validation every 200 updates, seed 1234 and 4,096 sampled training interior points
plus the complete wall cloud. Validation uses the full clouds. The task is velocity
only, without PDE loss, augmentation or final-test evaluation.

Before launch, all 64 existing tests and eight pilot-specific tests passed on the
remote environment. The real AB-GATr CUDA forward/backward/rotation check passed.
Each neural configuration passed full forward checks on the largest training
and validation clouds (44,800 and 44,548 nodes), plus a backward check with 4,096
interior and 14,800 wall points. Peak allocated memory was:

| Configuration | Peak allocated GPU memory |
| --- | ---: |
| Plain Transolver | 1.465 GB |
| Boundary-informed Transolver | 1.467 GB |
| AB-GATr | 17.418 GB |

These are capacity checks, not accuracy or throughput claims. At the last launch
verification, retrieval and plain Transolver (2,000 updates) had completed with
exit code zero, boundary-informed Transolver was running, and AB-GATr was queued.
Consult live status rather than treating this snapshot as the final completion
state. Queue PID at launch was 3511.

## Monitor

```bash
ssh -p 19758 -i ~/.ssh/id_ed25519 root@69.145.85.70 \
  'cat /workspace/aneumo-wss_20261002/runs/cluster_pilot_20261002/status.json'

ssh -p 19758 -i ~/.ssh/id_ed25519 root@69.145.85.70 \
  'tail -n 12 /workspace/aneumo-wss_20261002/runs/cluster_pilot_20261002/logs/plain.log'
```

Change `plain.log` to `boundary.log` or `abgatr.log` to inspect another arm after
it starts. `status.json` records queued/running/complete/failed states, process IDs,
exact commands and exit codes. The queue continues to later independent arms if
one fails, and its final status reports any failures.

Per-run outputs include `pilot_manifest.json`, loaded file hashes, source provenance,
configuration, best/last checkpoints, validation-selected predictions and metrics.
The strict final-test evaluator intentionally does not accept these pilot runs.
Existing historical experiments and the parent-benchmark API were not replaced.

To retrieve completed results without changing the remote job:

```bash
rsync -az -e 'ssh -p 19758 -i /home/isaaclin/.ssh/id_ed25519' \
  root@69.145.85.70:/workspace/aneumo-wss_20261002/runs/cluster_pilot_20261002/ \
  runs/remote_cluster_pilot_20261002/
```
