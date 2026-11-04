The current generalization benchmark uses verified three-way manifests, validation
checkpoint selection, and optional final testing. See
[BENCHMARK_RUNBOOK.md](BENCHMARK_RUNBOOK.md) for setup, smoke checks, current data
blockers, and the four comparison arms. Historical two-way splits do not establish
new-parent generalization.

October 4: [the context/centroid experiment](benchmarks/CONTEXT_EXPERIMENT_20261004.md)
completed all 15 runs; see [the results](benchmarks/CONTEXT_RESULTS_20261004.md).
The original author ancestry table has been recovered,
and a separate 30-parent dataset now has a frozen 18/6/6 parent split. Its final test
set has not been evaluated.

The [parent experiment execution record](benchmarks/PARENT_EXPERIMENT_20261004.md)
describes the completed comparison and its technical gates. A separate dataset now
excludes unused exported vertices using native volume-cell connectivity, and its
audit passes. Both Transolver fitting checks passed. AB-GATr passed after one
separately recorded check at the other planned learning rate; its failed first
attempt is preserved. The October 5 continuation finished all 21 neural runs plus
retrieval. Across three fresh seeds, selected validation parent-macro velocity
error was 86.37% for sampled-context Transolver, 81.29% for full-context Transolver,
and 61.34% for AB-GATr. These are six-parent development results, not WSS or final-test
scores. All six final-test parents remain reserved.

October 6: the five-run nearest-anchor pooling comparison completed. Selected
validation velocity error fell from 61.34% to 55.90% across three seeds, an 8.87%
relative reduction that missed the declared 10% gate. The corrected replay removed
the measured sensitivity to reordering identical physical anchors. The selected
learning rate also changed, so the full gain cannot be attributed to pooling alone.

The [development log](reports/development_log_20261008/DEVELOPMENT_LOG.txt),
[project-history PDF](reports/development_log_20261008/development_log.pdf), and
[LaTeX source](reports/development_log_20261008/development_log.tex) explain the
project's original WSS goal, the detailed methodological changes after family
leakage, and the verified status as of October 8.

October 7 completed: original pooling at the matched learning rate scored
57.89% versus 55.90% for nearest support. Of the previous 5.44 percentage-point
gain, 3.45 points came from learning rate and 1.99 from pooling at matched LR.
The ordering diagnostic found 2.21–10.96% changes in fixed-weight predictions
when row order changed physical anchors. October 8 completed: geometry-based
evaluation passed its prescribed stability checks. Three global-scale runs
scored 56.87 ± 3.03% and three inlet-scale runs 57.28 ± 2.14%. Normalization failed
its declared gate; global scaling remains the working reference. Fresh reruns
produced different weights, so the score shift versus the earlier evaluator is
not an exact fixed-weight comparison. Final-test parents remain reserved; see the
[execution record](benchmarks/PARENT_EXPERIMENT_20261004.md).

### Historical reconstruction and overfit checks

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy torch pyyaml pyvista scipy meshio matplotlib
bash scripts/setup_pod.sh
python scripts/validate_wss_poiseuille.py
python scripts/overfit_gate.py --model both --sample 1_m0.0035 --iters 40000
```
