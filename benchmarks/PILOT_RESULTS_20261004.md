# Diagnostic pilot results, verified October 4, 2026

All four queued arms completed successfully with exit code zero. The queue ran
from October 2, 14:51:37 UTC to 15:34:00 UTC (09:51–10:34 a.m. Chicago time), about
42 minutes. All three neural models completed 2,000 optimizer updates. The server
was idle when checked on October 4. The earlier intermittent utilization occurred
during training; the later sustained zero utilization reflects completed work.

The complete 174 MB run directory, including predictions and checkpoints, is now
backed up at `runs/remote_cluster_pilot_20261002/`. The SHA-256 hashes of all six
neural best/last checkpoints match their recorded completion metadata. Follow-up
diagnostics are at `runs/pilot_analysis_20261004/`; original training artifacts were
not modified. No new training was started during this analysis.

## What the results show

Metric: mean per-geometry relative velocity L2, expressed as a percentage. Lower
is better. A predictor returning zero velocity has 100% error here; these numbers
are not classification accuracy. There are 16 training geometries and 24 validation
geometries, one mass-flow condition (`0.001`), one optimization seed, no authoritative
parent ancestry and no independent test set. These are developmental results.

| Model | Best validation error | Selected update | Validation after update 2,000 | Full-cloud training error at update 2,000 |
| --- | ---: | ---: | ---: | ---: |
| Geometry retrieval | 143.00% | Not trained | Not applicable | Not applicable |
| Plain Transolver | 108.19% | **0** | 132.25% | 35.53% |
| Boundary-informed Transolver | 92.03% | **0** | 101.54% | 30.23% |
| Upstream AB-GATr adapter | **77.13%** | **1,000** | 77.63% | 40.79% |

Both Transolvers selected initialization as their best validation checkpoint.
Their 108.19% and 92.03% selected scores therefore cannot be credited to learned
generalization. Training did fit the training cohort: the final checkpoints reach
35.53% and 30.23% training error, while validation remains poor. AB-GATr's selected
checkpoint has 43.44% training error and 77.13% validation error; the table's final
training column intentionally uses its update-2,000 checkpoint instead.

AB-GATr improved from 99.94% initial validation error to 77.13% and was relatively
flat after about 800–1,000 updates. It is the strongest learned reference in this
pilot, but the absolute error remains large. The adapter uses local inputs and
anchor settings, not the paper's exact experiment. Learning rates also differ
(Transolver 1e-3; AB-GATr 1e-4), so this is not a tuned architecture superiority
claim. Training plus in-run evaluation took roughly 1.8, 6.7 and 33.6 minutes for
plain Transolver, boundary Transolver and AB-GATr, respectively.

Additional fixed references give 100.00% for zero velocity, 113.39% for the global
training mean velocity vector, and 155.93% for a uniform vector equal to the known
inlet velocity. These establish scale, not competitive CFD surrogate baselines.

![Pilot validation curves and input-density diagnostic](pilot_results_20261004.png)

## A concrete input-resolution problem

Training uses 4,096 interior points plus the whole wall; evaluation uses 30,000
interior points plus the whole wall. On case 13, this changes the wall fraction
from about 78% to 33% of input tokens. The centered coordinate frame also changes
because it currently uses the centroid of the selected interior points.

To check whether this affects predictions, I loaded the frozen final checkpoints
and evaluated two input contexts on **the same 4,096 scored query points** in each
training geometry. The same train-fitted normalization and labels were used, with
no optimizer steps. The subsample was deterministic (NumPy seed 9151), and models
were in evaluation mode.

| Model | Sampled input context | Full input context, same scored queries |
| --- | ---: | ---: |
| Plain Transolver | 22.48% | 35.71% |
| Boundary-informed Transolver | 22.17% | 30.51% |
| AB-GATr adapter | 41.07% | 40.95% |

The Transolver predictions are materially sensitive to the changed input context.
This is not an artifact of scoring different point subsets. The experiment does
**not** isolate token-density weighting from centroid shifts, and AB-GATr's anchor
locations also change with its available point cloud. It does not prove this
mechanism explains the entire validation gap. AB-GATr's error was stable across
these two contexts in this check.

## Recommended next experiment

1. **Isolate and remove the train/evaluation context mismatch.** Use a fixed
   geometry reference centroid, computed before loss-point sampling. For
   Transolver, test full geometry as model input while sampling only supervised
   loss locations. Preserve the same full-resolution validation clouds and metric.
   Check GPU memory before running the full-context backward pass.

2. **Run a controlled boundary-Transolver ablation.** Cross two choices: current
   sampled versus fixed geometry centroid; sampled versus full model-input
   context. Keep the training budget, initialization seed, physical inputs and
   loss sampling otherwise fixed. First verify numerical behavior with one seed,
   then repeat promising comparisons with three seeds. Require improvement after
   learning relative to initialization and the zero predictor, and reduced
   same-query context sensitivity. Seed repeats measure optimization variability;
   they cannot substitute for additional independent parents.

3. **Keep AB-GATr as the learned reference and examine spatial failure.** Compare
   velocity magnitude and direction, high-speed jets and near-wall regions. Its
   selected checkpoint's error in the nearest-wall distance quantile is about
   108%, versus about 70% in the farthest quantile. Low near-wall target speeds can
   inflate relative error, so also inspect absolute errors and reference speeds.
   Do not infer WSS accuracy from the present bulk-velocity score.

4. **Recover ancestry and expand independent geometry coverage in parallel.**
   Obtain the original geometry-to-parent mapping and enough independent parents
   to freeze meaningful train/validation/test groups. Existing cohorts have been
   repeatedly inspected. Their scores support development, not a final
   generalization or SOTA claim. More iterations on the same small cohort do not
   supply this missing evidence.

5. **Cache geometry computations after input semantics are fixed.** Distances to
   wall/inlet/outlet are rebuilt on CPU every step. Cache geometry-only quantities
   and gather the exact sampled indices; preserve ordering, precision and random
   sampling. Do not silently cache the current centered features using a different
   centroid. Include preprocessing cost in future runtime comparisons.

WSS remains a later stage: verify native solver labels, units and mesh convergence
before treating reconstructed WSS as a trustworthy method-development endpoint.
The immediate research hypothesis is improved sensitivity to discretization and
geometry transfer. Its novelty and effect on independent-parent performance are
still unestablished.

## Evidence files

- `runs/remote_cluster_pilot_20261002/status.json`: completion and exit codes.
- Each arm's `result.json`, `log.csv`, `run_metadata.json` and `config.json`:
  selection, curves, hashes and executed settings.
- `runs/pilot_analysis_20261004/checkpoint_diagnostics/summary.json`:
  verified-final-checkpoint full/sampled training comparisons and per-case data.
- `runs/pilot_analysis_20261004/simple_baselines.json`: fixed reference predictors.
- `runs/pilot_analysis_20261004/summary.json`: compact verified comparison.
- `benchmarks/pilot_results_20261004.svg`: vector version of the figure.
