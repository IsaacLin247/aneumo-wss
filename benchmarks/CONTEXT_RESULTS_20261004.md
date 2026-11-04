# Completed context experiment — October 4, 2026

All 15 preregistered runs completed successfully: five arms, three seeds, 2,000 optimizer updates per run. Training finished at 22:11:44 UTC (17:11:44 Chicago), after approximately 2 hours 23 minutes. Automatic frozen-weight analysis also completed. No training or analysis process remained when checked; the GPU was idle.

The changes reduce input-context sensitivity and improve training fit, but do not establish a consistent validation improvement. AB-GATr remains the strongest learned reference. These are development results on one training parent and one repeatedly inspected validation parent, at one flow condition. They are not final-test, new-patient-population, or WSS results.

## Completed results

Mean relative velocity L2 error across three optimization seeds, expressed as a percentage. Lower is better; a zero-velocity field scores 100%. Best validation includes initialization as an eligible checkpoint. Final metrics use update 2,000.

| Arm | Best validation | Final validation | Final training | Initialization selected |
| --- | ---: | ---: | ---: | ---: |
| Original boundary Transolver | 94.29% | 98.82% | 27.54% | 2/3 |
| Fixed centroid only | 94.79% | 97.39% | 27.95% | 1/3 |
| Full input only | 95.04% | 99.59% | 22.13% | 2/3 |
| Full input + fixed centroid | 94.84% | 97.25% | 22.66% | 1/3 |
| AB-GATr reference | 76.40% | 78.16% | 42.84% | 0/3 |

Six of the twelve Transolver runs selected the untrained initialization. AB-GATr selected trained checkpoints in all three seeds; its selected validation scores were 76.51%, 75.72%, and 76.96%. Different architectures retain different learning rates and computational costs, so this is a reference comparison rather than a tuned architecture ranking.

## Did the proposed correction work?

For full input plus a fixed centroid, final training error fell from 27.54% to 22.66%, but final validation error changed only from 98.82% to 97.25% on average. Its selected-best validation mean was slightly worse than the control: 94.84% versus 94.29%.

The paired final-validation changes were -2.37, +2.75, and -5.06 percentage points for seeds 1234, 2345 and 3456, respectively; negative means improvement. One seed became worse. None of the three changed Transolver arms beat the original control at the final update in all three seeds. The frozen requirement for a consistent validation benefit is not met. These three seeds characterize optimization variation, not uncertainty over independent anatomy populations.

## What the mechanism check established

At final weights, all arms were evaluated on identical 4,096 query points in each of the 16 historical training geometries. Input context and coordinate center were explicitly crossed. The analysis verified the saved artifacts and query order; it loaded no new-parent final-test samples.

With the coordinate center held fixed, the mean norm of the prediction change between sampled and full inputs, divided by the true query-velocity norm, was 16.09% for the original control, 10.48% for full-input training, 12.34% for full-input/fixed-centroid training, and 2.50% for AB-GATr. These sensitivity values are not prediction-error scores. Both full-input arms reduced this sensitivity in each seed, but sensitivity reduction alone did not improve validation reliably. Directly changing the centroid at frozen weights had much smaller effects than changing the input population on this cohort.

## Next step

Use the prepared 30-parent dataset for a training/validation comparison with original Transolver and AB-GATr as references, retaining full-input training as an explicitly experimental ablation. The fixed 18/6/6 parent split contains 54/18/18 geometries. No model has yet been trained or evaluated on that new cohort, and its final test remains untouched. Check its GPU memory requirements before launch. These results do not justify calling the context correction a new method or a generalization gain.

## Evidence

- `runs/context_factorial_20261004_records/`: completed status, per-run results/configs/logs/metadata, and independently computed aggregates.
- `runs/context_factorial_analysis_20261004/`: completed same-query analysis and paired contrasts.
- `runs/context_factorial_20261004_local/control_parity.json`: original-control exact weight and logged-trajectory reproducibility.
- Remote immutable run directory: `/workspace/aneumo-wss_context_20261004/runs/context_factorial_20261004/`.
- Full checkpoint/prediction artifacts remain on the remote host; the local snapshot contains run records and mechanism analysis, plus the previously backed-up control checkpoint.
