The largest absolute AB-GATr errors occur in faster flow away from the wall. The reported **108.4% nearest-wall relative error is real, but it corresponds to only 0.0119 m/s vector RMSE and 0.69% of total squared velocity error**. It should not be interpreted as evidence that the nearest-wall band dominates the global velocity failure.

This analysis uses saved predictions from `runs/remote_cluster_pilot_20261002/abgatr`: seed 1234, validation-selected **update 1000**, after a run that reached 2000 updates. These are selected-checkpoint predictions, not predictions from the final update. The cohort is the 24 already inspected historical validation geometries, cases 17–40 at mass flow 0.001, containing 720,000 sampled points. They form one historical validation group in the run manifest. They are not 24 independent patient tests. No data from the new 30-parent dataset are used, and no model is trained or re-evaluated here.

The complete machine-readable results, per-case metrics, group aggregates and hashes are in [spatial_diagnostics.json](../runs/pilot_analysis_20261004/spatial_diagnostics.json). The reproducible calculation is [analyze_saved_spatial_20261004.py](analyze_saved_spatial_20261004.py).

| Metric, equal weight per geometry | Saved trained AB-GATr | Zero-velocity baseline |
|---|---:|---:|
| Velocity relative L2 | 77.13% | 100.00% |
| Absolute vector RMSE | 0.0586 m/s | 0.0761 m/s |
| Speed-magnitude RMSE | 0.0446 m/s | 0.0761 m/s |
| Mean predicted speed | 0.0341 m/s | 0 |
| Mean reference speed | 0.0567 m/s | 0.0567 m/s |
| Mean angular error on eligible reference velocities | 44.6° | Undefined |

AB-GATr beats zero velocity in overall relative L2 on all 24 cases. Case errors range from 70.37% to 83.87%. Pooling squared errors over all points gives 77.18% relative L2 and a **40.4% reduction in squared error versus zero**, so the model has learned useful velocity structure. Its accuracy remains poor: reference mean speed is underestimated by about 40%, and the mean of the per-case 90th-percentile angular errors is 103.9°.

Angular errors are evaluated only where reference speed exceeds **0.05 × that case's mean inlet speed**. This threshold is approximately 0.00493–0.00496 m/s across cases. It admits 590,299 of 720,000 points (82.0%); AB-GATr has a defined predicted direction at all admitted points. Predicted speeds at or below 1e-12 m/s would have undefined direction and would be excluded and counted. The zero baseline therefore has no angular-error number; assigning it 0° or 90° would be misleading.

The table below uses six **per-case** nearest-wall-vertex-distance quantiles. Distance ranges shown are means of the case-specific bin edges, not shared global thresholds. Each bin contains 120,000 points in the pooled cohort. RMSE, relative L2 and angle columns are equal-case means; the last column is the region's share of pooled squared vector error.

| Distance quantile, mean edge range (mm) | Relative L2 | Vector RMSE (m/s) | Reference RMS speed (m/s) | Speed RMSE (m/s) | Mean eligible angle | Share of total squared error |
|---|---:|---:|---:|---:|---:|---:|
| Q1: 0–0.0315 | 108.4% | 0.0119 | 0.0111 | 0.0099 | 59.7° | 0.69% |
| Q2: 0.0315–0.0914 | 93.7% | 0.0277 | 0.0296 | 0.0219 | 48.3° | 3.74% |
| Q3: 0.0914–0.1756 | 90.6% | 0.0454 | 0.0501 | 0.0370 | 45.9° | 10.05% |
| Q4: 0.1756–0.3059 | 84.3% | 0.0651 | 0.0773 | 0.0509 | 45.6° | 20.61% |
| Q5: 0.3059–0.5054 | 77.8% | 0.0766 | 0.0986 | 0.0557 | 43.0° | 28.47% |
| Q6: 0.5054–2.2079 | 69.9% | 0.0868 | 0.1245 | 0.0653 | 35.0° | 36.45% |

The two quantiles farthest from the wall together contribute **64.9% of global squared vector error**. Q1 contributes only 0.36% of reference velocity energy; its small denominator makes relative error especially sensitive. Its poor relative score still matters if the endpoint depends on near-wall gradients, but these velocity metrics do not measure WSS accuracy or establish which region dominates WSS error.

For a separate fast-flow diagnostic, the “jet” proxy is the top reference-speed decile within each case. It is a speed threshold, not an anatomically segmented jet. It contains exactly 72,000 points here.

| Fastest 10% of reference points | Saved trained AB-GATr |
|---|---:|
| Relative L2 | 65.58% |
| Vector RMSE | 0.1003 m/s |
| Reference RMS speed | 0.1529 m/s |
| Speed RMSE | 0.0874 m/s |
| Mean reference / predicted speed | 0.1524 / 0.0673 m/s |
| Mean eligible angular error | 25.4° |
| Share of all reference velocity energy | 40.32% |
| Share of all squared vector error | 29.20% |

The jet proxy's mean speed is underestimated by about **56%**. Algebraically, squared vector error separates into squared speed-magnitude error plus a direction-mismatch term. Speed-magnitude error contributes **75.9% of pooled jet error**, versus 57.7% of pooled error over the full domain. This points to excessive attenuation of fast flow as a major failure, with substantial directional errors elsewhere. It does not identify the cause; optimization, input representation, context sampling and distribution shift remain competing explanations.

There is also a label-provenance item to inspect: 85,754 points (11.91%) have exactly zero reference velocity. Of these, 39,589 coincide exactly with wall vertices and 46,165 do not. The nearest band contains 39,600 zero-reference-speed points, or 33% of its points. Exact zeros away from sampled wall vertices deserve a check against extraction/interpolation and original CFD region definitions. These counts alone do not establish missing labels or invalid CFD, and no values have been removed or changed.

These findings support keeping the running context/centroid experiment focused on fast-flow amplitude, direction and global error, while reporting the near-wall absolute scale separately. A high nearest-wall percentage alone is insufficient grounds to increase near-wall loss weight. After the frozen comparison finishes, the same spatial breakdown can distinguish improved jet amplitude from a cosmetic change in low-speed relative error. Any claims about WSS need a separate gradient/traction evaluation.

Integrity checks: both checkpoint files match their training-recorded SHA-256 hashes; all 120 original input files and the historical split match the saved manifest; selected sample inventories and source-hash records agree across metadata; saved coordinates match source arrays exactly; saved targets match source velocities within float32 normalization round-trip tolerance. Recomputed per-case, six-bin and overall errors reproduce the saved metrics. Current SHA-256 hashes of metadata and all 24 prediction files are recorded in the JSON. The predictions had no saved training-time hashes, so this verifies their present consistency rather than independently proving that they were generated by the checkpoint. The evolving current checkout is not asserted identical to the historical training source.

All quantities are weighted by sampled points, not cell volumes or wall areas. Vector RMSE means `sqrt(mean(||predicted velocity − reference velocity||²))`; it is not per-component RMSE. Distance is to the original sampled wall vertices, not an exact continuous surface. This is a post hoc diagnosis of one previously inspected validation group, not a paper-performance or new-patient generalization claim.
