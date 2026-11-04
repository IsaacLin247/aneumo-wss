# Fresh research workspace

**Updated direction:** the [reviewer reassessment](../reviewer_reassessment/README.md) now recommends a bounded pilot on measurement-compatible geometry–flow compensation and its effect on normalized sac shear. Begin with its ten-working-day decision gate. Only current files and four H100 GPUs are confirmed resources. The earlier correction proposal described below is retained as a fallback, not as an experiment already performed.

This directory starts the new investigation. It contains no transferred experiments, model weights, or claimed results. Prior code and outcomes are preserved in [the legacy snapshot](../legacy/README.md), and the literature review in the parent directory guides the scientific decision.

The proposed initial question is whether errors in specified aneurysm-sac wall-shear measurements can be detected and corrected economically on previously unseen anatomies. A conventional, validated error-estimation pilot should precede a learned implementation. Neither novelty nor publication is established by this folder's creation.

Start by freezing the measurement definitions, independent parent splits, physical constants and boundary conditions. Build solver-native wall-stress and mesh-refinement references for a small development panel. Reproduce simple forward/retrieval baselines, then compare measurement-specific error estimation with ordinary residuals and uncertainty estimates. Measure total cost against coarse CFD, fixed solver iterations, and CFD initialized by a neural prediction before committing to amortized adjoints.

For implementation, create distinct `src/`, `configs/`, `manifests/`, `experiments/`, and `results/` directories as they become necessary. Each experiment should record its configuration, source commit/hash, input-data and split hashes, physical constants, mesh/solver settings, seed, checkpoint, per-parent predictions, and timing. Keep final test parents untouched until the analysis is locked. Data and large artifacts should be stored locally with explicit manifests and suitable ignore rules.

Port only the specific legacy components required for a verified baseline. Fix the known viscosity/flow interpretation and evaluation issues in the port, then document the change. Do not execute old queue scripts inside `legacy/snapshot/` or copy historical scores into the new results directory.
