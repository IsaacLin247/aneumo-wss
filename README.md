# aneumo-wss

Wall-shear-stress (WSS) prediction on the Aneumo cerebral-aneurysm CFD dataset, using
**Transolver** (Wu et al., ICML 2024) with a DeepONet baseline, redirected per mentor
(Sifan Wang) feedback: **data audit + visualization first, DeepONet → Transolver, then a
physics-informed track with PDE-consistent non-dimensionalization.** Two tracks run in
order: data-driven (Phases A–D) fully clean before physics (Phases E–F).

## ⚠️ Data policy (read first)
The **code is MIT-licensed** (see `LICENSE`). The **Aneumo dataset**
(`SAIS-Life-Science/Aneumo`) is **`cc-by-nc-nd-4.0`** — non-commercial, no derivatives,
no redistribution. **No dataset content is included here** — not the raw CFD, not the
downsampled point clouds, not the generated WSS labels. You regenerate everything locally
from the source (`scripts/setup_pod.sh` pulls one archive from HuggingFace, extracts the
cases, then runs `generate_wss.py` + `make_working_set.py`). The small figures under
`audit/figures/` are low-resolution, transformative visualizations shown for discussion.

## What's here
- **Phase A — data audit** (`audit/DATA_AUDIT.md`): 40 geometries × 8 flow conditions;
  the dataset ships only `p, U` (**WSS is derived, not shipped**); **Re 105–472**; wall
  nodes 7–15k (not million-scale); clean BCs. Figures for low-/high-Re cases.
- **WSS ground truth** (`src/wss.py`, `audit/WSS_AUDIT.md`): derived from the near-wall
  velocity gradient via a **2nd-order least-squares reconstruction, validated against
  analytic Poiseuille to 0.00% median error** (`scripts/validate_wss_poiseuille.py`).
  QA: parameter-stable, cross-checked against a normal finite-difference (r=0.97),
  near-linear with flow, spatially smooth, physiological (all < 60 Pa).
- **Phase B — downsampling** (`src/downsample.py`): uniform-random interior + dense wall,
  verified distribution-preserving.
- **Phase C — models** (`src/models.py`): Transolver (Physics-Attention, ~2.46M params)
  and a DeepONet baseline behind one `build_model` flag, on a shared loader/normalization/
  metrics (`src/dataset.py`, `src/train_dd.py`).
- **Phase D — data-driven gates** (`scripts/overfit_gate.py`): single-sample overfit gate
  first, then generalization + Transolver-vs-DeepONet with distance-to-wall binned error.
- Physics track (E–F) and the full report (G) follow.

## Layout
- `src/` — `aneumo.py` (data access, geometry, Reynolds), `wss.py` (derived WSS),
  `downsample.py`, `dataset.py`, `models.py`, `train_dd.py`
- `scripts/` — `audit_inventory.py`, `audit_figures.py`, `audit_wss.py`,
  `validate_wss_poiseuille.py`, `generate_wss.py`, `make_working_set.py`,
  `overfit_gate.py`, `setup_pod.sh`
- `audit/` — `DATA_AUDIT.md`, `WSS_AUDIT.md`, figures, aggregate CSVs
- `configs/` — `transolver.yaml`, `deeponet.yaml`

## Reproduce
```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy torch pyyaml pyvista scipy meshio matplotlib
bash scripts/setup_pod.sh          # pulls Aneumo from HF, builds WSS labels + working set
python scripts/validate_wss_poiseuille.py
python scripts/overfit_gate.py --model both --sample 1_m0.0035 --iters 40000
```

## Method notes
- Physics (Navier–Stokes residual, PDE-consistent non-dimensionalization) is deferred to
  the physics track — data normalization ≠ non-dimensionalization.
- WSS is computed, not shipped; the gradient scheme is Poiseuille-validated before use.
- The velocity metric is reported as the full-vector rel-L2 (direction-aware), with the
  `|v|` magnitude rel-L2 as a secondary view.
