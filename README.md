# aneumo-wss

Wall-shear-stress (WSS) prediction on the Aneumo cerebral-aneurysm CFD dataset, redirected
per mentor (Sifan Wang) feedback: **data audit + visualization first, DeepONet → Transolver,
then a physics-informed track with PDE-consistent non-dimensionalization.** Two tracks:
data-driven (Phases A–D) fully clean before physics (Phases E–F).

Dataset: `SAIS-Life-Science/Aneumo` (HF, `cc-by-nc-nd-4.0`, kept local, **not** redistributed).
40 geometries × 8 flow conditions, steady incompressible OpenFOAM CFD (`p`, `U` only — **WSS
is derived, not shipped**; see `audit/DATA_AUDIT.md`). ρ=1060 kg/m³, μ=0.0035 Pa·s, Re 105–472.

## Layout
- `src/` — `aneumo.py` (data access, geometry, Reynolds), `wss.py` (derived WSS)
- `scripts/` — phase entry points (`audit_inventory.py`, `audit_figures.py`, …)
- `audit/` — Phase A deliverables: `DATA_AUDIT.md`, `figures/`, CSVs, `vtk_samples/`
- `configs/`, `runs/`, `reports/` — later phases
- `data/` — symlink to the extracted Aneumo tree (gitignored; regenerate locally)

## Environment
CPU-only local (no NVIDIA GPU). `python -m venv .venv && .venv/bin/pip install numpy pyvista
matplotlib scipy meshio pandas`. Fixed seed lives in one place (later phases). GPU needed from
Phase C (Transolver) — provision a RunPod box.

## Status
Phase A (audit + figures) complete — see `audit/DATA_AUDIT.md`. Blocked on the WSS-source
decision before the physics track (§5 there).
