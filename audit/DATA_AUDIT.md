# DATA_AUDIT.md — Aneumo dataset (Phase A)

Audit of the Aneumo cerebral-aneurysm CFD dataset before any modeling, per mentor
mandate. Reproduce with `python scripts/audit_inventory.py` and
`python scripts/audit_figures.py` (CPU-only, ~5 s total). All numbers below come from
`audit/{inventory_counts,reynolds,field_stats}.csv` and `audit/summary.json`.

## 0. Headline findings (read this first)

1. **WSS is NOT in the dataset.** Every VTK region file (`wall/inlet/outlet.vtp`,
   `internal.vtu`) carries exactly two PointData fields: `p` and `U`. The `.npy`
   arrays are 7-column `[x,y,z,p,u,v,w]`. There is **no wall-shear-stress field
   anywhere** — not on the wall, not in the mesh. **WSS must be derived** from the
   near-wall velocity gradient. This contradicts the project premise that "WSS labels
   we produced" already exist as an asset; on this disk they do not. See §5 — this is a
   decision that gates the whole WSS track.
2. **The data is Aneumo's own OpenFOAM CFD**, stored twice (VTK + npy). I found no
   separate "CFD we generated ourselves" tree and no 4.4%-validation artifact on disk.
   If those exist, they are in another location (see §5).
3. **Reynolds number ranges 105 → 472** across the 320 samples (mean 292, median 304) —
   all laminar, steady, well-posed. Previously unknown; it sets problem difficulty.
4. **Mesh scale is ~130k–288k nodes per sample, NOT million-scale.** Wall nodes are
   **7.0k–14.8k** (mean 10.4k), not the ~87k previously believed (off by ~8×).

## 1. Per-sample inventory (A1)

**40 geometries × 8 flow conditions = 320 samples.** Flow condition
`m ∈ {0.001, 0.0015, 0.002, 0.0025, 0.003, 0.0035, 0.00375, 0.004}`; the same mesh is
reused across `m` within a case (node counts identical across `m`).

Node counts across the 40 cases (min / mean / max):

| region | min | mean | max |
|---|---|---|---|
| total | 130,783 | 199,806 | 287,622 |
| interior | 122,125 | 187,673 | 271,157 |
| wall | 6,981 | 10,359 | 14,800 |
| inlet | 551 | 761 | 1,064 |
| outlet | 884 | 1,011 | 1,205 |

On-disk `.npy` size: **7.3–16.1 MB per sample** (~15 GB for all 40 cases extracted).
The Gmsh volume `.msh` per case is finer (~20 MB) but the CFD point cloud we have
fields on is the ~130–290k-node set above.

### Fields and units (stated explicitly)

| quantity | symbol | column | units | notes |
|---|---|---|---|---|
| coordinates | x,y,z | 0–2 | **m** | domain ≈ 8–12 mm span |
| pressure | p | 3 | **kinematic, m²/s²** (p/ρ) | physical **Pa = ρ·p**, ρ=1060; outlet p≡0 (reference) |
| velocity | u,v,w | 4–6 | **m/s** | |
| speed | \|v\| | — | m/s | derived |
| **WSS** | — | — | **Pa (derived)** | **not in dataset; computed from ∂u/∂n** |

Representative field statistics (case 1, m=0.0035, Re=412):

| field | region | min | max | mean | std |
|---|---|---|---|---|---|
| \|v\| (m/s) | interior | 0 | 0.718 | 0.232 | 0.188 |
| \|v\| (m/s) | inlet | 0.4354 | 0.4354 | 0.4354 | ~0 (plug) |
| \|v\| (m/s) | wall | 0 | 0 | 0 | 0 (no-slip ✓) |
| p (Pa) | interior | −169 | 385 | 100 | 76 |
| p (Pa) | outlet | 0 | 0 | 0 | 0 (reference ✓) |

Full per-field/region/sample tables: `audit/field_stats.csv`.
**BC sanity (all pass):** wall U≡0 (no-slip), outlet p≡0 (traction-free reference),
inlet U ≈ uniform plug (std ~1e-7 m/s).

## 2. Reynolds audit (A2)

`Re = ρ·U·D/μ`, ρ=1060 kg/m³, **μ=0.0035 Pa·s** (fixed physiological blood; confirmed
`m` is NOT viscosity), D = equivalent-area inlet diameter, U = mean inlet speed.

- **Inlet speed is exactly linear in m: U = 124.4·m m/s** (verified all 8 conditions).
- **Inlet diameter D = 3.11–3.51 mm** across cases (mean 3.35 mm).
- **Re range: 104.7 (case 36, m=0.001) → 471.7 (case 9, m=0.004)**, mean 292, median 304.
- My Re for case 1/m=0.0035 = **411.7**, matching the prior hand-computed 412 (validation).

Distribution: `audit/figures/reynolds_hist.png`. Per-sample table: `audit/reynolds.csv`.
Re is driven ~5× more by `m` (8× span) than by geometry (D varies only ±6%).

## 3. Visualization (A3)

Headless matplotlib point-cloud renders (no ParaView/display needed); fixed colorbars
with the numeric range printed on every panel. Two samples spanning the Re range, each
with |v| on an axial cut, pressure on that cut, wall pressure, and provisional wall WSS:

- **Low-Re:** `audit/figures/sample_LOW_Re_case36_m0.001.png` (Re 105, U 0.099 m/s)
- **High-Re:** `audit/figures/sample_HIGH_Re_case9_m0.004.png` (Re 472, U 0.500 m/s)

What they show:
- Clear vessel-plus-sac morphology; an offset high-speed core with |v|→0 at the wall.
- **WSS is high on the parent vessel and low inside the aneurysm sac** — the
  clinically expected pattern, and a strong sanity check on the provisional WSS.
- WSS magnitude scales with flow: median **1.13 Pa** (Re 105) → **4.36 Pa** (Re 472);
  p99 6.6 → 20.4 Pa. Physiologically reasonable for cerebral vessels.

**VTK export / ParaView:** raw VTK for both samples is staged under
`audit/vtk_samples/`; all files (including the polyhedral `internal.vtu`) open with the
standard VTK ≥9 reader that ParaView uses — confirmed programmatically (pyvista reads
each and reports the `{p, U}` fields). The old note that `internal.vtu` is unreadable is
stale (that was an older meshio; VTK/pyvista read it fine, 168,560 pts = npy rows).

## 4. Anomalies

- **No NaN/Inf** in any field across the representative subset (5 cases × 2 conditions).
- **"Dead"/near-stagnant regions: 12–21% of interior nodes below 1% of inlet speed**,
  concentrated in the aneurysm sac. This is **physiological** (slow recirculation in the
  sac — the low-WSS region of clinical interest), not a data defect, but it matters for
  modeling: a global velocity metric is dominated by the fast core, so **near-wall and
  in-sac error must be reported separately** (aligns with the mandated distance-to-wall
  binning).
- **Provisional-WSS tail artifact:** the LSQ near-wall gradient produces a few extreme
  outliers (max ~4×10⁴ Pa vs median ~1–4 Pa) where a wall node's interior neighborhood
  is nearly coplanar/too close. Bulk (median/p90/p99) is physical; the max is a
  numerical artifact. **This is exactly why the mentor mandates validating the gradient
  scheme against an analytic Poiseuille solution before trusting any WSS number
  (Phase F).** The provisional estimate here is for audit characterization only.

## 5. Decisions this audit surfaces (need mentor input before the WSS track)

1. **WSS provenance.** No WSS labels exist on disk. Either (a) point me at the
   "WSS labels we produced" if they live elsewhere, or (b) confirm I should **generate
   them** as ground truth — and if so, by which definition: OpenFOAM's `wallShearStress`
   function object re-run on the cases (most authoritative), or a mesh-based
   Green-Gauss/LSQ reconstruction from the shipped `U` field (no re-solve, but must be
   Poiseuille-validated first). All downstream WSS-error numbers depend on this choice.
2. **"CFD we generated" + 4.4% validation.** Not found on disk; the data audited here is
   Aneumo's own CFD. Confirm whether a separate generated-CFD tree exists to point at.
3. **Compute.** No local NVIDIA GPU (Intel Arc iGPU; `torch.cuda` False) and both prior
   RunPod pods are now offline. Phase A/B are CPU-fine; Transolver training (C–D) needs
   a GPU box. Please provision one (a fresh RunPod like before works) before Phase C.

Node counts, Re, and units are settled; the WSS-source decision (#1) is the one real
blocker for the physics track.
