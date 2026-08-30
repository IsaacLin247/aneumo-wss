# Data-augmentation literature review: for WSS / flow prediction on aneurysm point clouds

Goal: pick augmentations that (a) are *physically valid* for our task, predict velocity
**v** (vector), pressure `p` (scalar), and `|WSS|` (scalar) from a geometry point cloud +
Reynolds number, and (b) reduce the train to unseen-geometry gap. Two literatures matter:
generic **point-cloud augmentation** and **PDE-symmetry augmentation**; a third
(SE(3)-**equivariant architectures**) tells us which symmetries to respect.

## 1. Key sources
- **Lie Point Symmetry Data Augmentation (LPSDA)**, Brandstetter et al., 2022
  (arXiv:2202.07643, code: github.com/brandstetter-johannes/LPSDA). Derives augmentations
  from a PDE's Lie point symmetry group (translation, rotation, scaling, Galilean,
  reflection); tested on Navier to Stokes and others; reports up to an **order-of-magnitude**
  improvement in sample complexity. Core idea: a symmetry maps one valid solution to
  another, so it manufactures physically exact new training pairs.
- **Point-cloud augmentation survey**, Zhu et al., 2023 (arXiv:2308.12113). Taxonomy of
  basic ops (rotation, scaling, translation, jitter, point dropout/resampling) and
  advanced ones (PointMixup, PointAugment, cut/mix). Notes augmentation matters *more* for
  point clouds than images because datasets are small and low-diversity, exactly our case
  (7 to 40 geometries).
- **SE(3)-equivariant hemodynamics / WSS on artery walls**, Suk et al., 2022/2024
  (arXiv:2212.05023). Directly our problem: estimate WSS on vessel walls. Builds rotation/
  translation **equivariance into the architecture**, reaches ~7.6% directional-WSS error,
  and argues equivariant models give more faithful flow reconstructions and better data
  efficiency than non-equivariant ones. Takeaway for us: the symmetry is real and worth
  respecting; augmentation is the architecture-agnostic way to get it (works with
  Transolver unchanged), at the cost of only *approximate* equivariance.

## 2. The incompressible Navier to Stokes symmetries, specialized to our labels
Under a transform of coordinates, how do our three targets transform? (v is a vector,
p and |WSS| are scalars.)

| Symmetry | coords x | velocity v | pressure p | \|WSS\| | Exact? | Use here |
|---|---|---|---|---|---|---|
| **Rotation/reflection O(3)** | `Rx` | `Rv` | `p` | unchanged | **exact** | **primary** |
| Translation | `x+a` | `v` | `p` | unchanged | exact | minor (norm absorbs) |
| Re-preserving scaling | `λx` | `v/λ` | `p/λ²` | `/λ` | exact (Re fixed) | optional/secondary |
| Galilean boost | `x+ct` | `v+c` | `p` | changes | exact for eqns | **NO**, breaks no-slip wall |
| Point subsample / dropout | subset | | | | (not a symmetry) valid | **yes** (robustness + sensor study) |
| Coord jitter (small) | `x+ε` | ≈ | ≈ | ≈ | approx | light regularizer |
| PointMixup / field mixing | mix two | mix | mix | mix | **invalid** (mix of 2 solutions ≠ solution) | **NO** |

Why rotation is the big win: it is an **exact** symmetry, and because `|WSS|` and `p` are
scalars they are simply invariant while `v` co-rotates. So one geometry becomes a
*continuum* of valid oriented training samples at zero labeling cost, the single most
effective lever against shape overfitting on a 7 to 40-geometry set, and it instills
approximate rotation-equivariance (the property the SE(3) artery-WSS work builds in
explicitly) without touching the Transolver architecture. Crucially it must be applied
**consistently**: the same random `R` rotates the input coordinates *and* the velocity
target; `p` and `|WSS|` are left unchanged.

Galilean boost is excluded because our walls are fixed with no-slip (`v=0`); adding a
constant velocity would violate the boundary condition. Scaling is exact and
Reynolds-preserving (`x to λx, v to v/λ` keeps `Re=UL/ν`) but interacts with our per-sample
normalization and Re conditioning, so it is secondary. Field-level mixup is physically
invalid for a nonlinear PDE (a convex combination of two flow solutions is not a solution)
and is excluded for the regression targets.

## 3. Recommended augmentation stack for this project
Applied per training step, in this order (all config-toggleable, seeded):
1. **Random O(3) rotation** (uniform via QR of a Gaussian matrix, optional reflection):
   rotate coords + velocity by `R`; leave `p`, `|WSS|` unchanged. *Primary.*
2. **Random point subsampling** to `n_sensors` interior points (+ keep wall dense): valid,
   regularizing, speeds each step, and doubles as the Phase-D5 sensor-count study.
3. **Small coordinate jitter** (Gaussian σ ≈ a few × mean point spacing): mild regularizer.
4. **Random translation** before normalization: cheap, mostly absorbed by z-scoring.
5. *(optional)* Re-preserving scaling, off by default.

## 4. How we will evaluate it
Augmentation is a *generalization* intervention, so it is measured on **unseen
geometries** (geometry-level split), not on training error (which it slightly raises). The
overnight experiment compares Transolver with vs. without the stack on held-out
geometries, reporting velocity/pressure/WSS rel-L2 and distance-to-wall-binned error, plus
a sensor-count sweep. Expected: augmentation narrows the train to test gap and improves
near-wall/WSS generalization; rotation should help most because it is exact and our metrics
include direction (vector velocity) which a rotated training set directly regularizes.

Sources: [LPSDA (2202.07643)](https://arxiv.org/abs/2202.07643),
[Point-cloud augmentation survey (2308.12113)](https://arxiv.org/pdf/2308.12113),
[SE(3)-equivariant artery WSS (2212.05023)](https://arxiv.org/abs/2212.05023),
[Mesh CNN WSS estimation (2109.04797)](https://arxiv.org/pdf/2109.04797)
