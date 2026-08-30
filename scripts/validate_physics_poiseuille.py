"""Validate the LSQ Navier--Stokes residual against analytic 3D Poiseuille flow BEFORE
trusting it on aneurysm data (mentor mandate for the physics track, F1).

Pipe radius R along z, fully developed:
    v = (0, 0, U_max (1 - r^2/R^2)),   r = sqrt(x^2 + y^2)
    kinematic pressure  p = (4 nu U_max / R^2)(L - z)   (constant favourable gradient)
This exactly satisfies steady incompressible NS, so the residual computed by the
mesh-free LSQ stencils in src/physics.py should be tiny relative to the individual term
magnitudes (|grad p|, |nu lap v|).

Self-contained field construction: we build a CFD-like cloud (uniform core + structured
near-wall layers, matching the anisotropy of the real Aneumo mesh) and assign the exact
analytic v and p DIRECTLY from the closed forms above, so the field is self-consistent by
construction. (The WSS helper's sample_pipe is deliberately not reused here: its core
velocity is only guaranteed consistent on the wall shell it was built to test.)
"""
import os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.physics import derivative_stencils, ns_residual_np, NU  # noqa: E402

R = 1.5e-3          # pipe radius [m]
L = 8.0e-3          # pipe length [m]
U_MAX = 0.5         # centreline speed [m/s]


def build_pipe(n_core=150_000, n_wall_ax=160, n_wall_th=90,
               first=3e-6, growth=1.25, n_layers=14, seed=0):
    """CFD-like pipe cloud with exact analytic v, p assigned from the closed forms."""
    rng = np.random.default_rng(seed)
    # structured wall shell + prismatic near-wall layers (anisotropic, like the real mesh)
    zc = np.linspace(0.06 * L, 0.94 * L, n_wall_ax)
    tc = np.linspace(0, 2 * np.pi, n_wall_th, endpoint=False)
    ZZ, TT = np.meshgrid(zc, tc)
    ZZ, TT = ZZ.ravel(), TT.ravel()
    deltas = np.concatenate([[0.0], first * (growth ** np.arange(n_layers) - 1) / (growth - 1)])
    layers = [np.column_stack([(R - dl) * np.cos(TT), (R - dl) * np.sin(TT), ZZ]) for dl in deltas]
    shell = np.vstack(layers)
    # uniform core
    rc = R * np.sqrt(rng.uniform(0, 1, n_core))
    thc = rng.uniform(0, 2 * np.pi, n_core)
    zzc = rng.uniform(0, L, n_core)
    core = np.column_stack([rc * np.cos(thc), rc * np.sin(thc), zzc])
    xyz = np.vstack([shell, core])
    # exact analytic fields, assigned directly from positions (self-consistent)
    r2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
    v = np.zeros_like(xyz)
    v[:, 2] = U_MAX * (1.0 - r2 / R ** 2)
    p = (4.0 * NU * U_MAX / R ** 2) * (L - xyz[:, 2])
    return xyz, v, p


def main():
    xyz, v, p = build_pipe()
    r2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
    z = xyz[:, 2]
    # collocation: interior points away from the open ends (avoid one-sided-stencil bias)
    coll = np.where((z > 0.15 * L) & (z < 0.85 * L) & (r2 < (0.9 * R) ** 2))[0]
    rng = np.random.default_rng(0)
    coll = rng.choice(coll, min(4000, len(coll)), replace=False)

    gp = abs(4.0 * NU * U_MAX / R ** 2)   # |grad p| (analytic, constant)
    grad_scale = U_MAX / R                 # velocity-gradient scale for continuity

    ok = True
    for k in (32, 48, 64):
        idx, Wg, Wl = derivative_stencils(xyz[coll], xyz, k=k)
        mom, cont = ns_residual_np(v, p, idx, Wg, Wl, nu=NU)
        mom_rel = np.linalg.norm(mom, axis=1) / gp
        cont_rel = np.abs(cont) / grad_scale
        med = np.median(mom_rel)
        ok = ok and (med < 0.05)
        print(f"k={k:>2}: |momentum|/|grad p| median {med*100:.3f}%  p95 "
              f"{np.percentile(mom_rel,95)*100:.3f}%  |  |div v|/(U/R) median "
              f"{np.median(cont_rel)*100:.4f}%  p95 {np.percentile(cont_rel,95)*100:.4f}%")

    print(f"\n[verdict] LSQ NS residual on analytic Poiseuille -> "
          f"{'PASS' if ok else 'FAIL'} (momentum < 5% of |grad p| at all k)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
