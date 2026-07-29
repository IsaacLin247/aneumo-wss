"""Validate the LSQ near-wall WSS reconstruction against analytic 3D Poiseuille flow
BEFORE trusting it on aneurysm data (mentor mandate).

Pipe of radius R along z, fully-developed laminar flow:
    u_z(r) = U_max (1 - r^2/R^2),   r = sqrt(x^2 + y^2)
Analytic wall shear stress (constant over the wall, axial direction):
    tau_wall = mu * |du_z/dr|_{r=R} = 2 * mu * U_max / R
We sample a synthetic interior point cloud + wall points with outward normals, run the
SAME reconstruction used on real data (src.wss.lsq_wall_gradient + wss_from_gradient),
and compare. Pass: median relative error < 5%.
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.aneumo import MU  # noqa: E402
from src.wss import lsq_wall_gradient, wss_from_gradient, wss_normal_fit  # noqa: E402

R = 1.5e-3          # pipe radius [m]  (aneurysm-scale)
L = 8e-3            # pipe length [m]
U_MAX = 0.5         # centreline speed [m/s]
SEED = 1234


def _uz(r):
    return U_MAX * (1 - (r / R) ** 2)


def sample_pipe(n_core=120_000, n_wall_ax=140, n_wall_th=80,
                first=3e-6, growth=1.25, n_layers=14):
    """Realistic CFD-like pipe: a structured wall shell (U=0) + prismatic near-wall
    layers at increasing normal distance + a uniform core — mirroring the real Aneumo
    mesh (its `internal` field includes the wall nodes and fine boundary layers)."""
    rng = np.random.default_rng(SEED)
    # structured wall + layer radii
    zc = np.linspace(0.08 * L, 0.92 * L, n_wall_ax)
    tc = np.linspace(0, 2 * np.pi, n_wall_th, endpoint=False)
    ZZ, TT = np.meshgrid(zc, tc); ZZ, TT = ZZ.ravel(), TT.ravel()
    layer_delta = np.concatenate([[0.0], first * (growth ** np.arange(n_layers) - 1)
                                  / (growth - 1)])
    src = []
    for dl in layer_delta:
        rr = R - dl
        src.append(np.column_stack([rr * np.cos(TT), rr * np.sin(TT), ZZ]))
    src = np.vstack(src)
    r_src = np.hypot(src[:, 0], src[:, 1])
    U_src = np.column_stack([np.zeros(len(src)), np.zeros(len(src)), _uz(r_src)])
    # uniform core
    rc = R * np.sqrt(rng.uniform(0, 1, n_core)); thc = rng.uniform(0, 2*np.pi, n_core)
    zzc = rng.uniform(0, L, n_core)
    core = np.column_stack([rc * np.cos(thc), rc * np.sin(thc), zzc])
    U_core = np.column_stack([np.zeros(n_core), np.zeros(n_core), _uz(rc)])
    xyz = np.vstack([src, core]); U = np.vstack([U_src, U_core])
    # wall query points (the layer-0 shell) with outward normals
    wall = np.column_stack([R * np.cos(TT), R * np.sin(TT), ZZ])
    normals = np.column_stack([np.cos(TT), np.sin(TT), np.zeros_like(TT)])
    return xyz, U, wall, normals


def main():
    xyz, U, wall, normals = sample_pipe()
    tau_analytic = 2 * MU * U_MAX / R
    print(f"[poiseuille] R={R*1e3:.2f} mm, U_max={U_MAX} m/s, "
          f"analytic tau_wall = {tau_analytic:.4f} Pa")

    print("-- LSQ gradient over the near-wall band (realistic layered mesh) --")
    grid = []
    for order in (1, 2):
        for k, band in [(48, 1e-4), (64, 3e-4), (96, 3e-4), (96, 5e-4)]:
            G = lsq_wall_gradient(wall, normals, xyz, U, k=k, band=band,
                                  order=order, weighted=False)
            mag, _ = wss_from_gradient(G, normals)
            rel = np.abs(mag - tau_analytic) / tau_analytic
            med = np.median(rel)
            grid.append((med, order, k, band))
            print(f"  order={order} k={k:>2} band={band*1e3:.3f}mm: "
                  f"median={np.median(mag):.4f} Pa rel-err median={med*100:.2f}% "
                  f"p95={np.percentile(rel,95)*100:.2f}%")
    # verdict on the production default (matches src.wss.wall_wss)
    G = lsq_wall_gradient(wall, normals, xyz, U, k=96, band=3e-4, order=2,
                          weighted=False)
    mag, _ = wss_from_gradient(G, normals)
    best = (float(np.median(np.abs(mag - tau_analytic) / tau_analytic)), 2, 96, 3e-4)
    _, order, k, band = best
    print(f"\n[verdict] production default order=2 k=96 band=0.30mm -> "
          f"median rel-err {best[0]*100:.2f}%  {'PASS' if best[0] < 0.05 else 'FAIL'}")
    with open(os.path.join(os.path.dirname(__file__), "..", "audit",
                           "wss_validation.txt"), "w") as f:
        f.write(f"Poiseuille WSS validation: analytic tau={tau_analytic:.4f} Pa\n"
                f"best order={order} k={k} band={band*1e3:.3f}mm "
                f"median rel-err {best[0]*100:.2f}% -> "
                f"{'PASS' if best[0] < 0.05 else 'FAIL'}\n")
    sys.exit(0 if best[0] < 0.05 else 1)


if __name__ == "__main__":
    main()
