"""Aneumo dataset access + geometry/Reynolds helpers (Phase A audit tooling).

The dataset (SAIS-Life-Science/Aneumo, cc-by-nc-nd-4.0, kept local) ships per case a
Gmsh mesh, an STL surface, and steady incompressible OpenFOAM CFD results per flow
condition m, stored BOTH as VTK (wall/inlet/outlet .vtp, internal .vtu) and as plain
float64 .npy point arrays. The .npy arrays are the clean interface.

npy schema, shape (N, 7): columns [x, y, z, p, u, v, w]
  x,y,z   coordinates            [m]
  p       KINEMATIC pressure p/rho [m^2/s^2]   (physical Pa = rho * p)
  u,v,w   velocity components      [m/s]

Region membership is by file: array_{internal,wall,inlet,outlet}_<case>.npy.
There is NO wall-shear-stress field in the dataset (confirmed: VTK PointData is only
{p, U}); WSS is a DERIVED quantity (see wss.py, Phase F). Blood: rho=1060, mu=0.0035.
"""

import os
from functools import lru_cache

import numpy as np

RHO = 1060.0            # kg/m^3
MU = 0.0035             # Pa*s   (physiological blood, fixed across all sims)
NU = MU / RHO           # m^2/s

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "data", "extracted")
CONDITIONS = ["0.001", "0.0015", "0.002", "0.0025", "0.003", "0.0035", "0.00375", "0.004"]
REGIONS = ["internal", "wall", "inlet", "outlet"]
COLS = ["x", "y", "z", "p", "u", "v", "w"]


def cases():
    return sorted((d for d in os.listdir(DATA_ROOT)
                   if d.isdigit() and os.path.isdir(os.path.join(DATA_ROOT, d))),
                  key=int)


def npy_path(case, m, region):
    return os.path.join(DATA_ROOT, str(case), "npy", f"m={m}", f"array_{region}_{case}.npy")


def vtk_path(case, m, region):
    ext = "vtu" if region == "internal" else "vtp"
    fname = "internal" if region == "internal" else region
    return os.path.join(DATA_ROOT, str(case), "VTK", f"m={m}", f"{fname}.{ext}")


def load(case, m, region, mmap=False):
    """(N,7) array for one region; columns per COLS."""
    return np.load(npy_path(case, m, region), mmap_mode="r" if mmap else None)


def split_fields(arr):
    """arr(N,7) -> dict of xyz(N,3), p(N,), U(N,3), speed(N,)."""
    xyz, p, U = arr[:, :3], arr[:, 3], arr[:, 4:7]
    return {"xyz": xyz, "p": p, "U": U, "speed": np.linalg.norm(U, axis=1)}


@lru_cache(maxsize=None)
def inlet_diameter(case, m="0.0035"):
    """Equivalent-area inlet diameter D=2*sqrt(A/pi) [m], from the inlet.vtp patch
    area (geometry is fixed across m, so any condition works). Falls back to a PCA
    planar convex-hull area if VTK is unavailable."""
    try:
        import pyvista as pv
        area = float(pv.read(vtk_path(case, m, "inlet")).area)
    except Exception:
        from scipy.spatial import ConvexHull
        pts = load(case, m, "inlet")[:, :3]
        c = pts - pts.mean(0)
        # project onto the two dominant PCA axes (inlet is planar), hull area there
        _, _, Vt = np.linalg.svd(c, full_matrices=False)
        area = ConvexHull(c @ Vt[:2].T).volume  # 2D hull "volume" = area
    return 2.0 * np.sqrt(area / np.pi)


def mean_inlet_speed(case, m):
    """Mean |U| over inlet nodes [m/s]."""
    return float(np.linalg.norm(load(case, m, "inlet")[:, 4:7], axis=1).mean())


def reynolds(case, m):
    """Re = rho * U * D / mu, U=mean inlet speed, D=inlet diameter."""
    U, D = mean_inlet_speed(case, m), inlet_diameter(case)
    return RHO * U * D / MU, U, D
