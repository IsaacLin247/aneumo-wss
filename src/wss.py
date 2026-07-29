"""Provisional wall-shear-stress from the near-wall velocity gradient (Phase A).

WSS is NOT in the Aneumo dataset — it must be derived. This module gives a defensible
first estimate using a least-squares velocity-gradient reconstruction anchored by the
no-slip wall (the same LSQ-gradient the mentor recommends for Phase F). It is labelled
PROVISIONAL here: Phase F will validate a gradient scheme against an analytic Poiseuille
solution before any WSS number is treated as ground truth.

tau_wall = mu * (grad U + grad U^T) . n   (viscous stress traction at the wall)
WSS_vec  = tau_wall - (n . tau_wall) n     (tangential component)
Units: mu [Pa s] * du/dn [1/s] = Pa.
"""
import numpy as np
from scipy.spatial import cKDTree

from .aneumo import MU, load, split_fields, vtk_path


def wall_normals(case, m):
    """Outward point normals on the wall (from wall.vtp), shape (Nwall, 3)."""
    import pyvista as pv
    w = pv.read(vtk_path(case, m, "wall")).compute_normals(
        cell_normals=False, point_normals=True, auto_orient_normals=True)
    return np.asarray(w.point_data["Normals"]), np.asarray(w.points)


def provisional_wss(case, m, k=16):
    """Return (wss_mag [Pa] per wall node, wall_xyz). LSQ near-wall gradient anchored
    by no-slip; k nearest interior neighbours per wall node."""
    normals, wall_xyz = wall_normals(case, m)
    inter = split_fields(load(case, m, "internal"))
    tree = cKDTree(inter["xyz"])
    _, idx = tree.query(wall_xyz, k=k)

    wss = np.empty(len(wall_xyz))
    for i in range(len(wall_xyz)):
        x0, n = wall_xyz[i], normals[i]
        dX = inter["xyz"][idx[i]] - x0           # (k,3)
        dU = inter["U"][idx[i]]                   # wall U = 0 (no-slip anchor)
        # add the wall anchor row (dX=0,dU=0) implicitly satisfied; solve grad G (3x3)
        G, *_ = np.linalg.lstsq(dX, dU, rcond=None)   # dU ~ dX @ G, G[j,c]=dU_c/dx_j
        tau = MU * (G + G.T)                      # (3,3) viscous stress [Pa]
        t = tau @ n
        wss[i] = np.linalg.norm(t - (n @ t) * n)
    return wss, wall_xyz
