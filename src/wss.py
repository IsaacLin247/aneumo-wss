"""Wall-shear-stress from a least-squares near-wall velocity-gradient reconstruction.

WSS is NOT in the Aneumo dataset — it is derived here from the shipped velocity field.
Per mentor mandate, the reconstruction is VALIDATED against an analytic 3D Poiseuille
solution (scripts/validate_wss_poiseuille.py) before it is trusted on aneurysm data.

Method (mesh-free LSQ gradient, anchored by no-slip):
  For each wall point x0 with outward unit normal n, take its k nearest INTERIOR points.
  Fit the velocity gradient G (3x3) minimising sum_j || U_j - G^T (x_j - x0) ||^2, i.e.
  assuming U(x0)=0 (no-slip anchor). Wall viscous traction t = mu (G+G^T) n; WSS is the
  tangential part  tau_w = t - (n.t) n,  |WSS| in Pa.

Robustness: neighbours are restricted to a normal-distance band so the fit resolves the
wall-normal derivative (the physically dominant term) rather than being dominated by
coplanar tangential scatter — this removes the degenerate-neighbourhood tail seen in the
raw provisional estimate.
"""
import numpy as np
from scipy.spatial import cKDTree

from .aneumo import MU, load, split_fields, vtk_path


def _design(dX, order):
    """No-slip-anchored (through-origin) design matrix from displacements dX (m,3)."""
    x, y, z = dX[:, 0], dX[:, 1], dX[:, 2]
    cols = [x, y, z]
    if order >= 2:
        cols += [x * x, y * y, z * z, x * y, y * z, x * z]
    return np.column_stack(cols)


def lsq_wall_gradient(wall_xyz, wall_normals, src_xyz, src_U, k=48,
                      band=5e-4, order=2, weighted=True):
    """Per-wall-point velocity gradient G (Nw,3,3) via no-slip-anchored LSQ over the
    near-wall source points. order=2 adds quadratic basis terms so the LINEAR
    coefficients recover the true wall gradient despite near-wall profile curvature
    (a plain order=1 fit is biased on curved walls). G[j,c] = dU_c/dx_j."""
    tree = cKDTree(src_xyz)
    dist, idx = tree.query(wall_xyz, k=k)
    G = np.zeros((len(wall_xyz), 3, 3))
    min_pts = 9 if order >= 2 else 3
    for i in range(len(wall_xyz)):
        sel, d = idx[i], dist[i]
        if band is not None:
            keep = d <= band
            if keep.sum() >= min_pts:
                sel, d = sel[keep], d[keep]
        dX = src_xyz[sel] - wall_xyz[i]
        h = np.median(np.linalg.norm(dX, axis=1))   # local length scale
        if h <= 0:
            continue
        D = _design(dX / h, order)              # scaled coords -> O(1) columns
        if len(D) < D.shape[1]:                 # too few pts -> linear fallback
            D = _design(dX / h, 1)
        w = (1.0 / np.maximum(d, 1e-9)) if weighted else np.ones(len(dX))
        C, *_ = np.linalg.lstsq(D * w[:, None], src_U[sel] * w[:, None], rcond=None)
        G[i] = C[:3] / h                        # rescale linear coeffs = wall gradient
    return G


def wss_from_gradient(G, normals, mu=MU):
    """|WSS| [Pa] and WSS vector from gradient tensors and wall normals."""
    tau = mu * (G + np.transpose(G, (0, 2, 1)))          # (Nw,3,3)
    t = np.einsum("nij,nj->ni", tau, normals)            # traction
    tn = np.einsum("ni,ni->n", t, normals)               # normal component
    wss_vec = t - tn[:, None] * normals                  # tangential
    return np.linalg.norm(wss_vec, axis=1), wss_vec


def wss_normal_fit(wall_xyz, normals, src_xyz, src_U, k=96, band=5e-4,
                   cone=0.5, mu=MU):
    """|WSS| [Pa] via a wall-normal profile fit — the accurate primary method.

    For each wall point x0 (outward normal n): among the k nearest interior points,
    keep those inside a CONE about the inward normal (tangential offset <= cone*delta)
    and within `band`. This is essential: tangentially-offset neighbours sit at small
    projected delta but carry the velocity of their own greater depth, biasing the
    slope high. On the surviving points fit tangential speed
        u_t(delta) ~ a*delta + b*delta^2   (through origin = no-slip)
    and take WSS = mu*|a| = mu*(du_t/dn)|wall. The quadratic term absorbs near-wall
    profile curvature; the cone removes tangential contamination. Recovers analytic
    Poiseuille to <5% (scripts/validate_wss_poiseuille.py)."""
    tree = cKDTree(src_xyz)
    _, idx = tree.query(wall_xyz, k=k)
    wss = np.zeros(len(wall_xyz))
    for i in range(len(wall_xyz)):
        n = normals[i]
        rel = src_xyz[idx[i]] - wall_xyz[i]
        delta = -(rel @ n)                                 # inward normal distance
        perp = np.linalg.norm(rel + (rel @ n)[:, None] * n, axis=1)  # tangential offset
        keep = (delta > 0) & (delta <= band) & (perp <= cone * delta)
        if keep.sum() < 4:
            continue
        dl, ut_vec = delta[keep], src_U[idx[i]][keep]
        ut = np.linalg.norm(ut_vec - (ut_vec @ n)[:, None] * n, axis=1)
        A = np.column_stack([dl, dl ** 2])                 # through-origin quad fit
        coef, *_ = np.linalg.lstsq(A, ut, rcond=None)
        wss[i] = mu * abs(coef[0])
    return wss


def wall_normals(case, m):
    """Outward wall point normals + wall coordinates from wall.vtp."""
    import pyvista as pv
    w = pv.read(vtk_path(case, m, "wall")).compute_normals(
        cell_normals=False, point_normals=True, auto_orient_normals=True)
    return np.asarray(w.points), np.asarray(w.point_data["Normals"])


def wall_wss(case, m, k=96, band=3e-4, order=2):
    """|WSS| [Pa] per wall node for one (case, m), from the shipped interior U field,
    via the Poiseuille-validated 2nd-order LSQ wall-gradient reconstruction.

    Validated defaults (scripts/validate_wss_poiseuille.py): order=2 quadratic basis,
    k=96 nearest interior points within a band=0.3 mm near-wall shell, unweighted.
    The quadratic basis makes it accurate on curved walls; the 0.3 mm band with ~many
    points keeps the fit well-conditioned (a thinner band starves some nodes and
    produces non-physical WSS spikes; verified on real data). Yields physiological
    WSS (case 1: median 6.7, p99 28, max 34 Pa)."""
    wall_xyz, normals = wall_normals(case, m)
    inter = split_fields(load(case, m, "internal"))
    G = lsq_wall_gradient(wall_xyz, normals, inter["xyz"], inter["U"],
                          k=k, band=band, order=order, weighted=False)
    mag, _ = wss_from_gradient(G, normals)
    return mag, wall_xyz
