"""Physics-informed track (Phases E--F): steady incompressible Navier--Stokes residual
on the point cloud via mesh-free least-squares derivative stencils.

Transolver is not a coordinate-input MLP, so autodiff w.r.t. input coordinates is awkward
(the mentor's recommended fallback is numerical gradients on the mesh). We use a
least-squares approach that is both numerically validated (against analytic Poiseuille)
and DIFFERENTIABLE w.r.t. the predicted field: for each collocation point we fit a local
quadratic to its k neighbours, which yields, per point, weight vectors W such that any
derivative is a linear map  D f = W @ f_neighbours. These stencils depend only on the
geometry, so we precompute them once; during training the residual is a differentiable
linear function of the network's prediction.

Residual (physical units, kinematic pressure p = p_dyn/rho, nu = mu/rho), steady:
    momentum:    (v . grad) v + grad p - nu * lap v = 0        (3 components)
    continuity:  div v = 0
"""
import numpy as np
from scipy.spatial import cKDTree

RHO = 1060.0
MU = 0.0035
NU = MU / RHO


def _design_quad(dx):
    """Local quadratic design matrix (with constant): columns
    [1, x, y, z, x^2, y^2, z^2, xy, yz, xz] for displacements dx (m,3)."""
    x, y, z = dx[:, 0], dx[:, 1], dx[:, 2]
    return np.column_stack([np.ones_like(x), x, y, z,
                            x * x, y * y, z * z, x * y, y * z, x * z])


def derivative_stencils(query_xyz, src_xyz, k=32, band=None):
    """Per query point: k nearest src indices and weight matrices for the first
    derivatives (Wg: N,3,k) and the Laplacian (Wl: N,k), from a local quadratic LSQ
    fit. Coordinates are physical (metres); derivatives come out in physical units.
    Local coordinates are scaled by a per-point length h for conditioning, then the
    weights are rescaled back."""
    tree = cKDTree(src_xyz)
    dist, idx = tree.query(query_xyz, k=k)
    Wg = np.zeros((len(query_xyz), 3, k), np.float64)
    Wl = np.zeros((len(query_xyz), k), np.float64)
    for i in range(len(query_xyz)):
        sel, d = idx[i], dist[i]
        dx = src_xyz[sel] - query_xyz[i]
        h = np.median(np.linalg.norm(dx, axis=1)) or 1.0
        D = _design_quad(dx / h)                       # (k,10), scaled coords
        C = np.linalg.pinv(D)                           # (10,k): coeffs = C @ f_neighbours
        # gradient coeffs are rows 1..3 (d/dx_scaled); /h to physical
        Wg[i] = C[1:4] / h
        # Laplacian = 2*(c_xx + c_yy + c_zz)/h^2  (rows 4,5,6)
        Wl[i] = 2.0 * (C[4] + C[5] + C[6]) / (h * h)
    return idx, Wg, Wl


# ---------------------------------------------------------------- numpy residual (F2)

def ns_residual_np(v, p, idx, Wg, Wl, nu=NU):
    """Physical NS residual at the query points (numpy). v (Nsrc,3), p (Nsrc,);
    idx (Nq,k) neighbour indices; Wg (Nq,3,k) gradient weights; Wl (Nq,k) Laplacian."""
    vg = v[idx]                                        # (Nq,k,3) neighbour velocities
    pg = p[idx]                                        # (Nq,k)
    J = np.einsum("ndk,nkc->ncd", Wg, vg)              # (Nq, comp c, dir d) = d v_c / d x_d
    vq = v[idx[:, 0]]                                  # velocity at the query point itself
    conv = np.einsum("nd,ncd->nc", vq, J)             # (v.grad) v_c
    gp = np.einsum("ndk,nk->nd", Wg, pg)              # grad p
    lap = np.einsum("nk,nkc->nc", Wl, vg)             # lap v_c
    momentum = conv + gp - nu * lap                    # (Nq,3)
    continuity = J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]  # div v
    return momentum, continuity


# ---------------------------------------------------------------- collocation / stencils (F3)

def precompute_stencils(interior_xyz, wall_xyz, U, D, k=32, n_coll=2000,
                        dw_min=6e-4, seed=0):
    """Per-sample physics collocation for the training loss. Restrict collocation to the
    RESOLVED interior (distance-to-wall > dw_min): the F2 diagnostic shows the 30k-downsampled
    ground truth is PDE-consistent there (residual ~few %) but not in the under-resolved
    near-wall band (~95%), so imposing NS there would fight discretization, not physics.

    Returns numpy arrays (moved to torch by the trainer): neighbour indices into interior_xyz
    and the gradient/Laplacian stencil weights, plus the per-sample non-dimensionalization
    scales (accel U^2/D for momentum, strain U/D for continuity)."""
    dw = cKDTree(wall_xyz).query(interior_xyz, k=1)[0]
    cand = np.where(dw > dw_min)[0]
    if len(cand) < 50:                                     # thin vessel -> relax the threshold
        cand = np.argsort(dw)[-max(50, n_coll):]
    rng = np.random.default_rng(seed)
    coll = rng.choice(cand, min(n_coll, len(cand)), replace=False)
    idx, Wg, Wl = derivative_stencils(interior_xyz[coll], interior_xyz, k=k)
    return {"idx": idx.astype(np.int64), "Wg": Wg.astype(np.float32),
            "Wl": Wl.astype(np.float32), "dw": dw[coll].astype(np.float32),
            "accel": float(U * U / max(D, 1e-9)), "strain": float(U / max(D, 1e-9))}


# ---------------------------------------------------------------- torch residual (loss)

def ns_residual_torch(v, p, idx_t, Wg_t, Wl_t, nu=NU):
    """Differentiable NS residual (torch). v (Nsrc,3), p (Nsrc,); idx_t (Nq,k) long;
    Wg_t (Nq,3,k), Wl_t (Nq,k). Returns momentum (Nq,3), continuity (Nq,)."""
    import torch
    vg = v[idx_t]                                      # (Nq,k,3)
    pg = p[idx_t]                                      # (Nq,k)
    J = torch.einsum("ndk,nkc->ncd", Wg_t, vg)         # (Nq,3comp,3dir)
    vq = v[idx_t[:, 0]]                                # velocity at the query point
    conv = torch.einsum("nd,ncd->nc", vq, J)
    gp = torch.einsum("ndk,nk->nd", Wg_t, pg)
    lap = torch.einsum("nk,nkc->nc", Wl_t, vg)
    momentum = conv + gp - nu * lap
    continuity = J[:, 0, 0] + J[:, 1, 1] + J[:, 2, 2]
    return momentum, continuity
