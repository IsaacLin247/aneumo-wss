"""Shared data loader + normalization for the data-driven track (Phases C/D).

Both Transolver and DeepONet consume the SAME tensors (mentor requirement): one point
cloud per sample = interior nodes (supervised on v,p) + wall nodes (supervised on WSS).

Per-node input features: normalized coords (3) + a conditioning scalar (Re, normalized)
so the operator can generalize across inlet velocity. Per-node target (5 channels):
[v1, v2, v3, p, wss]; interior nodes supervise channels 0-3, wall nodes channel 4.

Normalization here is PLAIN standardization (z-score) — appropriate for the data-driven
track. PDE-consistent non-dimensionalization is a separate Phase E concern; do not
conflate them (mentor).
"""
import glob
import os

import numpy as np
import torch

WS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "working_set")
RE_REF = 300.0   # conditioning scale (dataset Re ~105-472)


def list_samples(ws_dir=WS_DIR):
    return sorted(glob.glob(os.path.join(ws_dir, "*.npz")))


def load_sample(path):
    z = np.load(path)
    return {"interior": z["interior"], "wall": z["wall"], "wall_wss": z["wall_wss"],
            "inlet": z["inlet"], "outlet": z["outlet"],
            "Re": float(z["Re"]), "case": int(z["case"]), "m": float(z["m"]),
            "name": os.path.basename(path)[:-4]}


class Normalizer:
    """Z-score scalers fit on a set of samples; stored so predictions invert to
    physical units for metrics."""

    def __init__(self):
        self.coord_mu = self.coord_sd = None
        self.v_sd = self.p_mu = self.p_sd = self.wss_sd = None

    def fit(self, samples):
        xs = np.concatenate([s["interior"][:, :3] for s in samples])
        v = np.concatenate([s["interior"][:, 4:7] for s in samples])
        p = np.concatenate([s["interior"][:, 3] for s in samples])
        wss = np.concatenate([s["wall_wss"] for s in samples])
        self.coord_mu = xs.mean(0); self.coord_sd = xs.std(0) + 1e-9
        # global ISOTROPIC scale (mean per-geometry RMS radius) for the "center" frame:
        # preserves relative geometry size while being position- and rotation-invariant.
        rms = [np.sqrt(((s["interior"][:, :3] - s["interior"][:, :3].mean(0)) ** 2)
                       .sum(1).mean()) for s in samples]
        self.coord_scale = float(np.mean(rms)) + 1e-9
        self.v_sd = float(v.std()) + 1e-9                # single scale keeps |v| meaningful
        self.p_mu = float(p.mean()); self.p_sd = float(p.std()) + 1e-9
        self.wss_sd = float(wss.std()) + 1e-9
        return self

    def state(self):
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                for k, v in self.__dict__.items()}


RHO_BLOOD = 1060.0
MU_BLOOD = 0.0035


def build_tensors(sample, norm: Normalizer, device="cpu", use_sdf=False,
                  need_dist=False, frame="global", field_norm="global"):
    """Return a dict of tensors for one sample (batch of 1 point cloud).

    frame — coordinate normalization:
      "global"      : global z-score (norm.coord_mu/sd). Best measured for NO-aug runs.
      "center"      : per-geometry centroid subtraction, GLOBAL isotropic scale
                      (norm.coord_scale). Position- and rotation-invariant while keeping
                      relative geometry size — the frame augmentation needs.
      "centerscale" : per-geometry center + per-geometry RMS scale (drops size info;
                      measured worse than global for no-aug — kept for ablation).
    use_sdf: append a signed-distance-to-wall input channel. need_dist: also return
    per-node physical distance in batch['dist'] for a near-wall-weighted loss.
    Distance-to-wall is rotation-invariant, consistent with the rotation augmentation."""
    inter, wall = sample["interior"], sample["wall"]
    xyz = np.concatenate([inter[:, :3], wall[:, :3]])
    ni, nw = len(inter), len(wall)
    node_wall = np.concatenate([np.zeros(ni, bool), np.ones(nw, bool)])

    if frame == "global":
        coords_n = (xyz - norm.coord_mu) / norm.coord_sd
    elif frame == "center":
        coords_n = (xyz - inter[:, :3].mean(0)) / norm.coord_scale
    else:  # centerscale
        c = inter[:, :3].mean(0)
        coords_n = (xyz - c) / (float(np.sqrt(((inter[:, :3] - c) ** 2).sum(1).mean())) + 1e-9)
    cond = np.full((len(xyz), 1), sample["Re"] / RE_REF, np.float32)

    dist = None
    if use_sdf or need_dist:
        from scipy.spatial import cKDTree
        dist = cKDTree(wall[:, :3]).query(xyz, k=1)[0].astype(np.float32)  # metres
    parts = [coords_n.astype(np.float32)]
    if use_sdf:
        parts.append((dist / norm.coord_scale)[:, None])   # normalized SDF-to-wall channel
    parts.append(cond)
    feat = np.concatenate(parts, axis=1)

    # field scales: "global" = dataset z-score (scalars); "persample" = characteristic
    # scales from the KNOWN inlet condition (inference-valid, PDE-consistent non-dim) so
    # the loss is balanced across the Re 105-472 range instead of dominated by high-flow
    # shapes. U = mean inlet speed; v~U, p_kin~U^2, WSS~rho*U^2/Re (= mu*U/D).
    if field_norm == "persample":
        U = float(np.linalg.norm(sample["inlet"][:, 4:7], axis=1).mean()) + 1e-9
        v_scale, p_off, p_scale = U, 0.0, U * U
        wss_scale = RHO_BLOOD * U * U / max(float(sample["Re"]), 1e-6)
    else:
        v_scale, p_off, p_scale, wss_scale = norm.v_sd, norm.p_mu, norm.p_sd, norm.wss_sd

    tv = np.zeros((len(xyz), 3), np.float32)
    tv[:ni] = inter[:, 4:7] / v_scale
    tp = np.zeros(len(xyz), np.float32)
    tp[:ni] = (inter[:, 3] - p_off) / p_scale
    tw = np.zeros(len(xyz), np.float32)
    tw[ni:] = sample["wall_wss"] / wss_scale

    T = lambda a: torch.as_tensor(a, device=device)
    batch = {
        "feat": T(feat), "xyz": T(xyz.astype(np.float32)),
        "interior_mask": T(~node_wall), "wall_mask": T(node_wall),
        "t_v": T(tv), "t_p": T(tp), "t_wss": T(tw),
        "n_interior": ni, "n_wall": nw, "Re": sample["Re"], "name": sample["name"],
        "dist": T(dist) if dist is not None else None,
        "scales": (v_scale, p_off, p_scale, wss_scale),
    }
    return batch


def relative_l2(pred, true):
    return float(np.linalg.norm(pred - true) / (np.linalg.norm(true) + 1e-12))
