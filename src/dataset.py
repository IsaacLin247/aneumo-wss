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
import hashlib
import io
import os

import numpy as np
import torch

from .constants import RHO_BLOOD, MU_BLOOD

WS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "working_set")
RE_REF = 300.0   # conditioning scale (dataset Re ~105-472)


def list_samples(ws_dir=WS_DIR):
    return sorted(glob.glob(os.path.join(ws_dir, "*.npz")))


def local_eig_features(sample, k=16):
    """Per-node rotation/translation/scale-INVARIANT local-shape descriptor: the sorted
    eigenvalue ratios of the k-NN covariance (linearity/planarity/sphericity of the local
    neighbourhood). Unlike positional encodings of coordinates, these transfer across shape
    families: a morphed or displaced geometry produces the same local signatures. (The
    sibling WSSPIDON project's geometry-aware trunk used exactly this family of features.)
    Attached row-aligned as sample['eig_interior'] / ['eig_wall'] so augmentation subsetting
    stays consistent; exact under rotation, negligibly perturbed by jitter."""
    from scipy.spatial import cKDTree
    xyz = np.concatenate([sample["interior"][:, :3], sample["wall"][:, :3]])
    _, nb = cKDTree(xyz).query(xyz, k=min(k, len(xyz)))
    if nb.ndim == 1:
        nb = nb[:, None]
    P = xyz[nb] - xyz[nb].mean(axis=1, keepdims=True)          # (N,k,3) centred neighbourhoods
    C = np.einsum("nki,nkj->nij", P, P) / k                     # (N,3,3) covariances
    ev = np.linalg.eigvalsh(C)                                  # ascending eigenvalues
    ratios = (ev / (ev.sum(1, keepdims=True) + 1e-30)).astype(np.float32)
    ni = len(sample["interior"])
    sample["eig_interior"], sample["eig_wall"] = ratios[:ni], ratios[ni:]
    return sample


def load_sample(path, with_eig=False, expected_sha256=None):
    """Load fields, optionally binding parsed tensors to manifest-verified bytes.

    With an expected hash, read once into a buffer, verify that buffer, and parse
    the same bytes. Reopening a previously hashed path would permit a concurrent
    dataset rebuild to substitute different contents between checking and loading.
    """
    source = path
    if expected_sha256 is not None:
        if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
                or any(char not in "0123456789abcdef" for char in expected_sha256)):
            raise ValueError("expected_sha256 must be a lowercase SHA-256 hex digest")
        with open(path, "rb") as stream:
            payload = stream.read()
        actual_sha256 = hashlib.sha256(payload).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError(f"{path}: SHA-256 mismatch; sample changed since manifest inventory")
        source = io.BytesIO(payload)
    with np.load(source, allow_pickle=False) as z:
        s = {"interior": z["interior"], "wall": z["wall"], "wall_wss": z["wall_wss"],
             "inlet": z["inlet"], "outlet": z["outlet"],
             "Re": float(z["Re"]), "case": int(z["case"]), "m": float(z["m"]),
             "name": os.path.basename(path)[:-4]}
        # Legacy files without sampling identities remain supported by legacy
        # anchor policies. The new policy refuses to invent volume identities.
        source_ids = (z["idx_interior"].copy() if "idx_interior" in z.files else None)
        wall_ids = (z["idx_wall"].copy() if "idx_wall" in z.files
                    else np.arange(len(s["wall"]), dtype=np.int64))
    if expected_sha256 is not None:
        s["source_sha256"] = actual_sha256
    for region in ("interior", "wall", "inlet", "outlet"):
        a = s[region]
        if a.ndim != 2 or a.shape[1] != 7 or not len(a) or not np.isfinite(a).all():
            raise ValueError(f"{path}: {region} must be finite nonempty (N,7)")
    if s["wall_wss"].shape != (len(s["wall"]),) or not np.isfinite(s["wall_wss"]).all():
        raise ValueError(f"{path}: wall_wss must be finite and row-aligned with wall")
    if not np.isfinite([s["Re"], s["m"]]).all() or min(s["Re"], s["m"]) <= 0:
        raise ValueError(f"{path}: Re and mass flow must be finite and positive")
    if source_ids is not None:
        for region, ids in (("interior", source_ids), ("wall", wall_ids)):
            if (ids.shape != (len(s[region]),) or ids.dtype.kind not in "iu"
                    or (ids < 0).any() or (ids > np.iinfo(np.int64).max).any()
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError(f"{path}: {region} source IDs must be unique, nonnegative, row-aligned integers")
            # Byte-backed arrays preserve the original reference geometry even
            # when physical coordinates are rotated or translated in a copy.
            s[f"{region}_source_ids"] = np.frombuffer(ids.astype("<i8").tobytes(), dtype="<i8")
            s[f"{region}_canonical_xyz"] = np.frombuffer(
                s[region][:, :3].astype("<f8").tobytes(), dtype="<f8").reshape(-1, 3)
    return local_eig_features(s) if with_eig else s


class Normalizer:
    """Z-score scalers fit on a set of samples; stored so predictions invert to
    physical units for metrics."""

    def __init__(self):
        self.coord_mu = self.coord_sd = None
        self.v_sd = self.p_mu = self.p_sd = self.wss_sd = None

    def fit(self, samples):
        if not samples:
            raise ValueError("Cannot fit normalization without training samples")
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


def build_tensors(sample, norm: Normalizer, device="cpu", use_sdf=False,
                  need_dist=False, frame="global", field_norm="global", use_eig=False,
                  use_boundary=False, fluid=None, geometry_features=None,
                  coordinate_center=None):
    """Return a dict of tensors for one sample (batch of 1 point cloud).

    frame — coordinate normalization:
      "global"      : global z-score (norm.coord_mu/sd). Best measured for NO-aug runs.
      "center"      : per-geometry centroid subtraction, GLOBAL isotropic scale
                      (norm.coord_scale). Position- and rotation-invariant while keeping
                      relative geometry size — the frame augmentation needs.
      "centerscale" : per-geometry center + per-geometry RMS scale (drops size info;
                      measured worse than global for no-aug — kept for ablation).
    use_sdf: append an unsigned nearest-wall-vertex distance channel. need_dist: also return
    per-node physical distance in batch['dist'] for a near-wall-weighted loss.
    Distance-to-wall is rotation-invariant, consistent with the rotation augmentation.
    geometry_features optionally supplies checked physical features from
    GeometryFeatureCache; normalization and targets are still computed here.
    coordinate_center optionally overrides the center of frame="center" and
    abgatr_pos. None preserves the current interior sample's centroid. The global
    and centerscale coordinate features retain their existing definitions."""
    if frame not in ("global", "center", "centerscale"):
        raise ValueError(f"Unknown coordinate frame: {frame}")
    if field_norm not in ("global", "persample"):
        raise ValueError(f"Unknown field normalization: {field_norm}")
    rho = float((fluid or {}).get("rho", RHO_BLOOD))
    if not np.isfinite(rho) or rho <= 0:
        raise ValueError("Fluid density must be finite and positive")
    inter, wall = sample["interior"], sample["wall"]
    xyz = np.concatenate([inter[:, :3], wall[:, :3]])
    ni, nw = len(inter), len(wall)
    node_wall = np.concatenate([np.zeros(ni, bool), np.ones(nw, bool)])
    if coordinate_center is None:
        center = inter[:, :3].mean(0)
    else:
        supplied_center = np.asarray(coordinate_center)
        if (supplied_center.shape != (3,) or supplied_center.dtype.kind not in "fiu"
                or not np.isfinite(supplied_center).all()):
            raise ValueError("coordinate_center must be a finite numeric vector with shape (3,)")
        # Keep the historical float32 mean/subtraction precision for float32 data.
        center = supplied_center.astype(inter.dtype, copy=False)
        if not np.isfinite(center).all():
            raise ValueError("coordinate_center is not representable in the coordinate dtype")
    if geometry_features is not None:
        from .geometry_cache import GeometryFeatures
        if not isinstance(geometry_features, GeometryFeatures):
            raise TypeError("geometry_features must come from GeometryFeatureCache")
        geometry_features.validate(sample)

    if frame == "global":
        coords_n = (xyz - norm.coord_mu) / norm.coord_sd
    elif frame == "center":
        coords_n = (xyz - center) / norm.coord_scale
    else:  # centerscale
        c = inter[:, :3].mean(0)
        coords_n = (xyz - c) / (float(np.sqrt(((inter[:, :3] - c) ** 2).sum(1).mean())) + 1e-9)
    cond = np.full((len(xyz), 1), sample["Re"] / RE_REF, np.float32)

    dist = None
    if use_sdf or need_dist or use_boundary:
        if geometry_features is None:
            from scipy.spatial import cKDTree
            dist = cKDTree(wall[:, :3]).query(xyz, k=1)[0].astype(np.float32)  # metres
        else:
            dist = geometry_features.wall_distance.copy()
    parts = [coords_n.astype(np.float32)]
    if use_sdf:
        parts.append((dist / norm.coord_scale)[:, None])   # normalized SDF-to-wall channel
    if use_eig:                                             # invariant local-shape channels
        parts.append(np.concatenate([sample["eig_interior"], sample["eig_wall"]]))
    boundary_scalars = boundary_vectors = None
    if use_boundary:
        # Only coordinates and the prescribed inlet velocity are used as inputs.
        # No interior/outlet solution values or WSS labels enter these features.
        if geometry_features is None:
            from scipy.spatial import cKDTree
            inlet_xyz, outlet_xyz = sample["inlet"][:, :3], sample["outlet"][:, :3]
            inlet_dist = cKDTree(inlet_xyz).query(xyz)[0] / norm.coord_scale
            outlet_dist = cKDTree(outlet_xyz).query(xyz)[0] / norm.coord_scale
            inlet_delta = (xyz - inlet_xyz.mean(0)) / norm.coord_scale
            outlet_delta = (xyz - outlet_xyz.mean(0)) / norm.coord_scale
            mean_inlet_velocity = sample["inlet"][:, 4:7].mean(0)
        else:
            inlet_dist = geometry_features.inlet_distance / norm.coord_scale
            outlet_dist = geometry_features.outlet_distance / norm.coord_scale
            inlet_delta = geometry_features.inlet_delta / norm.coord_scale
            outlet_delta = geometry_features.outlet_delta / norm.coord_scale
            mean_inlet_velocity = geometry_features.inlet_velocity
        inlet_velocity = np.broadcast_to(mean_inlet_velocity / norm.v_sd, (len(xyz), 3))
        boundary_scalars = np.column_stack([
            node_wall, dist / norm.coord_scale, inlet_dist, outlet_dist,
            cond[:, 0], np.full(len(xyz), sample["m"] / 0.001),
        ]).astype(np.float32)
        boundary_vectors = np.stack(
            [inlet_delta, outlet_delta, inlet_velocity], axis=1).astype(np.float32)
        # Last input remains Re for legacy scalar-condition DeepONet compatibility.
        parts.extend([boundary_scalars[:, [0, 1, 2, 3, 5]],
                      boundary_vectors.reshape(len(xyz), -1)])
    parts.append(cond)
    feat = np.concatenate(parts, axis=1)

    # field scales: "global" = dataset z-score (scalars); "persample" = characteristic
    # scales from the KNOWN inlet condition (inference-valid, PDE-consistent non-dim) so
    # the loss is balanced across the Re 105-472 range instead of dominated by high-flow
    # shapes. U = mean inlet speed; v~U, p_kin~U^2, WSS~rho*U^2/Re (= mu*U/D).
    if field_norm == "persample":
        U = float(np.linalg.norm(sample["inlet"][:, 4:7], axis=1).mean()) + 1e-9
        v_scale, p_off, p_scale = U, 0.0, U * U
        wss_scale = rho * U * U / max(float(sample["Re"]), 1e-6)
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
    if use_boundary:
        batch.update({
            "abgatr_pos": T(((xyz - center) / norm.coord_scale).astype(np.float32)),
            "abgatr_scalars": T(boundary_scalars),
            "abgatr_vectors": T(boundary_vectors),
        })
        identity_keys = [f"{region}_{kind}" for region in ("interior", "wall")
                         for kind in ("source_ids", "canonical_xyz")]
        if any(key in sample for key in identity_keys):
            if not all(key in sample for key in identity_keys):
                raise ValueError("Source anchor identities require both regions' IDs and canonical coordinates")
            for region in ("interior", "wall"):
                ids, canonical = sample[f"{region}_source_ids"], sample[f"{region}_canonical_xyz"]
                if (np.asarray(ids).shape != (len(sample[region]),)
                        or np.asarray(canonical).shape != (len(sample[region]), 3)):
                    raise ValueError("Source anchor identities must remain row-aligned during subsampling")
            batch["abgatr_source_ids"] = T(np.concatenate([
                sample["interior_source_ids"], sample["wall_source_ids"]]))
            batch["abgatr_canonical_xyz"] = T(np.concatenate([
                sample["interior_canonical_xyz"], sample["wall_canonical_xyz"]]))
    return batch


def relative_l2(pred, true):
    return float(np.linalg.norm(pred - true) / (np.linalg.norm(true) + 1e-12))
