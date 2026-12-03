"""Physically-grounded augmentation for flow/WSS prediction (Phase D2/D3).

See audit/AUGMENTATION_REVIEW.md. The workhorse is random O(3) rotation, which is an
EXACT symmetry of incompressible Navier-Stokes: rotating coordinates and the velocity
vector by the same R maps a valid solution to another valid solution. Pressure and WSS
magnitude are scalars (rotation-invariant). Applied consistently to input coords + target
velocity; p and |WSS| untouched. Also: point subsampling (sensor dropout), small coord
jitter, translation. All operate on the raw sample arrays BEFORE normalization/tensorizing.

NOT included (see review): Galilean boost (breaks the no-slip wall BC), field mixup
(mixing two nonlinear-PDE solutions is not a solution).
"""
import numpy as np


def random_rotation(rng, reflect=True):
    """Uniform random O(3) matrix via QR of a Gaussian (Haar on O(3) if reflections
    allowed, else SO(3))."""
    A = rng.standard_normal((3, 3))
    Q, R = np.linalg.qr(A)
    Q *= np.sign(np.diag(R))                     # fix QR sign ambiguity -> Haar
    if not reflect and np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]                       # force det +1 (SO(3))
    return Q


def augment_sample(sample, cfg_aug, rng):
    """Return a NEW sample dict with augmentations applied. sample arrays are the raw
    npz columns [x,y,z,p,u,v,w] for interior/wall/inlet/outlet + wall_wss."""
    cfg_aug = cfg_aug or {}
    if not cfg_aug.get("enabled", False):
        # Honor sensor subsampling even with augmentation OFF (input-sparsity study):
        # the previous early-return silently ignored n_sensors whenever aug was disabled,
        # so every no-aug sensor-sweep run trained at full density (identical results).
        ns = cfg_aug.get("n_sensors", 0)
        if ns and ns < len(sample["interior"]):
            s = dict(sample)
            idx = rng.choice(len(sample["interior"]), ns, replace=False)
            s["interior"] = sample["interior"][idx]
            if "eig_interior" in s:                 # keep invariant features row-aligned
                s["eig_interior"] = sample["eig_interior"][idx]
            for key in ("interior_source_ids", "interior_canonical_xyz"):
                if key in sample:
                    s[key] = sample[key][idx]
            return s
        return sample
    s = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in sample.items()}

    # 1. random O(3) rotation of coords + velocity vectors (p, |WSS| invariant)
    if cfg_aug.get("rotate", True):
        R = random_rotation(rng, reflect=cfg_aug.get("reflect", True))
        for reg in ("interior", "wall", "inlet", "outlet"):
            a = s[reg]
            a[:, :3] = a[:, :3] @ R.T            # coords
            a[:, 4:7] = a[:, 4:7] @ R.T          # velocity vectors

    # 2. small coordinate jitter (approx symmetry; light regularizer)
    jit = cfg_aug.get("jitter_frac", 0.0)
    if jit > 0:
        # scale by median nearest-neighbour spacing proxy = bbox diag / N^(1/3)
        diag = np.linalg.norm(np.ptp(s["interior"][:, :3], axis=0))
        sigma = jit * diag / max(len(s["interior"]) ** (1 / 3), 1)
        for reg in ("interior", "wall", "inlet", "outlet"):
            s[reg][:, :3] += rng.normal(0, sigma, s[reg][:, :3].shape)

    # 3. random translation (mostly absorbed by z-scoring; cheap robustness)
    tr = cfg_aug.get("translate", 0.0)
    if tr > 0:
        diag = np.linalg.norm(np.ptp(s["interior"][:, :3], axis=0))
        shift = rng.uniform(-tr, tr, 3) * diag
        for reg in ("interior", "wall", "inlet", "outlet"):
            s[reg][:, :3] += shift

    # 4. random interior point subsample (sensor dropout) — keep wall dense
    ns = cfg_aug.get("n_sensors", 0)
    if ns and ns < len(s["interior"]):
        idx = rng.choice(len(s["interior"]), ns, replace=False)
        s["interior"] = s["interior"][idx]
        if "eig_interior" in s:                     # keep invariant features row-aligned
            s["eig_interior"] = s["eig_interior"][idx]
        for key in ("interior_source_ids", "interior_canonical_xyz"):
            if key in s:
                s[key] = s[key][idx]
    return s
