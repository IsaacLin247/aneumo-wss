"""Phase B — downsampling for fast iteration.

Mentor spec: random-subsample interior nodes, keep wall nodes at a SEPARATELY controlled
(higher) fraction — wall matters more, WSS lives there. Uniform-random interior keeps the
field distribution unbiased (no drift). An optional thin near-wall boost keeps a minimum
fraction of the first boundary-layer shell so near-wall resolution is not thinned below
the bulk rate (the vessels are ~1.5 mm-radius and heavily boundary-layer meshed, so a wide
band would capture most of the lumen — keep it thin).
Inlet/outlet are small; kept whole.
"""
import numpy as np
from scipy.spatial import cKDTree

from .aneumo import load, npy_path


def downsample_sample(case, m, n_interior=40_000, wall_frac=1.0,
                      near_boost_band=5e-5, near_boost_frac=0.0, seed=1234):
    """Downsampled region arrays for one (case, m), plus the derived WSS label on the
    (kept) wall nodes. Interior = uniform-random to n_interior, but at least
    near_boost_frac of the thin near-wall shell (<= near_boost_band) is retained so the
    boundary layer keeps resolution. wall_frac<1 subsamples the wall (default keep all)."""
    rng = np.random.default_rng((seed + int(case) * 17 + int(round(float(m) * 1e5))))
    inter = load(case, m, "internal")
    wall = load(case, m, "wall")
    wss = np.load(npy_path(case, m, "wall").replace("array_wall", "array_wss"))[:, 3]

    nw = len(wall)
    keep_w = (np.sort(rng.choice(nw, int(round(wall_frac * nw)), replace=False))
              if wall_frac < 1.0 else np.arange(nw))

    n_int = min(n_interior, len(inter))
    base = rng.permutation(len(inter))[:n_int]           # uniform random subsample
    keep_i = set(base.tolist())
    n_near = 0
    if near_boost_band and near_boost_frac:
        d2w, _ = cKDTree(wall[keep_w, :3]).query(inter[:, :3], k=1)
        near = np.where(d2w <= near_boost_band)[0]
        n_near = len(near)
        want = int(round(near_boost_frac * n_near))
        have = np.intersect1d(near, base, assume_unique=False)
        if len(have) < want:                             # top up near-wall retention
            extra = rng.choice(np.setdiff1d(near, base), want - len(have),
                               replace=False)
            keep_i.update(extra.tolist())
    keep_i = np.sort(np.fromiter(keep_i, dtype=int))

    return {
        "case": case, "m": m,
        "interior": inter[keep_i],
        "wall": wall[keep_w],
        "wall_wss": wss[keep_w],
        "inlet": load(case, m, "inlet"),
        "outlet": load(case, m, "outlet"),
        "n_near_shell": int(n_near),
        "idx_interior": keep_i, "idx_wall": keep_w,
    }
