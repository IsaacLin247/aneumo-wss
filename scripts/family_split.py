"""Family-level train/test split (leakage fix, 2026-08-29).

Aneumo synthesizes its 10,660 geometries by deforming 427 real parent aneurysms
(arXiv:2505.14717), and a chamfer audit shows adjacent case IDs are same-parent morphs at
~20% of the typical inter-geometry distance. A geometry-level split therefore leaks: every
held-out shape has a same-family sibling in train, and "unseen geometry" error is partly
within-family interpolation (the same over-claim the sibling WSSPIDON project retracted).

This script clusters geometries into shape families by single-linkage on symmetric chamfer
distance between normalized wall clouds (families sit ~0.04, background ~0.19; default
threshold 0.10), then holds out WHOLE families. Writes working_set/split_family.json;
--apply also overwrites split.json (back up first).
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WS = os.path.join(ROOT, "working_set")


def load_walls(n_pts=2500, seed=0):
    rng = np.random.default_rng(seed)
    walls = {}
    for f in sorted(glob.glob(os.path.join(WS, "*_m0.001.npz"))):
        c = int(os.path.basename(f).split("_m")[0])
        w = np.load(f)["wall"][:, :3]
        w = w[rng.choice(len(w), min(n_pts, len(w)), replace=False)]
        w = w - w.mean(0)
        walls[c] = w / (np.sqrt((w ** 2).sum(1).mean()) + 1e-12)
    return walls


def chamfer(a, b):
    return 0.5 * (cKDTree(b).query(a, k=1)[0].mean() + cKDTree(a).query(b, k=1)[0].mean())


def cluster(walls, thresh):
    cs = sorted(walls)
    n = len(cs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = chamfer(walls[cs[i]], walls[cs[j]])
    # single-linkage union-find at the threshold
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i in range(n):
        for j in range(i + 1, n):
            if D[i, j] < thresh:
                parent[find(i)] = find(j)
    fams = {}
    for i, c in enumerate(cs):
        fams.setdefault(find(i), []).append(c)
    return sorted(fams.values(), key=lambda f: f[0]), D, cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresh", type=float, default=0.10, help="chamfer family threshold")
    ap.add_argument("--test-frac", type=float, default=0.12, help="fraction of geoms held out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--apply", action="store_true", help="also overwrite split.json")
    args = ap.parse_args()

    walls = load_walls()
    fams, D, cs = cluster(walls, args.thresh)
    sizes = sorted(len(f) for f in fams)
    print(f"{len(cs)} geometries -> {len(fams)} families "
          f"(sizes: min {sizes[0]}, median {sizes[len(sizes)//2]}, max {sizes[-1]})")
    for f in fams:
        if len(f) > 1:
            print("  family:", f)

    # hold out whole families totalling ~test_frac of geometries (prefer multi-member
    # families so the test actually measures cross-family transfer; deterministic in seed)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(fams))
    target = max(4, int(round(args.test_frac * len(cs))))
    test = []
    for k in order:
        if len(test) >= target:
            break
        test.extend(fams[k])
    test = sorted(test, key=int)
    train = sorted((c for c in cs if c not in test), key=int)

    # verify: no test geometry within thresh of any train geometry
    leaks = []
    for t in test:
        i = cs.index(t)
        dmin, cmin = min((D[i, cs.index(c)], c) for c in train)
        if dmin < args.thresh:
            leaks.append((t, cmin, dmin))
    print(f"\nsplit: {len(train)} train / {len(test)} test geoms | test = {test}")
    print("leak check:", "CLEAN (no test geom within "
          f"{args.thresh} of train)" if not leaks else f"LEAKED: {leaks}")

    split = {"train_cases": [str(c) for c in train], "test_cases": [str(c) for c in test],
             "conds": ["0.001", "0.0035", "0.004"],
             "note": f"FAMILY-level split (chamfer<{args.thresh} single-linkage; "
                     f"whole families held out; seed {args.seed})"}
    out = os.path.join(WS, "split_family.json")
    json.dump(split, open(out, "w"), indent=2)
    print(f"wrote {out}" + ("" if not args.apply else " + applied to split.json"))
    if args.apply:
        json.dump(split, open(os.path.join(WS, "split.json"), "w"), indent=2)
    sys.exit(1 if leaks else 0)


if __name__ == "__main__":
    main()
