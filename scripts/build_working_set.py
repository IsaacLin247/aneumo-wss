"""Build the multi-geometry working set + a GEOMETRY-LEVEL train/test split (Phase D2/D3).

Splitting by geometry (not by (case,m)) is essential: the 8 flow conditions of one
geometry are ~Reynolds rescalings of the same shape, so a random (case,m) split leaks the
shape into test and measures trivial Re-interpolation. Here entire geometries are held out.

Writes working_set/<case>_m<m>.npz (downsampled) + working_set/split.json.
  python scripts/build_working_set.py --cases 1-40 --conds 0.001,0.0035,0.004 \
      --n-interior 30000 --test-frac 0.2
"""
import argparse, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import aneumo as A                    # noqa
from src.downsample import downsample_sample   # noqa

WS = os.path.join(ROOT, "working_set")


def parse_cases(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += [str(i) for i in range(int(a), int(b) + 1)]
        else:
            out.append(part)
    return [c for c in out if os.path.isdir(os.path.join(A.DATA_ROOT, c))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="1-40")
    ap.add_argument("--conds", default="0.001,0.0035,0.004")
    ap.add_argument("--n-interior", type=int, default=30000)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--test-cases", default=None,
                    help="comma list of geometries to force as test (preserve the split "
                         "when scaling data); overrides --test-frac")
    ap.add_argument("--skip-existing", action="store_true",
                    help="don't rebuild npz that already exist (no raw data needed for them)")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    os.makedirs(WS, exist_ok=True)
    cases = parse_cases(args.cases)
    conds = args.conds.split(",")

    for c in cases:
        for m in conds:
            if args.skip_existing and os.path.exists(f"{WS}/{c}_m{m}.npz"):
                continue
            ds = downsample_sample(c, m, n_interior=args.n_interior)
            np.savez_compressed(
                f"{WS}/{c}_m{m}.npz",
                interior=ds["interior"].astype(np.float32),
                wall=ds["wall"].astype(np.float32),
                wall_wss=ds["wall_wss"].astype(np.float32),
                inlet=ds["inlet"].astype(np.float32),
                outlet=ds["outlet"].astype(np.float32),
                case=int(c), m=float(m), Re=A.reynolds(c, m)[0])
        print(f"  built case {c} ({len(conds)} conds)")

    # split over all cases that actually have an npz (so scaling can add train shapes)
    present = sorted({os.path.basename(p).split("_m")[0]
                      for p in __import__("glob").glob(f"{WS}/*_m*.npz")}, key=int)
    if args.test_cases:                      # preserve a fixed held-out set when scaling
        test_cases = sorted([c for c in args.test_cases.split(",") if c in present], key=int)
        train_cases = sorted([c for c in present if c not in test_cases], key=int)
    else:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(present)
        n_test = max(1, int(round(args.test_frac * len(present))))
        test_cases = sorted(order[:n_test].tolist(), key=int)
        train_cases = sorted(order[n_test:].tolist(), key=int)
    split = {"train_cases": train_cases, "test_cases": test_cases, "conds": conds,
             "n_interior": args.n_interior, "seed": args.seed,
             "note": "geometry-level split; all conditions of a test geometry are test"}
    json.dump(split, open(f"{WS}/split.json", "w"), indent=2)
    print(f"\n[split] {len(train_cases)} train geometries, {len(test_cases)} test: "
          f"{test_cases}")
    print(f"[working set] {len(cases)*len(conds)} samples in {WS}/")


if __name__ == "__main__":
    main()
