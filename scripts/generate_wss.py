"""Generate WSS ground-truth labels for the Aneumo dataset (Poiseuille-validated
2nd-order LSQ near-wall reconstruction; see scripts/validate_wss_poiseuille.py).

Writes, per (case, m):  data/extracted/<case>/npy/m=<m>/array_wss_<case>.npy
  shape (Nwall, 5): columns [x, y, z, wss_magnitude_Pa, 0]  (col 4 reserved)
The wall-node ORDER matches wall.vtp / array_wall (both from the same wall patch).
Also writes audit/wss_labels_stats.csv (per-sample robust WSS stats).

Parallel across CPU cores. Usage:
  python scripts/generate_wss.py [--cases 1,2,..] [--conds 0.0035,..] [--workers N]
"""
import os, sys, csv, argparse
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import aneumo as A          # noqa: E402
from src.wss import wall_wss         # noqa: E402

AUD = os.path.join(os.path.dirname(__file__), "..", "audit")


def one(args):
    case, m = args
    try:
        mag, wall_xyz = wall_wss(case, m)
        out = np.zeros((len(mag), 5))
        out[:, :3] = wall_xyz
        out[:, 3] = mag
        np.save(A.npy_path(case, m, "wall").replace("array_wall", "array_wss"), out)
        p = np.percentile(mag, [50, 90, 99])
        return {"case": case, "m": m, "n_wall": len(mag), "wss_mean": float(mag.mean()),
                "wss_median": float(p[0]), "wss_p90": float(p[1]),
                "wss_p99": float(p[2]), "wss_max": float(mag.max())}
    except Exception as e:  # noqa: BLE001
        return {"case": case, "m": m, "error": f"{type(e).__name__}: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=None)
    ap.add_argument("--conds", default=None)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    args = ap.parse_args()
    cases = args.cases.split(",") if args.cases else A.cases()
    conds = args.conds.split(",") if args.conds else A.CONDITIONS
    jobs = [(c, m) for c in cases for m in conds]
    print(f"[wss] {len(jobs)} samples, {args.workers} workers")

    rows = []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one, jobs), 1):
            rows.append(r)
            tag = r.get("error", f"median {r.get('wss_median', float('nan')):.2f} Pa")
            print(f"  [{i}/{len(jobs)}] case {r['case']} m={r['m']}: {tag}")

    rows.sort(key=lambda r: (int(r["case"]), float(r["m"])))
    fields = ["case", "m", "n_wall", "wss_mean", "wss_median", "wss_p90",
              "wss_p99", "wss_max", "error"]
    with open(f"{AUD}/wss_labels_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    errs = [r for r in rows if "error" in r]
    print(f"[wss] done: {len(rows)-len(errs)} ok, {len(errs)} errors -> "
          f"{AUD}/wss_labels_stats.csv")
    if errs:
        for r in errs[:5]:
            print("  ERR", r["case"], r["m"], r["error"])


if __name__ == "__main__":
    main()
