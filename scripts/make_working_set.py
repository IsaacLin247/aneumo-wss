"""Phase B — build the small working set for fast iteration + verify the downsampling
preserves field statistics and near-wall resolution.

Working set: a handful of geometries spanning the Re range, a few flow conditions each,
downsampled to ~30k interior nodes (all wall nodes kept). Saved as compressed npz under
working_set/ for the data loader. Also writes working_set/downsample_check.csv comparing
field distributions before/after.
"""
import os, sys, csv
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import aneumo as A                    # noqa: E402
from src.downsample import downsample_sample   # noqa: E402

WS = os.path.join(os.path.dirname(__file__), "..", "working_set")
os.makedirs(WS, exist_ok=True)

# geometries spanning the Re range (by inlet diameter / index) x 3 conditions
CASES = ["1", "9", "10", "20", "30", "36", "40"]
CONDS = ["0.001", "0.0035", "0.004"]
N_INTERIOR = 30_000


def stats(a):
    return np.array([a.min(), a.max(), a.mean(), a.std()])


def main():
    rows = []
    for c in CASES:
        for m in CONDS:
            full_i = A.load(c, m, "internal")
            ds = downsample_sample(c, m, n_interior=N_INTERIOR)
            np.savez_compressed(
                f"{WS}/{c}_m{m}.npz",
                interior=ds["interior"].astype(np.float32),
                wall=ds["wall"].astype(np.float32),
                wall_wss=ds["wall_wss"].astype(np.float32),
                inlet=ds["inlet"].astype(np.float32),
                outlet=ds["outlet"].astype(np.float32),
                case=int(c), m=float(m), Re=A.reynolds(c, m)[0])
            # verify: compare interior field stats full vs downsampled
            for col, name in [(3, "p"), (4, "u"), (5, "v"), (6, "w")]:
                sf, sd = stats(full_i[:, col]), stats(ds["interior"][:, col])
                rows.append({
                    "case": c, "m": m, "field": name,
                    "n_full": len(full_i), "n_ds": len(ds["interior"]),
                    "n_near_shell": ds["n_near_shell"],
                    "mean_full": round(float(sf[2]), 6), "mean_ds": round(float(sd[2]), 6),
                    "std_full": round(float(sf[3]), 6), "std_ds": round(float(sd[3]), 6),
                    # mean shift in units of the field's own spread (effect size;
                    # robust when the mean is ~0, as for velocity components)
                    "mean_shift_sigma": round(abs(sd[2] - sf[2]) /
                                              (sf[3] + 1e-9), 4),
                    "std_drift_%": round(100 * abs(sd[3] - sf[3]) /
                                        (abs(sf[3]) + 1e-9), 3)})
            print(f"  {c} m={m}: {len(full_i)}->{len(ds['interior'])} interior "
                  f"(near-shell {ds['n_near_shell']}), wall {len(ds['wall'])}")

    with open(f"{WS}/downsample_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    ms = max(r["mean_shift_sigma"] for r in rows)
    sd = max(r["std_drift_%"] for r in rows)
    print(f"\n[working set] {len(CASES)*len(CONDS)} samples in {WS}/")
    print(f"[verify] worst interior mean-shift {ms:.3f} sigma, std drift {sd:.2f}% "
          f"-> {'OK' if ms < 0.1 and sd < 5 else 'CHECK'}")


if __name__ == "__main__":
    main()
