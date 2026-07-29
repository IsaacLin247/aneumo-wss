"""Phase A1/A2 — per-sample inventory + Reynolds audit over the whole dataset.

Writes:
  audit/inventory_counts.csv   node counts + on-disk sizes per (case, m)
  audit/reynolds.csv           Re, U, D per (case, m)
  audit/field_stats.csv        per-field min/max/mean/std for a representative subset
  audit/summary.json           dataset-level rollups
No modeling — pure measurement.
"""
import os, sys, json, csv
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import aneumo as A  # noqa: E402

AUD = os.path.join(os.path.dirname(__file__), "..", "audit")
os.makedirs(AUD, exist_ok=True)

# Representative subset for full field statistics (span the geometry range).
STAT_CASES = ["1", "10", "20", "30", "40"]
STAT_CONDS = ["0.001", "0.0035", "0.004"]


def file_size_mb(case, m):
    return sum(os.path.getsize(A.npy_path(case, m, r)) for r in A.REGIONS) / 1e6


def main():
    cases = A.cases()
    print(f"[audit] {len(cases)} cases x {len(A.CONDITIONS)} conditions")

    # --- counts + sizes (cheap: mmap shapes) ---
    counts = []
    for c in cases:
        for m in A.CONDITIONS:
            row = {"case": c, "m": m}
            tot = 0
            for r in A.REGIONS:
                n = A.load(c, m, r, mmap=True).shape[0]
                row[r] = n
                tot += n
            row["total"] = tot
            row["size_mb"] = round(file_size_mb(c, m), 2)
            counts.append(row)
    with open(f"{AUD}/inventory_counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "m", "total", *A.REGIONS, "size_mb"])
        w.writeheader(); w.writerows(counts)

    # --- Reynolds audit (all case x m) ---
    re_rows = []
    for c in cases:
        D = A.inlet_diameter(c)
        for m in A.CONDITIONS:
            Re, U, _ = A.reynolds(c, m)
            re_rows.append({"case": c, "m": m, "Re": round(Re, 1),
                            "U_inlet_mps": round(U, 4), "D_inlet_mm": round(D * 1e3, 4)})
    with open(f"{AUD}/reynolds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "m", "Re", "U_inlet_mps", "D_inlet_mm"])
        w.writeheader(); w.writerows(re_rows)

    # --- field statistics (representative subset, full load) ---
    stat_rows = []
    for c in STAT_CASES:
        for m in STAT_CONDS:
            for r in A.REGIONS:
                fs = A.split_fields(A.load(c, m, r))
                series = {"v1": fs["U"][:, 0], "v2": fs["U"][:, 1], "v3": fs["U"][:, 2],
                          "|v|": fs["speed"], "p_kin": fs["p"],
                          "p_Pa": A.RHO * fs["p"]}
                for field, a in series.items():
                    stat_rows.append({
                        "case": c, "m": m, "region": r, "field": field,
                        "min": float(a.min()), "max": float(a.max()),
                        "mean": float(a.mean()), "std": float(a.std())})
    with open(f"{AUD}/field_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["case", "m", "region", "field",
                                          "min", "max", "mean", "std"])
        w.writeheader(); w.writerows(stat_rows)

    # --- rollups ---
    tot_counts = np.array([[r[k] for k in ("total", *A.REGIONS)] for r in counts])
    Re_all = np.array([r["Re"] for r in re_rows])
    D_all = np.array([A.inlet_diameter(c) * 1e3 for c in cases])
    summary = {
        "n_cases": len(cases), "n_conditions": len(A.CONDITIONS),
        "n_samples": len(counts),
        "node_counts": {k: {"min": int(tot_counts[:, i].min()),
                            "max": int(tot_counts[:, i].max()),
                            "mean": int(tot_counts[:, i].mean())}
                        for i, k in enumerate(("total", *A.REGIONS))},
        "size_mb_per_sample": {"min": min(r["size_mb"] for r in counts),
                               "max": max(r["size_mb"] for r in counts)},
        "reynolds": {"min": float(Re_all.min()), "max": float(Re_all.max()),
                     "mean": float(Re_all.mean()), "median": float(np.median(Re_all))},
        "inlet_diameter_mm": {"min": float(D_all.min()), "max": float(D_all.max()),
                              "mean": float(D_all.mean())},
        "units": {"xyz": "m", "p": "kinematic m^2/s^2 (Pa = rho*p, rho=1060)",
                  "U": "m/s", "WSS": "NOT SHIPPED — derived, Pa"},
        "fields_present": ["p", "U"], "wss_present": False,
    }
    with open(f"{AUD}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
