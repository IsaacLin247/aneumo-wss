"""QA audit of the derived WSS ground-truth labels (the prediction target). Answers:
  1. Stability   — how much does WSS move under reasonable reconstruction params
                   (order, k, band)? A trustworthy label is insensitive to them.
  2. Cross-check — 2nd-order LSQ vs an independent first-order normal finite-difference.
  3. Stokes law  — WSS should scale ~linearly with inlet flow at fixed geometry (low Re).
  4. Smoothness  — WSS should be spatially coherent on the wall (no salt-and-pepper).
  5. Physiology  — magnitudes vs the cerebral-aneurysm literature (~0.1-40 Pa).
  6. Coverage    — unresolved/zero nodes.
Writes audit/WSS_AUDIT.md + audit/figures/wss_audit_*.png.
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import aneumo as A                                        # noqa: E402
from src.wss import wall_normals, lsq_wall_gradient, wss_from_gradient  # noqa: E402
from src.aneumo import load, split_fields, MU                     # noqa: E402

AUD = os.path.join(os.path.dirname(__file__), "..", "audit")
FIG = os.path.join(AUD, "figures")


def wss_cfg(case, m, order, k, band):
    wall_xyz, n = wall_normals(case, m)
    inter = split_fields(load(case, m, "internal"))
    G = lsq_wall_gradient(wall_xyz, n, inter["xyz"], inter["U"],
                          k=k, band=band, order=order, weighted=False)
    mag, _ = wss_from_gradient(G, n)
    return mag, wall_xyz, n


def normal_fd_wss(case, m, probe=8e-5):
    """Independent estimate: sample interior velocity one probe-step inward along the
    wall normal (nearest interior point to x0 - probe*n), WSS ~ mu*|u_t|/probe."""
    wall_xyz, n = wall_normals(case, m)
    inter = split_fields(load(case, m, "internal"))
    tree = cKDTree(inter["xyz"])
    probe_pts = wall_xyz - probe * n
    d, idx = tree.query(probe_pts, k=1)
    U = inter["U"][idx]
    ut = np.linalg.norm(U - (np.einsum("ij,ij->i", U, n))[:, None] * n, axis=1)
    return MU * ut / probe


def main():
    os.makedirs(FIG, exist_ok=True)
    rep = {}

    # 1. stability across reconstruction params (case 1, m=0.0035)
    ref, _, _ = wss_cfg("1", "0.0035", 2, 96, 3e-4)
    grid = []
    for order in (1, 2):
        for k, band in [(64, 3e-4), (96, 3e-4), (128, 4e-4), (96, 2e-4)]:
            mag, _, _ = wss_cfg("1", "0.0035", order, k, band)
            rel = np.abs(mag - ref) / (np.abs(ref) + 1e-9)
            grid.append({"order": order, "k": k, "band_mm": band * 1e3,
                         "median": float(np.median(mag)),
                         "med_reldiff_vs_ref_%": round(float(np.median(rel)) * 100, 2)})
    rep["stability"] = grid

    # 2. cross-check: 2nd-order LSQ vs first-order normal finite difference
    fd = normal_fd_wss("1", "0.0035")
    lsq = ref
    ok = fd > 0
    corr = float(np.corrcoef(lsq[ok], fd[ok])[0, 1])
    rep["crosscheck_lsq_vs_normalFD"] = {
        "pearson_r": round(corr, 4),
        "median_lsq": round(float(np.median(lsq)), 3),
        "median_fd": round(float(np.median(fd[ok])), 3),
        "median_abs_reldiff_%": round(float(np.median(
            np.abs(lsq[ok] - fd[ok]) / (fd[ok] + 1e-9))) * 100, 2)}

    # 3. Stokes linearity: WSS_median vs inlet speed at fixed geometry
    lin = {}
    for c in ["1", "20", "40"]:
        U, W = [], []
        for m in A.CONDITIONS:
            mag, _, _ = wss_cfg(c, m, 2, 96, 3e-4)
            U.append(A.mean_inlet_speed(c, m)); W.append(np.median(mag))
        U, W = np.array(U), np.array(W)
        s = np.linalg.lstsq(U[:, None], W, rcond=None)[0][0]     # through-origin slope
        r2 = 1 - ((W - s * U) ** 2).sum() / ((W - W.mean()) ** 2).sum()
        lin[c] = {"slope_Pa_per_mps": round(float(s), 3), "R2_through_origin": round(float(r2), 5)}
    rep["stokes_linearity"] = lin

    # 4. spatial smoothness: each wall node's WSS vs mean of 8 nearest wall neighbours
    wall_xyz, _ = wall_normals("1", "0.0035")
    wt = cKDTree(wall_xyz)
    _, nn = wt.query(wall_xyz, k=9)
    local_mean = ref[nn[:, 1:]].mean(1)
    rough = np.abs(ref - local_mean) / (local_mean + 1e-9)
    rep["smoothness"] = {"median_local_reldev_%": round(float(np.median(rough)) * 100, 2),
                         "p95_local_reldev_%": round(float(np.percentile(rough, 95)) * 100, 2)}

    # 5. physiology + 6. coverage (dataset-wide from generated labels)
    import csv
    st = list(csv.DictReader(open(f"{AUD}/wss_labels_stats.csv")))
    med = np.array([float(r["wss_median"]) for r in st])
    mx = np.array([float(r["wss_max"]) for r in st])
    rep["physiology"] = {"per_sample_median_range_Pa": [round(float(med.min()), 2),
                                                        round(float(med.max()), 2)],
                         "per_sample_max_range_Pa": [round(float(mx.min()), 1),
                                                     round(float(mx.max()), 1)],
                         "all_below_60Pa": bool((mx < 60).all()),
                         "literature_cerebral_Pa": "~0.4-40 (sac low, parent vessel high)"}
    rep["coverage"] = {"zero_or_neg_nodes_case1": int((ref <= 0).sum()),
                       "n_wall_case1": int(len(ref))}

    # figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].scatter(fd[ok], lsq[ok], s=2, alpha=0.3)
    lim = [0, np.percentile(lsq[ok], 99)]
    ax[0].plot(lim, lim, "r--", lw=1); ax[0].set_xlim(lim); ax[0].set_ylim(lim)
    ax[0].set_xlabel("normal-FD WSS [Pa]"); ax[0].set_ylabel("2nd-order LSQ WSS [Pa]")
    ax[0].set_title(f"cross-check (r={corr:.3f})")
    for c in lin:
        U = [A.mean_inlet_speed(c, m) for m in A.CONDITIONS]
        W = [np.median(wss_cfg(c, m, 2, 96, 3e-4)[0]) for m in A.CONDITIONS]
        ax[1].plot(U, W, "o-", label=f"case {c} (R²={lin[c]['R2_through_origin']:.3f})")
    ax[1].set_xlabel("mean inlet speed [m/s]"); ax[1].set_ylabel("median WSS [Pa]")
    ax[1].set_title("Stokes linearity"); ax[1].legend(fontsize=8)
    ax[2].hist(np.log10(ref[ref > 0]), bins=40, color="#b5b")
    ax[2].set_xlabel("log10 WSS [Pa]"); ax[2].set_ylabel("wall nodes")
    ax[2].set_title(f"case1 WSS dist (median {np.median(ref):.1f} Pa)")
    fig.tight_layout(); fig.savefig(f"{FIG}/wss_audit_summary.png", dpi=120); plt.close(fig)

    json.dump(rep, open(f"{AUD}/wss_audit.json", "w"), indent=2)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
