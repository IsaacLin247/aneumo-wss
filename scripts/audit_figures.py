"""Phase A3 — visualization. Headless matplotlib (point-cloud scatter), so no display
or xvfb needed. One low-Re and one high-Re sample, each: |v| on an axial cut plane,
pressure on the same plane, wall pressure, provisional wall WSS. Plus a Re histogram.
Fixed colorbars with the numeric range printed on every panel.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import aneumo as A          # noqa: E402
from src.wss import provisional_wss  # noqa: E402

FIG = os.path.join(os.path.dirname(__file__), "..", "audit", "figures")
os.makedirs(FIG, exist_ok=True)

LOW = ("36", "0.001")    # Re ~105
HIGH = ("9", "0.004")    # Re ~472


def scatter(ax, xy, c, title, unit, cmap="viridis", vmin=None, vmax=None, s=2):
    vmin = c.min() if vmin is None else vmin
    vmax = c.max() if vmax is None else vmax
    sc = ax.scatter(xy[:, 0] * 1e3, xy[:, 1] * 1e3, c=c, s=s, cmap=cmap,
                    vmin=vmin, vmax=vmax, linewidths=0)
    ax.set_aspect("equal"); ax.set_xlabel("[mm]"); ax.set_ylabel("[mm]")
    ax.set_title(f"{title}\n[{vmin:.3g}, {vmax:.3g}] {unit}", fontsize=9)
    plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)


def cutplane(fs, axis=2, frac=0.5, half=0.0006):
    """Points within a thin slab perpendicular to `axis` at position frac of extent."""
    coord = fs["xyz"][:, axis]
    lo, hi = coord.min(), coord.max()
    c0 = lo + frac * (hi - lo)
    sel = np.abs(coord - c0) < half
    keep = [a for a in range(3) if a != axis]
    return fs["xyz"][sel][:, keep], sel


def sample_panel(case, m, tag):
    Re, U, D = A.reynolds(case, m)
    fs = A.split_fields(A.load(case, m, "internal"))
    wxyz2 = A.split_fields(A.load(case, m, "wall"))["xyz"][:, :2]
    wp = A.split_fields(A.load(case, m, "wall"))["p"] * A.RHO
    wss, wall_xyz = provisional_wss(case, m)

    p50, p90, p99 = np.percentile(wss, [50, 90, 99])
    xy, sel = cutplane(fs, axis=2)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    scatter(ax[0], xy, fs["speed"][sel], f"|v| axial cut", "m/s", "viridis")
    scatter(ax[1], xy, A.RHO * fs["p"][sel], "p axial cut", "Pa", "coolwarm")
    scatter(ax[2], wxyz2, wp, "wall pressure", "Pa", "coolwarm", s=4)
    # colorbar clipped to [p1,p99] so the field is legible despite LSQ tail outliers
    scatter(ax[3], wall_xyz[:, :2], np.clip(wss, *np.percentile(wss, [1, 99])),
            "wall WSS (provisional, clip p1-p99)", "Pa", "magma", s=4)
    fig.suptitle(f"{tag}: case {case}, m={m}  |  Re={Re:.0f}, U={U:.3f} m/s, "
                 f"D={D*1e3:.2f} mm  |  WSS median {p50:.2f}, p90 {p90:.2f}, "
                 f"p99 {p99:.1f}, max {wss.max():.0f} Pa (max is an LSQ artifact)",
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = f"{FIG}/sample_{tag}_case{case}_m{m}.png"
    fig.savefig(out, dpi=110); plt.close(fig)
    print(f"[fig] {out}  Re={Re:.0f}  WSS median={p50:.2f} p90={p90:.2f} "
          f"p99={p99:.1f} max={wss.max():.0f} Pa")
    return {"case": case, "m": m, "Re": round(float(Re), 1),
            "wss_median": float(p50), "wss_p90": float(p90),
            "wss_p99": float(p99), "wss_max": float(wss.max())}


def re_histogram():
    import csv
    Re = [float(r["Re"]) for r in csv.DictReader(
        open(os.path.join(FIG, "..", "reynolds.csv")))]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(Re, bins=24, color="#3b6", edgecolor="k")
    ax.set_xlabel("Reynolds number  Re = rho U D / mu")
    ax.set_ylabel("# (case, m) samples")
    ax.set_title(f"Reynolds distribution — 320 samples\n"
                 f"min {min(Re):.0f}, max {max(Re):.0f}, "
                 f"mean {np.mean(Re):.0f}, median {np.median(Re):.0f}")
    fig.tight_layout(); fig.savefig(f"{FIG}/reynolds_hist.png", dpi=120); plt.close(fig)
    print(f"[fig] {FIG}/reynolds_hist.png")


def main():
    re_histogram()
    stats = [sample_panel(*LOW, "LOW_Re"), sample_panel(*HIGH, "HIGH_Re")]
    print("WSS provisional summary:", stats)


if __name__ == "__main__":
    main()
