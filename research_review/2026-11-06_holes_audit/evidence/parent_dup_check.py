"""Geometry-only near-duplicate check across the 30 cohort parents.

Reads ONLY wall coordinates (columns 0-2 of the raw wall arrays). No velocity,
pressure, prediction, or error is read for any case, including reserved-test parents.
"""
import collections
import csv
import itertools
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

raw_root, parents_csv, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
TEST = {"100", "102", "128", "150", "279", "477"}
rows = list(csv.DictReader(open(parents_csv)))
parent_of = {r["case_id"]: r["parent_id"] for r in rows}
cases = sorted(parent_of, key=int)
rng = np.random.default_rng(0)
walls = {}
for c in cases:
    arr = np.load(f"{raw_root}/{c}/npy/m=0.001/array_wall_{c}.npy", mmap_mode="r")
    xyz = np.asarray(arr[:, :3], dtype=np.float64)
    if len(xyz) > 6000:
        xyz = xyz[rng.choice(len(xyz), 6000, replace=False)]
    walls[c] = xyz
rms = {c: float(np.sqrt(((w - w.mean(0)) ** 2).sum(1).mean())) for c, w in walls.items()}
scale = float(np.mean(list(rms.values())))
print("cases", len(cases), "parents", len(set(parent_of.values())), "mean RMS radius (m)", round(scale, 5))


def chamfer(a, b):
    ta, tb = cKDTree(a), cKDTree(b)
    return 0.5 * (tb.query(a)[0].mean() + ta.query(b)[0].mean())


centered = {c: (w - w.mean(0)) / scale for c, w in walls.items()}
rawn = {c: w / scale for c, w in walls.items()}
cen, raw = {}, {}
for a, b in itertools.combinations(cases, 2):
    cen[(a, b)] = chamfer(centered[a], centered[b])
    raw[(a, b)] = chamfer(rawn[a], rawn[b])

within = [d for (a, b), d in cen.items() if parent_of[a] == parent_of[b]]
cross = [d for (a, b), d in cen.items() if parent_of[a] != parent_of[b]]
print("centered Chamfer (units of mean RMS radius)")
print("  within-parent siblings: n", len(within), "min %.3f median %.3f max %.3f" % (min(within), np.median(within), max(within)))
print("  cross-parent pairs:     n", len(cross), "min %.3f p1 %.3f p5 %.3f median %.3f" % (min(cross), np.percentile(cross, 1), np.percentile(cross, 5), np.median(cross)))

pp = collections.defaultdict(list)
ppraw = collections.defaultdict(list)
for (a, b), d in cen.items():
    pa, pb = parent_of[a], parent_of[b]
    if pa != pb:
        key = tuple(sorted((pa, pb), key=int))
        pp[key].append(d)
        ppraw[key].append(raw[(a, b)])
ranked = sorted(pp.items(), key=lambda kv: min(kv[1]))
thr = max(within)
print("closest parent pairs (min over 9 variant pairs); within-parent max = %.3f" % thr)
out = []
for key, ds in ranked[:15]:
    flag = "TEST-INVOLVED" if (set(key) & TEST) else ""
    print("  parents %s-%s  min %.3f  median %.3f  raw-frame min %.3f  %s%s" % (
        key[0], key[1], min(ds), np.median(ds), min(ppraw[key]),
        "<= sibling range " if min(ds) <= thr else "", flag))
    out.append({"parents": key, "min": min(ds), "median": float(np.median(ds)), "raw_min": min(ppraw[key])})
print("nearest other parent for each reserved-test parent:")
for t in sorted(TEST, key=int):
    best = min(((min(ds), k) for k, ds in pp.items() if t in k), key=lambda x: x[0])
    other = best[1][0] if best[1][1] == t else best[1][1]
    print("  test parent %s -> nearest parent %s at %.3f" % (t, other, best[0]))
n_dup = sum(1 for _, ds in pp.items() if min(ds) <= thr)
print("parent pairs at or below the sibling range:", n_dup, "of", len(pp))
# raw-frame closeness: are any different parents co-registered in the scanner frame?
rawrank = sorted(ppraw.items(), key=lambda kv: min(kv[1]))[:6]
print("closest parent pairs in the RAW (uncentered) frame:")
for key, ds in rawrank:
    print("  parents %s-%s raw-frame min %.3f centered min %.3f" % (key[0], key[1], min(ds), min(pp[key])))
rawwithin = [d for (a, b), d in raw.items() if parent_of[a] == parent_of[b]]
print("raw-frame within-parent siblings: median %.3f max %.3f" % (np.median(rawwithin), max(rawwithin)))
json.dump({"scale_m": scale, "within_max": thr, "closest_pairs": out}, open(out_json, "w"), indent=1)
