"""Summarize the recovered parent table for cohort sizing. Reads only the tracked CSV."""
import collections
import csv
import statistics
import sys

path = sys.argv[1]
rows = list(csv.DictReader(open(path)))
print("columns", list(rows[0].keys()))
par = collections.defaultdict(list)
for r in rows:
    par[r["parent_id"]].append(int(r["case_id"]))
counts = [len(v) for v in par.values()]
print("cases", len(rows), "parents", len(par))
print("variants per parent: min", min(counts), "median", statistics.median(counts), "max", max(counts))
print("parents with >=3 variants", sum(c >= 3 for c in counts), ">=8", sum(c >= 8 for c in counts), ">=10", sum(c >= 10 for c in counts))
tr = {p for p, v in par.items() if any(c <= 1000 for c in v)}
full = {p for p, v in par.items() if all(c <= 1000 for c in v)}
print("parents with any case <=1000 (transient + native WSS):", len(tr), "fully inside:", len(full))
print("parent ids with cases <=1000:", sorted(tr, key=int))
cohort = {"34", "49", "62", "88", "100", "102", "107", "125", "128", "139", "150", "156", "185", "186", "194", "201", "207", "226", "258", "279", "282", "341", "371", "425", "453", "477", "502", "528", "536", "584"}
print("existing 30-parent cohort overlap with transient range:", sorted(cohort & tr, key=int))
ids = sorted(int(p) for p in par)
print("parent id range", ids[0], ids[-1])
# contiguity of case ids per parent
noncontig = sum(1 for v in par.values() if max(v) - min(v) + 1 != len(v))
print("parents whose case ids are not one contiguous block:", noncontig)
for n_par, n_var in [(427, 1), (427, 3), (427, 8), (427, 10)]:
    n = sum(min(c, n_var) for c in counts)
    print(f"all parents x up to {n_var} variants: {n} geometries, ~{n*5.85/1000:.1f} GB network, ~{n*10.7/3600:.1f} h at the Oct 4 rate")
print(f"all 10660 at one flow: ~{10660*5.85/1000:.0f} GB, ~{10660*10.7/3600:.0f} h")
