"""Check which parents a sequential case-ID block split would cut. Reads only the tracked CSV."""
import collections
import csv
import sys

rows = list(csv.DictReader(open(sys.argv[1])))
parent_of = {int(r["case_id"]): r["parent_id"] for r in rows}
by_parent = collections.defaultdict(list)
for c, p in parent_of.items():
    by_parent[p].append(c)


def block(lo, hi):
    return {parent_of[c] for c in range(lo, hi + 1) if c in parent_of}


for name, (t, v) in {
    "AB-GATr sizes 1093/1072/8495": ((1, 1093), (1094, 2165)),
    "Weidner train from 2159": ((1, 1093), (1094, 2158)),
}.items():
    test = block(*t)
    val = block(*v)
    train = block(v[1] + 1, 10660)
    print(name)
    print("  parents: test", len(test), "val", len(val), "train", len(train))
    print("  test/val shared parents", sorted(test & val, key=int))
    print("  val/train shared parents", sorted(val & train, key=int))
    print("  test/train shared parents", sorted(test & train, key=int))
    for p in sorted((test & val) | (val & train), key=int):
        cs = sorted(by_parent[p])
        print("   parent", p, "cases", cs[0], "-", cs[-1], "n", len(cs))
    n_test_clean = sum(1 for c in range(t[0], t[1] + 1) if parent_of.get(c) not in (val | train))
    print("  test cases whose parent appears nowhere else:", n_test_clean, "of", t[1] - t[0] + 1)
print("max test parent id", max(int(p) for p in block(1, 1093)))
cohort_test = {"100", "102", "128", "150", "279", "477"}
print("reserved six test parents case ranges:", {p: (min(by_parent[p]), max(by_parent[p])) for p in sorted(cohort_test, key=int)})
