import glob, json, os, re
WS = r"C:\aneumo\working_set"
by_case = {}
for f in glob.glob(os.path.join(WS, "*.npz")):
    m = re.match(r"(\d+)_m([\d.]+)\.npz", os.path.basename(f))
    if m: by_case.setdefault(int(m.group(1)), set()).add(m.group(2))
complete = sorted(c for c, conds in by_case.items() if {"0.001", "0.0035", "0.004"} <= conds)
test = [c for c in complete if c <= 16]
train = [c for c in complete if c > 16]
split = {"train_cases": [str(c) for c in train], "test_cases": [str(c) for c in test],
         "conds": ["0.001", "0.0035", "0.004"],
         "note": "LADDER RUNG: train = family B (17-40) + all new-parent geoms; test = family A (1-16)"}
json.dump(split, open(os.path.join(WS, "split.json"), "w"), indent=2)
blocks = sorted({c // 400 for c in train})
print(f"LADDER_SPLIT train={len(train)} geoms (~{len(blocks) + 1} parent blocks) test={len(test)}")
