"""Count parent overlap in the Aneumo authors' released DeepONet train/validation lists.

Fetches two small CSV files from the preserved author commit and reports how many
validation cases have a same-parent sibling in training. Standard library only.

    python official_split_overlap.py
"""
import collections
import csv
import hashlib
import io
import urllib.request

COMMIT = "acd8b2b956db0692868e62cddbbc04b6649a5188"
BASE = f"https://raw.githubusercontent.com/cloud2009/Aneumo/{COMMIT}/cfd_opt_deeponet/data/"
EXPECTED = {
    "train.csv": "024ba47cc65e24563432f598409237cc2de7b34d1158e6889c51b4ae4095c49f",
    "val.csv": "f3b440558296638b36327a9c64db0f3744bf2058b802ce35022fff83d906831a",
}


def load(name):
    raw = urllib.request.urlopen(BASE + name, timeout=60).read()
    digest = hashlib.sha256(raw).hexdigest()
    status = "matches" if digest == EXPECTED[name] else "DIFFERS from"
    print(f"{name}: sha256 {digest} ({status} the 2026-11-06 record)")
    rows = csv.DictReader(io.StringIO(raw.decode()))
    return [(r["case_id"], r["connect"].split("_deform_")[0]) for r in rows]


train, val = load("train.csv"), load("val.csv")
train_parents = {p for _, p in train}
val_parents = {p for _, p in val}
print("train cases", len(train), "parents", len(train_parents))
print("val cases", len(val), "parents", len(val_parents))
print("val parents also in train:", len(val_parents & train_parents), "of", len(val_parents))
leaked = sum(1 for _, p in val if p in train_parents)
print("val cases with a same-parent sibling in train:", leaked, "of", len(val))
print("train variants per parent:", sorted(set(collections.Counter(p for _, p in train).values())))
print("val variants per parent:", sorted(set(collections.Counter(p for _, p in val).values())))
