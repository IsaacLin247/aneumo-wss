"""Freeze matched-count anatomy-diversity subsets using TRAIN identities only.

Each of three replicates compares 18 parents x one variant against six parents x
three variants. Validation/test rows are identical to the master benchmark. No
field values or model errors determine selection. Data are hard-linked into
separate complete inventories; no existing output is reused.
"""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import load_benchmark, build_benchmark, write_benchmark


def prepare(manifest_path, output_data, output_metadata):
    manifest_path = Path(manifest_path).resolve()
    master = load_benchmark(manifest_path)
    if master["mode"] != "parent_exclusive" or master["conditions"] != ["0.001"]:
        raise ValueError("Expected the fixed parent-exclusive single-flow benchmark")
    groups = {}
    for row in master["rows"]:
        if row["partition"] == "train":
            groups.setdefault(row["parent_id"], []).append(row)
    if len(groups) != 18 or any(len(rows) != 3 for rows in groups.values()):
        raise ValueError("Diversity design requires exactly 18 training parents x 3 variants")
    heldout = [row for row in master["rows"] if row["partition"] != "train"]
    for role in ("val", "test"):
        rows = [r for r in heldout if r["partition"] == role]
        counts = {}
        for row in rows:
            counts[row["parent_id"]] = counts.get(row["parent_id"], 0) + 1
        if len(counts) != 6 or set(counts.values()) != {3}:
            raise ValueError("Validation and test each require six parents x three variants")
    data, meta = Path(output_data).resolve(), Path(output_metadata).resolve()
    if data.exists() or (meta / "diversity_plan.json").exists():
        raise FileExistsError("Diversity outputs must be new")
    parents = sorted(groups, key=int)
    shuffled = np.random.default_rng(20261006).permutation(parents).tolist()
    variant_rng = np.random.default_rng(20261007)
    variants = {parent: [sorted(groups[parent], key=lambda r: int(r["case_id"]))[i]
                         for i in variant_rng.permutation(3)] for parent in parents}
    plan = {"schema_version": 1, "kind": "matched_training_parent_diversity",
            "selection_uses_field_values": False, "parent_subset_seed": 20261006,
            "variant_order_seed": 20261007, "numpy_version": np.__version__,
            "master_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "master_inventory_sha256": master["inventory_sha256"],
            "heldout_policy": "Identical original validation/test parents and files in every subset; test never evaluated during development",
            "replicates": []}
    data.mkdir(parents=True, exist_ok=False)
    meta.mkdir(parents=True, exist_ok=True)
    for rep in range(3):
        narrow_parents = sorted(shuffled[6*rep:6*(rep+1)], key=int)
        choices = {"wide": [variants[parent][rep] for parent in parents],
                   "narrow": [row for parent in narrow_parents for row in groups[parent]]}
        record = {"replicate": rep+1, "narrow_parents": narrow_parents}
        for arm, selected in choices.items():
            name = f"diversity_rep{rep+1}_{arm}"
            dataset = data / name
            dataset.mkdir()
            rows = sorted(selected + heldout, key=lambda r: (int(r["case_id"]), r["condition"]))
            for row in rows:
                os.link(row["path"], dataset / Path(row["path"]).name)
            mapping = meta / f"{name}_parents.csv"
            with mapping.open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["case_id", "parent_id", "ancestry_evidence"])
                writer.writeheader()
                writer.writerows({k: row[k] for k in writer.fieldnames} for row in rows)
            split = {role: sorted({r["parent_id"] for r in rows if r["partition"] == role}, key=int)
                     for role in ("train", "val", "test")}
            split_path = meta / f"{name}_split.json"
            split_path.write_text(json.dumps(split, indent=2) + "\n")
            subset = build_benchmark(dataset, mapping, split_path, conditions=["0.001"])
            subset["dataset_root"] = os.path.relpath(dataset, meta)
            for row in subset["rows"]:
                row["path"] = Path(row["path"]).name
            subset["subset_design"] = {"replicate": rep+1, "arm": arm,
                                        "master_manifest_sha256": plan["master_manifest_sha256"]}
            output = meta / f"{name}.json"
            write_benchmark(subset, output)
            record[f"{arm}_manifest"] = output.name
            record[f"{arm}_manifest_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
            record[f"{arm}_train_cases"] = sorted([r["case_id"] for r in selected], key=int)
        plan["replicates"].append(record)
    with (meta / "diversity_plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return plan


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output-data", required=True)
    ap.add_argument("--output-metadata", required=True)
    args = ap.parse_args()
    plan = prepare(args.manifest, args.output_data, args.output_metadata)
    print(json.dumps({"replicates": len(plan["replicates"]), "training_samples_per_arm": 18,
                      "parent_subset_seed": plan["parent_subset_seed"],
                      "selection_uses_field_values": False}, indent=2))


if __name__ == "__main__":
    main()
