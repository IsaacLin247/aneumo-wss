"""Bind corrected files to unchanged parent roles and diversity selections."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_parent_diversity import prepare as prepare_diversity
from src.benchmark import build_benchmark, write_benchmark


def identities(manifest):
    return {(row["case_id"], row["condition"], row["parent_id"], row["partition"])
            for row in manifest["rows"]}


def prepare(working_set, metadata_dir, diversity_data, original_manifest,
            parent_map, split_json, original_diversity_plan):
    working_set, metadata_dir, diversity_data, original_manifest, parent_map, split_json, original_diversity_plan = [
        Path(p).resolve() for p in (working_set, metadata_dir, diversity_data, original_manifest,
                                   parent_map, split_json, original_diversity_plan)]
    output = metadata_dir / "main_manifest.json"
    if output.exists() or diversity_data.exists() or (metadata_dir / "diversity_plan.json").exists():
        raise FileExistsError("Corrected manifests and diversity data must be new")
    preprocessing = json.loads((working_set / "preprocessing_manifest.json").read_text())
    if (preprocessing.get("kind") != "aneumo_active_volume_preprocessing"
            or preprocessing.get("complete") is not True
            or preprocessing.get("field_values_used_for_eligibility") is not False
            or preprocessing.get("n_cases") != 90 or preprocessing.get("n_parents") != 30):
        raise ValueError("Completed geometry-only active-volume preprocessing is required")
    old = json.loads(original_manifest.read_text())
    manifest = build_benchmark(working_set, parent_map, split_json, conditions=["0.001"])
    recorded = preprocessing.get("samples", [])
    expected_files = {s["output_path"]: (s["output_sha256"], s["output_size_bytes"],
                                      s["case_id"], s["condition"], s["parent_id"])
                      for s in recorded}
    observed_files = {Path(r["path"]).name: (r["sha256"], r["size_bytes"], r["case_id"],
                                           r["condition"], r["parent_id"])
                      for r in manifest["rows"]}
    if (len(recorded) != 90 or len(expected_files) != len(recorded)
            or observed_files != expected_files):
        raise ValueError("Prepared file inventory differs from completed preprocessing provenance")
    if identities(manifest) != identities(old):
        raise ValueError("Data correction changed frozen case, flow, parent or partition identities")
    manifest["dataset_root"] = os.path.relpath(working_set, metadata_dir)
    for row in manifest["rows"]:
        row["path"] = Path(row["path"]).name
    manifest["data_version"] = {
        "name": preprocessing["version"], "geometry_only_eligibility": True,
        "unchanged_parent_and_case_roles": True,
        "preprocessing_manifest_sha256": hashlib.sha256((working_set / "preprocessing_manifest.json").read_bytes()).hexdigest(),
        "previous_manifest_sha256": hashlib.sha256(original_manifest.read_bytes()).hexdigest(),
        "purpose": "Exclude unused native volume vertices; preserve previous dataset and all completed runs"}
    metadata_dir.mkdir(parents=True, exist_ok=True)
    write_benchmark(manifest, output)
    plan = prepare_diversity(output, diversity_data, metadata_dir)
    previous_plan = json.loads(original_diversity_plan.read_text())
    keys = ("replicate", "narrow_parents", "wide_train_cases", "narrow_train_cases")
    selections = lambda value: [{k: row[k] for k in keys} for row in value["replicates"]]
    if selections(plan) != selections(previous_plan):
        raise ValueError("Corrected diversity subsets changed the previously frozen identities")
    return {"manifest": str(output), "manifest_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "inventory_sha256": manifest["inventory_sha256"], "unchanged_parent_and_case_roles": True,
            "unchanged_diversity_selections": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("working-set", "metadata-dir", "diversity-data", "original-manifest", "parent-map", "split-json", "original-diversity-plan"):
        parser.add_argument("--" + name, required=True)
    print(json.dumps(prepare(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
