"""Freeze four parent-disjoint development folds and matched diversity subsets.

Fold 0 preserves the historical split; the other three validation folds partition
the original 18 training parents. All six original final-test parents remain
reserved. This is reused development data, not a fresh external test. Selection
uses identities only. The shared benchmark loader reads scalar case/m metadata
and hashes files, but this script never loads solution or geometry field arrays.

Each fold uses the same complete source inventory. Diversity inventories reuse
the existing prepare_parent_diversity hard-link contract; --output-data must be
on the same filesystem as the source files. Outputs must be new directories.
"""

import argparse
from collections import Counter
import copy
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import prepare_parent_diversity as diversity
from src import benchmark


FOLD_SEED = 20261010
PILOT_OPTIMIZATION_SEED = 1234
ROLE_COUNTS = {"train": 18, "val": 6, "test": 6}
CONDITION = "0.001"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def _ids(values):
    return sorted(values, key=int)


def load_source(manifest_path, source_data_root=None):
    """Permit an explicit root relocation without changing identities or bytes."""
    manifest_path = Path(manifest_path).resolve()
    if source_data_root is None:
        source = benchmark.load_benchmark(manifest_path)
    else:
        raw = json.loads(manifest_path.read_text())
        original_root = Path(raw["dataset_root"])
        if not original_root.is_absolute():
            original_root = manifest_path.parent / original_root
        original_root = original_root.resolve()
        relocated = Path(source_data_root).expanduser().resolve()
        for row in raw["rows"]:
            path = Path(row["path"])
            if path.is_absolute():
                if not path.is_relative_to(original_root):
                    raise ValueError("Source row escapes its declared original data root")
                row["path"] = str(path.relative_to(original_root))
        raw["dataset_root"] = str(relocated)
        source = benchmark.validate_benchmark(raw, base_dir=manifest_path.parent)
    _validate_source(source)
    return source


def _validate_source(source):
    if (source.get("mode") != "parent_exclusive"
            or source.get("ready_for_parent_exclusive") is not True
            or source.get("conditions") != [CONDITION]
            or source.get("n_cases") != 90 or source.get("n_parents") != 30):
        raise ValueError("Require the complete 30-parent, 90-case, single-condition source benchmark")
    for role, expected in ROLE_COUNTS.items():
        counts = Counter(row["parent_id"] for row in source["rows"] if row["partition"] == role)
        if len(counts) != expected or set(counts.values()) != {3}:
            raise ValueError(f"Source {role} must contain exactly {expected} parents with three variants each")
    if any(not str(row["parent_id"]).isdigit() for row in source["rows"]):
        raise ValueError("Author parent IDs must be numeric for the frozen ordering rule")


def fold_assignments(source):
    _validate_source(source)
    original = {role: _ids({row["parent_id"] for row in source["rows"]
                            if row["partition"] == role}) for role in ROLE_COUNTS}
    development = set(original["train"]) | set(original["val"])
    shuffled = np.random.default_rng(FOLD_SEED).permutation(original["train"]).tolist()
    heldouts = [original["val"], *[_ids(shuffled[start:start + 6]) for start in (0, 6, 12)]]
    folds = [{"fold_id": index, "train": _ids(development - set(heldout)),
              "val": heldout, "test": original["test"]} for index, heldout in enumerate(heldouts)]
    coverage = Counter(parent for fold in folds for parent in fold["val"])
    if set(coverage) != development or set(coverage.values()) != {1}:
        raise ValueError("Each development parent must be held out exactly once")
    for fold in folds:
        roles = [set(fold[role]) for role in ROLE_COUNTS]
        if (any(roles[i] & roles[j] for i in range(3) for j in range(i))
                or [len(role) for role in roles] != [18, 6, 6]
                or set.union(*roles) != set.union(*(set(original[role]) for role in ROLE_COUNTS))):
            raise ValueError("Fold has leakage, omissions or invalid parent counts")
    return folds


def _identity(row):
    return tuple(row[key] for key in ("case_id", "condition", "parent_id", "sha256",
                                      "size_bytes", "ancestry_status", "ancestry_evidence"))


def _mapping(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case_id", "parent_id", "ancestry_evidence"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames}
                         for row in sorted(rows, key=lambda item: int(item["case_id"])))


def _check_lineage(child, parent, *, subset):
    expected = {_identity(row): row for row in parent["rows"]}
    actual = {_identity(row): row for row in child["rows"]}
    if (not actual.keys() <= expected.keys() or (not subset and actual.keys() != expected.keys())
            or len(actual) != len(child["rows"])):
        raise ValueError("Generated manifest changed source identity, bytes or ancestry")
    if subset:
        if any(row["partition"] != expected[key]["partition"] for key, row in actual.items()):
            raise ValueError("Diversity subset reassigned a source partition")
        for role in ("val", "test"):
            original = {key for key, row in expected.items() if row["partition"] == role}
            retained = {key for key, row in actual.items() if row["partition"] == role}
            if original != retained:
                raise ValueError("A diversity subset dropped or changed held-out samples")
    elif ({key for key, row in expected.items() if row["partition"] == "test"}
          != {key for key, row in actual.items() if row["partition"] == "test"}):
        raise ValueError("A development fold changed the reserved final-test cohort")


def _diversity_records(fold_manifest, fold_path, directory, plan):
    fold_sha = sha(fold_path)
    if (plan.get("kind") != "matched_training_parent_diversity"
            or plan.get("master_manifest_sha256") != fold_sha
            or plan.get("master_inventory_sha256") != fold_manifest["inventory_sha256"]
            or [replicate.get("replicate") for replicate in plan.get("replicates", [])] != [1, 2, 3]):
        raise ValueError("Diversity helper plan has invalid source lineage or replicate IDs")
    parent_train = {row["case_id"]: row for row in fold_manifest["rows"] if row["partition"] == "train"}
    records, wide_cases, narrow_parents = [], [], []
    for replicate in plan["replicates"]:
        record = {"replicate": replicate["replicate"], "pilot_optimization_seed": PILOT_OPTIMIZATION_SEED}
        for arm, parent_count in (("wide", 18), ("narrow", 6)):
            path = directory / replicate[f"{arm}_manifest"]
            if sha(path) != replicate[f"{arm}_manifest_sha256"]:
                raise ValueError("Diversity helper produced an unbound manifest")
            child = benchmark.load_benchmark(path)
            if child.get("subset_design") != {"replicate": replicate["replicate"],
                    "arm": arm, "master_manifest_sha256": fold_sha}:
                raise ValueError("Diversity manifest has invalid source lineage or arm identity")
            _check_lineage(child, fold_manifest, subset=True)
            train = [row for row in child["rows"] if row["partition"] == "train"]
            counts = Counter(row["parent_id"] for row in train)
            if len(train) != 18 or len(counts) != parent_count or set(counts.values()) != {18 // parent_count}:
                raise ValueError("Diversity subset does not implement its declared equal-count arm")
            retained = {row["case_id"] for row in train}
            excluded = set(parent_train) - retained
            retained_parents = set(counts)
            excluded_parents = {row["parent_id"] for row in parent_train.values()} - retained_parents
            record[arm] = {"manifest": str(path.resolve()), "manifest_sha256": sha(path),
                "inventory_sha256": child["inventory_sha256"], "training_geometry_count": len(train),
                "training_parent_count": len(counts), "training_case_ids": _ids(retained),
                "training_parent_ids": _ids(retained_parents),
                "excluded_training_case_ids": _ids(excluded),
                "excluded_training_parent_ids": _ids(excluded_parents),
                "excluded_training_geometry_count": len(excluded),
                "excluded_training_parent_count": len(excluded_parents),
                "excluded_validation_cases": [], "excluded_final_test_cases": [],
                "exclusion_basis": "Frozen training-only balanced parent/variant subset; no scores or fields"}
            if arm == "wide":
                wide_cases.extend(retained)
            else:
                narrow_parents.extend(retained_parents)
        records.append(record)
    if (len(records) != 3 or Counter(wide_cases) != Counter(parent_train.keys())
            or Counter(narrow_parents) != Counter({row["parent_id"] for row in parent_train.values()})):
        raise ValueError("Three diversity draws must cover every training variant/parent exactly once")
    return records


def prepare(manifest_path, output_data, output_metadata, *, source_data_root=None):
    manifest_path = Path(manifest_path).expanduser().resolve()
    source_sha = sha(manifest_path)
    source = load_source(manifest_path, source_data_root)
    data, meta = (Path(value).expanduser().resolve() for value in (output_data, output_metadata))
    source_root = Path(source["dataset_root"])
    if data.exists() or meta.exists():
        raise FileExistsError("Replication output-data and output-metadata must both be new directories")
    if (data.is_relative_to(source_root) or meta.is_relative_to(source_root)
            or data.is_relative_to(meta) or meta.is_relative_to(data)):
        raise ValueError("Output directories must be separate and outside the immutable source inventory")
    assignments = fold_assignments(source)
    implementation = {str(Path(path).resolve()): sha(path) for path in
                      (Path(__file__), inspect.getfile(diversity), inspect.getfile(benchmark))}
    plan = {"schema_version": 1, "kind": "aneumo_grouped_development_replication",
        "complete": False, "source_manifest": str(manifest_path), "source_manifest_sha256": source_sha,
        "source_inventory_sha256": source["inventory_sha256"], "source_data_root": str(source_root),
        "source_data_version": copy.deepcopy(source.get("data_version")),
        "source_root_override": source_data_root is not None,
        "implementation_sha256": implementation, "numpy_version": np.__version__,
        "fold_assignment_seed": FOLD_SEED, "pilot_optimization_seed": PILOT_OPTIMIZATION_SEED,
        "baseline_updates_per_run": 6750, "diversity_updates_per_run": 2250,
        "planned_baseline_runs": 4, "planned_diversity_runs": 24, "planned_optimizer_updates": 81000,
        "primary_endpoint": "Final-checkpoint validation parent-macro relative velocity L2",
        "secondary_endpoint": "Validation-selected checkpoint parent-macro relative velocity L2",
        "normalization_policy": "Fit normalization on each run's training subset only",
        "diversity_effect_scope": "Total-pipeline data-regime effect: subset-fitted coordinate scale changes physical pooling radius and subset-fitted velocity scale changes loss scaling; not a pure fixed-representation causal effect",
        "development_parent_ids": _ids(set(assignments[0]["train"]) | set(assignments[0]["val"])),
        "reserved_final_test_parent_ids": assignments[0]["test"], "condition": CONDITION,
        "fold0_preserves_original_roles": True, "development_validation_appearances_per_parent": 1,
        "fold_count": 4, "diversity_replicates_per_fold": 3,
        "selection_uses_field_values": False, "solution_field_arrays_loaded": 0,
        "test_field_arrays_loaded": 0, "test_evaluations": 0, "optimizer_updates": 0,
        "identity_reads": "Manifest integrity hashes all NPZ files and decodes only scalar case/m identities",
        "storage": "Baseline folds reference source inventory; diversity inventories use hard links",
        "claim_scope": "Reused-development grouped replication; fold0 already tuned; no fresh-test, independent-fold, patient-level or WSS claim",
        "repeat_unit": "Parent-grouped development fold and balanced training subset; optimizer seeds are not new anatomies",
        "folds": []}
    data.mkdir(parents=True, exist_ok=False)
    meta.mkdir(parents=True, exist_ok=False)
    try:
        for assignment in assignments:
            fold_id = assignment["fold_id"]
            directory = meta / f"fold{fold_id}"
            directory.mkdir()
            mapping, split = directory / "parents.csv", directory / "split.json"
            _mapping(mapping, source["rows"])
            _write(split, {role: assignment[role] for role in ROLE_COUNTS})
            fold = benchmark.build_benchmark(source_root, mapping, split, conditions=[CONDITION])
            _check_lineage(fold, source, subset=False)
            fold["replication_design"] = {"fold_id": fold_id, "source_manifest_sha256": source_sha,
                "source_inventory_sha256": source["inventory_sha256"], "fold_assignment_seed": FOLD_SEED,
                "source_data_version": copy.deepcopy(source.get("data_version")),
                "preserves_original_partition_assignments": fold_id == 0,
                "reserved_final_test_unchanged": True,
                "purpose": "Reused development holdout; source training/validation roles may change"}
            fold["dataset_root"] = os.path.relpath(source_root, directory)
            for row in fold["rows"]:
                point_path = Path(row["path"])
                row["path"] = str(point_path.relative_to(source_root) if point_path.is_absolute() else point_path)
            path = directory / "main_manifest.json"
            benchmark.write_benchmark(fold, path)
            loaded = benchmark.load_benchmark(path)
            subsets = diversity.prepare(path, data / f"fold{fold_id}", directory / "diversity")
            subset_plan = directory / "diversity" / "diversity_plan.json"
            record = {"fold_id": fold_id, "parents": {role: assignment[role] for role in ROLE_COUNTS},
                "pilot_optimization_seed": PILOT_OPTIMIZATION_SEED,
                "baseline_manifest": str(path), "baseline_manifest_sha256": sha(path),
                "baseline_inventory_sha256": loaded["inventory_sha256"],
                "baseline_training_geometry_count": 54, "baseline_training_parent_count": 18,
                "excluded_source_cases": [], "diversity_plan": str(subset_plan),
                "diversity_plan_sha256": sha(subset_plan),
                "diversity_replicates": _diversity_records(loaded, path, directory / "diversity", subsets)}
            plan["folds"].append(record)
        if sha(manifest_path) != source_sha or load_source(manifest_path, source_data_root) != source:
            raise RuntimeError("Source manifest, lineage or file bytes changed during preparation")
        if any(sha(path) != digest for path, digest in implementation.items()):
            raise RuntimeError("Preparation implementation changed during execution")
        plan["metadata_artifact_sha256"] = {str(path.relative_to(meta)): sha(path)
            for path in sorted(meta.rglob("*")) if path.is_file()}
        plan["complete"] = True
        _write(meta / "replication_plan.json", plan)
    except BaseException as exc:
        _write(meta / "preparation_failure.json", {"complete": False, "error_type": type(exc).__name__,
            "error": str(exc), "completed_folds": len(plan["folds"]),
            "source_manifest_sha256": source_sha, "policy": "Preserve partial outputs; no automatic reuse"})
        raise
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "output-data", "output-metadata"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--source-data-root", help="Relocate the complete source inventory; bytes and identities must match")
    args = parser.parse_args()
    plan = prepare(args.manifest, args.output_data, args.output_metadata, source_data_root=args.source_data_root)
    print(json.dumps({"complete": plan["complete"], "folds": len(plan["folds"]),
        "diversity_pairs": sum(len(fold["diversity_replicates"]) for fold in plan["folds"]),
        "final_test_parent_ids": plan["reserved_final_test_parent_ids"], "test_evaluations": 0}, indent=2))


if __name__ == "__main__":
    main()
