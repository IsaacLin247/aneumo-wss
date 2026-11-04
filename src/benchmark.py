"""Immutable, file-verified benchmark manifests for Aneumo working sets.

Parent ancestry is accepted only from a supplied CSV with explicit evidence. This
module never infers ancestry from case numbers or geometry similarity. A supplied
cluster mapping supports a separate diagnostic mode whose ancestry stays unknown.
All NPZ files below dataset_root belong to the inventory; make an isolated dataset
directory for a different cohort. Relative dataset roots resolve beside the JSON,
and relative row paths resolve inside dataset_root. Loading verifies actual bytes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np

PARTITIONS = ("train", "val", "test")
MODES = ("parent_exclusive", "geometry_cluster_diagnostic")
SCHEMA_VERSION = 1


class BenchmarkError(ValueError):
    """Invalid provenance, split, inventory, or file identity."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise BenchmarkError(f"{label} must be a nonempty string")
    return value.strip()


def _case(value):
    text = str(value)
    if not re.fullmatch(r"[0-9]+", text) or int(text) < 1:
        raise BenchmarkError(f"Invalid case_id: {value!r}")
    return str(int(text))


def _condition(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise BenchmarkError(f"Invalid condition: {value!r}") from exc
    if not number.is_finite() or number <= 0:
        raise BenchmarkError(f"Invalid condition: {value!r}")
    return format(number.normalize(), "f")


def _root(path):
    result = Path(path).expanduser().resolve()
    if not result.is_dir():
        raise BenchmarkError(f"Dataset directory does not exist: {result}")
    return result


def _identity(path):
    match = re.fullmatch(r"([0-9]+)_m(.+)\.npz", path.name)
    if not match:
        raise BenchmarkError(f"Expected CASE_mFLOW.npz filename: {path}")
    case_id, condition = _case(match[1]), _condition(match[2])
    try:
        with np.load(path, allow_pickle=False) as sample:
            embedded_case = _case(sample["case"].item())
            embedded_flow = float(sample["m"].item())
    except (KeyError, ValueError, OSError) as exc:
        raise BenchmarkError(f"Cannot read scalar case/m identity in {path}: {exc}") from exc
    if embedded_case != case_id:
        raise BenchmarkError(f"Filename/embedded case mismatch: {path}")
    if not math.isfinite(embedded_flow) or not math.isclose(
            embedded_flow, float(condition), rel_tol=1e-6, abs_tol=1e-12):
        raise BenchmarkError(f"Filename/embedded condition mismatch: {path}")
    return case_id, condition


def _file_row(path, root):
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise BenchmarkError(f"Sample escapes dataset_root: {path}")
    case_id, condition = _identity(path)
    return {"case_id": case_id, "condition": condition,
            "path": path.relative_to(root).as_posix(),
            "sha256": sha256_file(path), "size_bytes": path.stat().st_size}


def _inventory_digest(rows, root):
    identities = []
    for row in rows:
        path = Path(row["path"])
        if path.is_absolute():
            path = path.relative_to(root)
        identities.append({key: row[key] for key in
                           ("case_id", "condition", "sha256", "size_bytes")}
                          | {"path": path.as_posix()})
    return _digest(sorted(identities, key=lambda row: row["path"]))


def _condition_coverage(rows, conditions=None):
    observed = defaultdict(set)
    for row in rows:
        observed[row["case_id"]].add(row["condition"])
    required = (set().union(*observed.values()) if conditions is None else
                {_condition(value) for value in conditions})
    if not required:
        raise BenchmarkError("The condition list is empty")
    for case_id, available in observed.items():
        if available != required:
            raise BenchmarkError(f"Incomplete condition inventory for case {case_id}: "
                                 f"missing={sorted(required - available)}, "
                                 f"unexpected={sorted(available - required)}")
    return sorted(required, key=Decimal)


def inventory_dataset(dataset_root, *, conditions=None):
    """Freeze all local sample identities; this is NOT a trainable benchmark."""
    root = _root(dataset_root)
    paths = sorted(root.rglob("*.npz"))
    if not paths:
        raise BenchmarkError(f"No NPZ files below {root}")
    rows, identities, files = [], set(), set()
    for path in paths:
        row = _file_row(path, root)
        identity = (row["case_id"], row["condition"])
        stat = path.stat()
        file_identity = (stat.st_dev, stat.st_ino)
        if identity in identities or file_identity in files:
            raise BenchmarkError(f"Duplicate sample identity or aliased file: {path}")
        identities.add(identity)
        files.add(file_identity)
        rows.append(row | {"partition": None, "parent_id": None, "group_id": None,
                           "ancestry_status": "unknown", "ancestry_evidence": None,
                           "group_evidence": None})
    expected = _condition_coverage(rows, conditions)
    return {"schema_version": SCHEMA_VERSION, "kind": "aneumo_inventory",
            "mode": "unassigned_inventory",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_root": str(root), "conditions": expected,
            "inventory_sha256": _inventory_digest(rows, root),
            "ancestry_status": "unknown", "ready_for_parent_exclusive": False,
            "n_cases": len({row["case_id"] for row in rows}),
            "n_parents": None, "n_groups": None,
            "readiness_blockers": ["No authoritative ancestry has been attached",
                                   "No train/val/test group assignment has been attached"],
            "rows": rows}


def _read_mapping(path, mode):
    group_column = "parent_id" if mode == "parent_exclusive" else "group_id"
    evidence_column = "ancestry_evidence" if mode == "parent_exclusive" else "group_evidence"
    result = {}
    with open(path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"case_id", group_column, evidence_column}
        if not required.issubset(reader.fieldnames or []):
            raise BenchmarkError(f"Mapping CSV requires columns: {sorted(required)}")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise BenchmarkError("Mapping CSV contains duplicate column names")
        for line, row in enumerate(reader, 2):
            case_id = _case(row["case_id"])
            if case_id in result:
                raise BenchmarkError(f"Duplicate case_id {case_id} in mapping line {line}")
            result[case_id] = {
                "group_id": _text(row[group_column], f"{group_column} line {line}"),
                "evidence": _text(row[evidence_column], f"{evidence_column} line {line}")}
    return result


def _split_assignment(split):
    if not isinstance(split, dict) or set(split) != set(PARTITIONS):
        raise BenchmarkError("Split JSON must have exactly train, val, test group-ID lists")
    assignment = {}
    for partition in PARTITIONS:
        groups = split[partition]
        if not isinstance(groups, list) or not groups:
            raise BenchmarkError(f"Partition {partition} must contain at least one whole group")
        for value in groups:
            group = _text(value, f"{partition} group ID")
            if group in assignment:
                raise BenchmarkError(f"Duplicate/overlapping group in split: {group}")
            assignment[group] = partition
    return assignment


def _read_split(path):
    with open(path, encoding="utf-8") as stream:
        return _split_assignment(json.load(stream))


def build_benchmark(dataset_root, mapping_csv, split_json, *,
                    mode="parent_exclusive", conditions=None):
    """Build from explicit ancestry/cluster evidence and explicit group partitions.

    Parent CSV columns: case_id,parent_id,ancestry_evidence. The caller attests the
    source is authoritative; preserving its bytes/evidence is not independent proof.
    Diagnostic CSV: case_id,group_id,group_evidence. Parent identity remains null.
    Split JSON: {"train": [group IDs], "val": [...], "test": [...]}.
    """
    if mode not in MODES:
        raise BenchmarkError(f"Unknown benchmark mode: {mode}")
    if mapping_csv is None:
        raise BenchmarkError("Explicit ancestry/cluster mapping CSV is required")
    inventory = inventory_dataset(dataset_root, conditions=conditions)
    mapping_path, split_path = Path(mapping_csv).resolve(), Path(split_json).resolve()
    mapping, assignment = _read_mapping(mapping_path, mode), _read_split(split_path)
    cases = {row["case_id"] for row in inventory["rows"]}
    if cases - mapping.keys():
        raise BenchmarkError(f"Missing ancestry/group mapping for cases: {sorted(cases - mapping.keys())}")
    groups = {mapping[case]["group_id"] for case in cases}
    if groups != assignment.keys():
        raise BenchmarkError(f"Split must assign exactly the inventoried groups: "
                             f"missing={sorted(groups - assignment.keys())}, "
                             f"unexpected={sorted(assignment.keys() - groups)}")
    authoritative = mode == "parent_exclusive"
    rows = []
    for row in inventory["rows"]:
        item = mapping[row["case_id"]]
        rows.append(row | {"partition": assignment[item["group_id"]],
                           "parent_id": item["group_id"] if authoritative else None,
                           "group_id": item["group_id"],
                           "ancestry_status": "authoritative_mapping_supplied" if authoritative else "unknown",
                           "ancestry_evidence": item["evidence"] if authoritative else None,
                           "group_evidence": item["evidence"]})
    manifest = {key: inventory[key] for key in
                ("schema_version", "created_at", "dataset_root", "conditions", "inventory_sha256")}
    manifest.update(kind="aneumo_benchmark", mode=mode, rows=rows,
                    ancestry_status="authoritative_mapping_supplied" if authoritative else "unknown",
                    ready_for_parent_exclusive=authoritative,
                    n_cases=len(cases), n_groups=len(groups),
                    n_parents=len(groups) if authoritative else None,
                    claim_scope=("parent-exclusive according to supplied ancestry evidence" if authoritative
                                 else "geometry-cluster diagnostic; parent ancestry unknown"),
                    provenance={"mapping_csv": str(mapping_path),
                                "mapping_sha256": sha256_file(mapping_path),
                                "split_json": str(split_path),
                                "split_sha256": sha256_file(split_path),
                                "split_groups": {partition: sorted(group for group, part in assignment.items()
                                                                    if part == partition)
                                                 for partition in PARTITIONS},
                                "mapping_records": {case: mapping[case] for case in sorted(cases)}})
    validate_benchmark(manifest)
    return manifest


def validate_benchmark(manifest, *, base_dir=None):
    """Validate schema, source records, all partitions, current inventory and hashes.

    Returns a copy with absolute file paths. There is deliberately no option to
    skip file verification on the training path.
    """
    if not isinstance(manifest, dict) or manifest.get("kind") != "aneumo_benchmark":
        raise BenchmarkError("Expected a trainable aneumo_benchmark, not an inventory/legacy split")
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("mode") not in MODES:
        raise BenchmarkError("Unsupported schema_version or benchmark mode")
    if "folds" in manifest:
        raise BenchmarkError("One manifest describes one complete split; separate manifests are required for folds")
    root = Path(_text(manifest.get("dataset_root"), "dataset_root"))
    if not root.is_absolute():
        if base_dir is None:
            raise BenchmarkError("Relative dataset_root requires the manifest directory")
        root = Path(base_dir) / root
    root = _root(root)
    rows = manifest.get("rows")
    if not isinstance(rows, list) or not rows:
        raise BenchmarkError("Benchmark rows must be a nonempty list")
    provenance = manifest.get("provenance", {})
    if not isinstance(provenance, dict):
        raise BenchmarkError("Missing provenance")
    records = provenance.get("mapping_records")
    if not isinstance(records, dict):
        raise BenchmarkError("Missing embedded mapping_records")
    split_assignment = _split_assignment(provenance.get("split_groups"))
    for name in ("mapping_sha256", "split_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(provenance.get(name, ""))):
            raise BenchmarkError(f"Missing/invalid provenance {name}")
    authoritative = manifest["mode"] == "parent_exclusive"
    seen, paths, inodes = set(), set(), set()
    assignments = {"case_id": {}, "group_id": {}, "parent_id": {}}
    normalized, counts = [], Counter()
    required = {"case_id", "condition", "path", "partition", "parent_id", "group_id",
                "ancestry_status", "ancestry_evidence", "sha256", "size_bytes", "group_evidence"}
    for raw in rows:
        if not isinstance(raw, dict) or not required.issubset(raw):
            raise BenchmarkError(f"Every row requires fields: {sorted(required)}")
        row = dict(raw)
        case, condition = _case(row["case_id"]), _condition(row["condition"])
        if row["case_id"] != case or row["condition"] != condition:
            raise BenchmarkError("case_id and condition must be canonical strings")
        partition = row["partition"]
        if partition not in PARTITIONS:
            raise BenchmarkError(f"Invalid partition: {partition!r}")
        group = _text(row["group_id"], "group_id")
        if row["group_id"] != group:
            raise BenchmarkError("group_id must have no surrounding whitespace")
        evidence = _text(row["group_evidence"], "group_evidence")
        if records.get(case) != {"group_id": group, "evidence": evidence}:
            raise BenchmarkError(f"Row differs from supplied mapping record for case {case}")
        if split_assignment.get(group) != partition:
            raise BenchmarkError(f"Row differs from supplied split assignment for group {group}")
        if authoritative:
            if row["ancestry_status"] != "authoritative_mapping_supplied" or row["parent_id"] != group:
                raise BenchmarkError("Parent-exclusive mode requires supplied parent ancestry for every row")
            if _text(row["ancestry_evidence"], "ancestry_evidence") != evidence:
                raise BenchmarkError("Ancestry evidence differs from mapping evidence")
        elif row["parent_id"] is not None or row["ancestry_status"] != "unknown" or row["ancestry_evidence"] is not None:
            raise BenchmarkError("Diagnostic clusters must keep parent ancestry unknown")
        for key, lookup in assignments.items():
            value = row[key]
            if value is None:
                continue
            if value in lookup and lookup[value] != partition:
                raise BenchmarkError(f"{key} {value} crosses partitions")
            lookup[value] = partition
        path = Path(_text(row["path"], "path"))
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise BenchmarkError(f"Missing file or path outside dataset_root: {path}")
        stat = path.stat()
        inode = (stat.st_dev, stat.st_ino)
        identity = (case, condition)
        if identity in seen or path in paths or inode in inodes:
            raise BenchmarkError(f"Duplicate sample identity or actual file: {path}")
        seen.add(identity)
        paths.add(path)
        inodes.add(inode)
        if _identity(path) != identity:
            raise BenchmarkError(f"Manifest/embedded sample identity mismatch: {path}")
        if row["size_bytes"] != stat.st_size or row["sha256"] != sha256_file(path):
            raise BenchmarkError(f"File content/size changed since inventory: {path}")
        row["path"] = str(path)
        normalized.append(row)
        counts[partition] += 1
    if any(counts[partition] == 0 for partition in PARTITIONS):
        raise BenchmarkError("train, val and test must each contain at least one whole group")
    current_files = list(root.rglob("*.npz"))
    current_paths = {path.resolve() for path in current_files}
    if paths != current_paths or len(current_files) != len(paths):
        raise BenchmarkError("Manifest is not the complete current NPZ inventory; files added or omitted")
    if set(records) != {row["case_id"] for row in normalized}:
        raise BenchmarkError("Embedded mapping records must match inventoried cases exactly")
    if set(split_assignment) != set(assignments["group_id"]):
        raise BenchmarkError("Split groups must match inventoried groups exactly")
    if (manifest.get("n_cases") != len(assignments["case_id"])
            or manifest.get("n_groups") != len(assignments["group_id"])
            or manifest.get("n_parents") != (len(assignments["parent_id"]) if authoritative else None)
            or manifest.get("ready_for_parent_exclusive") is not authoritative
            or manifest.get("ancestry_status") != ("authoritative_mapping_supplied" if authoritative else "unknown")):
        raise BenchmarkError("Readiness/count summary disagrees with validated rows")
    conditions = manifest.get("conditions")
    if not isinstance(conditions, list) or not conditions or len(set(conditions)) != len(conditions):
        raise BenchmarkError("conditions must be a nonempty unique list")
    expected = _condition_coverage(normalized, conditions)
    if conditions != expected:
        raise BenchmarkError("conditions must be canonical and numerically sorted")
    if manifest.get("inventory_sha256") != _inventory_digest(normalized, root):
        raise BenchmarkError("Inventory digest mismatch")
    return dict(manifest, dataset_root=str(root), rows=normalized)


def load_benchmark(path):
    """Load and strictly verify before loading models, checkpoints or scalers."""
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    return validate_benchmark(manifest, base_dir=path.parent)


def write_benchmark(manifest, path):
    """Write once; never replace a prior benchmark or inventory."""
    path = Path(path).expanduser().absolute()
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable manifest: {path}")
    if manifest.get("kind") == "aneumo_benchmark":
        validate_benchmark(manifest, base_dir=path.parent)
    elif manifest.get("kind") != "aneumo_inventory":
        raise BenchmarkError("Unknown manifest kind")
    payload = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    return path
