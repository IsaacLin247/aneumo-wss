"""Bounded velocity diagnostic using the historical 16/24 Aneumo cohorts.

The previously inspected historical test cohort is validation here. This runner
does not supply patient ancestry, create a third group, or perform a final test.
Its separate manifest kind is deliberately rejected by the parent benchmark API.
"""
import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_generalization import parser as training_parser, configuration
from scripts.run_retrieval import RetrievalBaseline, evaluate_retrieval
from src.benchmark import inventory_dataset, sha256_file, _read_mapping
from src.dataset import Normalizer, build_tensors, load_sample
from src.geometry_cache import GeometryFeatureCache
from src.models import build_model, forward_model
from src.train_gen import (train_generalization, set_seed, _supervised_loss,
                           _write_json, prepare_training_batch)

MODE = "two_cluster_validation_pilot"
CONDITIONS = ["0.001", "0.0035", "0.004"]
CLAIM = ("Historical two-cohort validation diagnostic; parent ancestry unknown; "
         "no independent test and no new-parent performance claim")


def _condition(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid mass-flow condition") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("Mass-flow condition must be finite and positive")
    return format(number.normalize(), "f")


def _checked_split(split):
    required = {"train_cases", "test_cases", "conds"}
    if not isinstance(split, dict) or not required.issubset(split) or set(split) - required - {"note"}:
        raise ValueError("Cluster split requires train_cases, test_cases, conds and optional note only")
    groups = {}
    for key in ("train_cases", "test_cases"):
        cases = split[key]
        if not isinstance(cases, list) or not cases:
            raise ValueError(f"{key} must be a nonempty list")
        canonical = [str(value) for value in cases]
        if any(not value.isdigit() or str(int(value)) != value or int(value) < 1 for value in canonical):
            raise ValueError("Case IDs must be canonical positive integers")
        if len(canonical) != len(set(canonical)):
            raise ValueError(f"Duplicate case in {key}")
        groups[key] = set(canonical)
    if groups["train_cases"] & groups["test_cases"]:
        raise ValueError("Historical cohorts overlap")
    if (groups["train_cases"] != {str(i) for i in range(1, 17)} or
            groups["test_cases"] != {str(i) for i in range(17, 41)}):
        raise ValueError("This bounded pilot requires historical cases 1-16 for train and 17-40 for validation")
    conditions = split["conds"]
    if not isinstance(conditions, list) or len(conditions) != 3:
        raise ValueError("Historical inventory must declare all three flow conditions")
    conditions = [_condition(value) for value in conditions]
    if len(set(conditions)) != 3 or set(conditions) != set(CONDITIONS):
        raise ValueError("Historical conditions must be 0.001, 0.0035, 0.004")
    if "note" in split and not isinstance(split["note"], str):
        raise ValueError("Legacy note must be a string")
    return groups


def build_pilot_manifest(dataset_root, cluster_split, condition="0.001", parent_map=None):
    """Freeze the complete existing inventory and the exact historical cohorts."""
    split_path = Path(cluster_split).expanduser().resolve()
    payload = split_path.read_bytes()
    split = json.loads(payload)
    groups = _checked_split(split)
    condition = _condition(condition)
    if condition not in CONDITIONS:
        raise ValueError("Selected condition is absent from the historical inventory")
    inventory = inventory_dataset(dataset_root, conditions=CONDITIONS)
    cases = {row["case_id"] for row in inventory["rows"]}
    if cases != groups["train_cases"] | groups["test_cases"]:
        raise ValueError("Current inventory must contain exactly every historical case 1-40")
    root = Path(inventory["dataset_root"])
    rows = []
    for row in inventory["rows"]:
        role = "train" if row["case_id"] in groups["train_cases"] else "val"
        group = "historical_train_cohort" if role == "train" else "historical_validation_cohort"
        rows.append(dict(row, path=str(root / row["path"]), partition=role,
                         group_id=group, parent_id=None, ancestry_status="unknown",
                         ancestry_evidence=None,
                         group_evidence="Frozen historical cohort assignment; not authoritative parent ancestry"))
    manifest = {"schema_version": 1, "kind": "aneumo_two_cluster_pilot", "mode": MODE,
            "dataset_root": str(root), "conditions": CONDITIONS,
            "selected_condition": condition, "inventory_sha256": inventory["inventory_sha256"],
            "source_split_path": str(split_path),
            "source_split_sha256": hashlib.sha256(payload).hexdigest(),
            "source_split_snapshot": split,
            "legacy_threshold_note_verified": False, "clustering_recomputed": False,
            "threshold_limitation": "The legacy threshold note is preserved, not endorsed; these are fixed historical cohorts.",
            "historical_test_role": "validation; already inspected during prior model development",
            "ancestry_status": "unknown", "ready_for_parent_exclusive": False,
            "n_parents": None, "n_groups": 2, "n_cases": 40, "n_inventory_samples": len(rows),
            "n_train_cases": 16, "n_validation_cases": 24, "n_test_samples": 0,
            "claim_scope": CLAIM, "rows": rows}
    if parent_map is not None:
        mapping_path = Path(parent_map).expanduser().resolve()
        mapping = _read_mapping(mapping_path, "parent_exclusive")
        if set(mapping) != cases:
            raise ValueError("Pilot ancestry mapping must cover exactly cases 1-40")
        by_role = {role: {mapping[case]["group_id"] for case in cases_in_role}
                   for role, cases_in_role in groups.items()}
        if (any(len(parents) != 1 for parents in by_role.values()) or
                by_role["train_cases"] & by_role["test_cases"]):
            raise ValueError("Pilot ancestry must identify one distinct parent per historical cohort")
        for row in rows:
            item = mapping[row["case_id"]]
            row.update(parent_id=item["group_id"], group_id=item["group_id"],
                       ancestry_status="authoritative_mapping_supplied",
                       ancestry_evidence=item["evidence"], group_evidence=item["evidence"])
        manifest.update(ancestry_status="authoritative_mapping_supplied", n_parents=2,
                        parent_map_path=str(mapping_path), parent_map_sha256=sha256_file(mapping_path),
                        claim_scope="Two-parent development diagnostic: one training parent, one repeatedly inspected validation parent; no independent test or population-level generalization claim")
    return manifest


def validate_pilot_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("kind") != "aneumo_two_cluster_pilot":
        raise ValueError("Expected the separate two-cluster pilot manifest")
    expected = build_pilot_manifest(manifest["dataset_root"], manifest["source_split_path"],
                                    manifest["selected_condition"], manifest.get("parent_map_path"))
    if manifest != expected:
        raise ValueError("Pilot manifest differs from the current complete inventory or frozen cluster split")
    return expected


def load_pilot_samples(manifest):
    """Recheck the full inventory, then bind parsed selected-flow data to its hashes."""
    manifest = validate_pilot_manifest(manifest)
    cohorts = {"train": [], "val": []}
    rows = []
    for row in manifest["rows"]:
        if row["condition"] != manifest["selected_condition"]:
            continue
        sample = load_sample(row["path"], expected_sha256=row["sha256"])
        sample.update({key: row[key] for key in
                       ("partition", "parent_id", "group_id", "ancestry_status", "ancestry_evidence")})
        sample["condition"] = row["condition"]
        sample["source_sha256"] = row["sha256"]
        cohorts[row["partition"]].append(sample)
        rows.append(row)
    return cohorts, rows


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--cluster-split", required=True)
    ap.add_argument("--parent-map", help="Optional authoritative ancestry CSV for exactly these 40 cases")
    ap.add_argument("--condition", default="0.001")
    ap.add_argument("--model", choices=("transolver", "abgatr", "retrieval"), default="transolver")
    ap.add_argument("--config")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--n-sensors", type=int, default=4096)
    ap.add_argument("--input-context", choices=("sampled", "full"))
    ap.add_argument("--centroid-mode", choices=("sampled", "fixed"))
    ap.add_argument("--cache-geometry", action="store_true")
    ap.add_argument("--report-last", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--boundary-features", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--run-dir")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--slices", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--amp", action="store_true")
    return ap


def _configuration(args):
    # Reuse validated model defaults without invoking the three-way benchmark loader.
    options = ["--manifest", str(args.cluster_split), "--model", args.model,
               "--targets", "velocity", "--condition", args.condition,
               "--device", args.device, "--iters", str(args.iters),
               "--eval-every", str(args.eval_every), "--n-sensors", str(args.n_sensors),
               "--seed", str(args.seed), "--log-every", str(args.log_every)]
    for key in ("config", "hidden", "layers", "slices", "lr"):
        if getattr(args, key) is not None:
            options += ["--" + key, str(getattr(args, key))]
    if args.boundary_features:
        options.append("--boundary-features")
    if args.amp:
        options.append("--amp")
    for key in ("input_context", "centroid_mode"):
        if getattr(args, key) is not None:
            options += ["--" + key.replace("_", "-"), getattr(args, key)]
    if args.cache_geometry:
        options.append("--cache-geometry")
    if args.report_last:
        options.append("--report-last")
    cfg = configuration(training_parser().parse_args(options))
    cfg["physics"]["weight"] = 0.0
    cfg["augment"].update(enabled=False, rotate=False, reflect=False, jitter_frac=0.0)
    cfg["train"]["selection_metric"] = "vel"
    return cfg


def _preflight(cfg, cohorts):
    """Full-resolution forward maxima and configured backward/optimizer allocation."""
    device = torch.device(cfg["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU host or a small CPU fixture")
    set_seed(cfg["seed"])
    norm = Normalizer().fit(cohorts["train"])
    options = {"use_sdf": cfg["model"].get("use_sdf", False),
               "use_eig": cfg["model"].get("use_eig", False),
               "use_boundary": cfg["model"].get("use_boundary", False),
               "frame": cfg["model"].get("frame", "global"),
               "field_norm": cfg["train"].get("field_norm", "global"), "fluid": cfg["fluid"]}
    largest = {role: max(samples, key=lambda s: len(s["interior"]) + len(s["wall"]))
               for role, samples in cohorts.items()}
    first = build_tensors(largest["train"], norm, device="cpu", **options)
    model = build_model(cfg, first["feat"].shape[1]).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    checked = []
    model.eval()
    for role, sample in largest.items():
        batch = build_tensors(sample, norm, device=device, **options)
        with torch.no_grad():
            prediction = forward_model(model, batch)
        if prediction.shape != (len(batch["feat"]), 5) or not torch.isfinite(prediction).all():
            raise FloatingPointError("Malformed or nonfinite preflight forward")
        checked.append({"partition": role, "sample": sample["name"],
                        "nodes": len(batch["feat"]), "wall_nodes": len(sample["wall"])})
        del prediction, batch
    cache = GeometryFeatureCache() if cfg["train"].get("geometry_cache", False) else None
    batch, indices = prepare_training_batch(largest["train"], norm, cfg,
                                            np.random.default_rng(cfg["seed"]),
                                            device=device, geometry_cache=cache)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"].get("weight_decay", 0.0))
    with torch.autocast(device.type, dtype=torch.bfloat16,
                        enabled=cfg["train"].get("amp", False) and device.type == "cuda"):
        prediction = forward_model(model, batch)
    loss = _supervised_loss(prediction.float(), batch, cfg["train"])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite preflight backward loss")
    loss.backward()
    if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite preflight gradients")
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Nonfinite preflight optimizer parameters")
    return {"preflight_passed": True, "mode": MODE, "claim_scope": CLAIM,
            "scope": "Largest train and validation clouds: full forward; configured train backward and one discarded optimizer update",
            "checked_forward": checked, "backward_nodes": len(batch["feat"]),
            "backward_interior_nodes": int(batch["interior_mask"].sum()),
            "supervised_interior_nodes": len(indices) if indices is not None else int(batch["interior_mask"].sum()),
            "input_context": cfg["train"].get("input_context", "sampled"),
            "centroid_mode": cfg["train"].get("centroid_mode", "sampled"),
            "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
            "parameters": sum(p.numel() for p in model.parameters()), "device": str(device)}


def main(argv=None):
    args = parser().parse_args(argv)
    if not args.preflight and not args.run_dir:
        raise ValueError("Supply a new --run-dir for pilot outputs")
    if args.run_dir and Path(args.run_dir).exists():
        raise FileExistsError("Pilot output directories must be new")
    manifest = build_pilot_manifest(args.dataset_root, args.cluster_split, args.condition, args.parent_map)
    cohorts, rows = load_pilot_samples(manifest)
    cfg = _configuration(args) if args.model != "retrieval" else None
    if args.preflight:
        if cfg is not None:
            report = _preflight(cfg, cohorts)
        else:
            prediction, _ = RetrievalBaseline(cohorts["train"]).predict(cohorts["val"][0])
            if not np.isfinite(prediction).all():
                raise FloatingPointError("Nonfinite retrieval preflight")
            report = {"preflight_passed": True, "mode": MODE, "claim_scope": CLAIM,
                      "scope": "One geometry-only retrieval prediction; no validation metric"}
        report["claim_scope"] = manifest["claim_scope"]
        print(json.dumps(report, indent=2))
        return report
    if cfg is not None and args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use a GPU host or a small CPU fixture")
    run_dir = Path(args.run_dir).expanduser().resolve()
    if run_dir.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Output directory must be outside the frozen dataset inventory")
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_json(run_dir / "pilot_manifest.json", manifest)
    _write_json(run_dir / "loaded_samples.json", rows)
    sources = sorted((ROOT / "src").glob("*.py")) + [Path(__file__).resolve(),
               ROOT / "scripts/run_generalization.py", ROOT / "scripts/run_retrieval.py"]
    provenance = {"mode": MODE, "claim_scope": manifest["claim_scope"], "command": sys.argv if argv is None else
                  ["scripts/run_cluster_pilot.py", *argv], "python": platform.python_version(),
                  "torch": str(torch.__version__), "numpy": np.__version__,
                  "source_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in sources},
                  "inventory_sha256": manifest["inventory_sha256"],
                  "cluster_split_sha256": manifest["source_split_sha256"]}
    _write_json(run_dir / "source_provenance.json", provenance)
    if cfg is not None:
        cfg["pilot"] = {"mode": MODE, "claim_scope": manifest["claim_scope"], "ancestry_status": manifest["ancestry_status"],
                        "ready_for_parent_exclusive": False, "independent_test": False,
                        "manifest_sha256": sha256_file(run_dir / "pilot_manifest.json"),
                        "selected_condition": manifest["selected_condition"]}
        _, result = train_generalization(cfg, cohorts["train"], cohorts["val"], run_dir)
    else:
        start = time.time()
        baseline = RetrievalBaseline(cohorts["train"])
        metrics, per_case = evaluate_retrieval(baseline, cohorts["val"], run_dir / "predictions" / "val")
        result = {"method": baseline.method(), "mode": MODE, "targets": "velocity",
                  "metric": "point_weighted_relative_l2; not volume weighted", "val": metrics,
                  "test_evaluations": 0, "wall_s": time.time() - start}
        _write_json(run_dir / "per_case_metrics.json", {"val": per_case})
        _write_json(run_dir / "result.json", result)
    summary = {"mode": MODE, "claim_scope": manifest["claim_scope"], "ancestry_status": manifest["ancestry_status"],
               "ready_for_parent_exclusive": False, "independent_test": False,
               "test_evaluations": 0, "selected_condition": manifest["selected_condition"],
               "run_dir": str(run_dir), "model": args.model, "val": result["val"]}
    _write_json(run_dir / "pilot_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
