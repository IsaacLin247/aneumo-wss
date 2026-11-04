"""Evaluate a frozen validation-selected checkpoint on its final test cohort once.

Training evidence stays unchanged. All new outputs go to an exclusively created
final_test directory. Failed attempts leave that directory reserved; this command
never silently repeats an evaluation or retrains a model.
"""
import argparse
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_generalization import samples_from_manifest
from src.benchmark import load_benchmark, sha256_file
from src.dataset import Normalizer, build_tensors
from src.models import build_model
from src.train_gen import evaluate, set_seed, _write_json


def _read_json(path, hashes):
    payload = path.read_bytes()
    hashes[path.name] = hashlib.sha256(payload).hexdigest()
    return json.loads(payload)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _score(value, label):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{label} must be a finite number")
    return float(value)


def _selected_rows(manifest, partitions, condition):
    return [row for row in manifest["rows"] if row["partition"] in partitions
            and (condition is None or Decimal(row["condition"]) == Decimal(condition))]


def _restore_normalizer(checkpoint):
    state, dtypes = checkpoint.get("norm"), checkpoint.get("norm_dtypes")
    required = {"coord_mu", "coord_sd", "coord_scale", "v_sd", "p_mu", "p_sd", "wss_sd"}
    _require(isinstance(state, dict) and set(state) == required,
             "Checkpoint normalization state is incomplete or unsupported")
    _require(isinstance(dtypes, dict) and set(dtypes) == {"coord_mu", "coord_sd"},
             "Checkpoint must preserve exact normalization array dtypes")
    norm = Normalizer()
    for key, value in state.items():
        if key in dtypes:
            dtype = np.dtype(dtypes[key])
            _require(np.issubdtype(dtype, np.floating), "Normalization arrays require floating dtypes")
            value = np.asarray(value, dtype=dtype)
            _require(value.shape == (3,) and np.isfinite(value).all(),
                     f"Invalid normalization array {key}")
        else:
            value = _score(value, f"norm.{key}")
        if key not in ("coord_mu", "p_mu"):
            _require(bool(np.all(np.asarray(value) > 0)), f"Normalization scale {key} must be positive")
        setattr(norm, key, value)
    return norm


def _verify_state(run_dir, device):
    """Read immutable evidence and reject bad state before reserving an output."""
    _require(run_dir.is_dir(), f"Missing run directory: {run_dir}")
    if (run_dir / "final_test").exists():
        raise FileExistsError(f"Final test already attempted: {run_dir / 'final_test'}")
    required = ("loaded_manifest.json", "loaded_samples.json", "config.json",
                "run_metadata.json", "result.json", "best.pt")
    for filename in required:
        _require((run_dir / filename).is_file(), f"Required training artifact is missing: {filename}")
    hashes = {}
    cfg = _read_json(run_dir / "config.json", hashes)
    metadata = _read_json(run_dir / "run_metadata.json", hashes)
    result = _read_json(run_dir / "result.json", hashes)
    saved_manifest = _read_json(run_dir / "loaded_manifest.json", hashes)
    saved_rows = _read_json(run_dir / "loaded_samples.json", hashes)
    _require(metadata.get("status") == "complete" and metadata.get("reload_verified") is True,
             "Training must be complete with a verified checkpoint reload")
    _require(metadata.get("test_evaluations") == 0 and "test" not in result
             and "test" not in metadata.get("cohorts", {}),
             "Training already evaluated or loaded the final test cohort")
    _require(result.get("checkpoint") == "best.pt" and result.get("reload_verified") is True,
             "Training result must identify the verified best.pt checkpoint")
    benchmark = cfg.get("benchmark", {})
    manifest_path = Path(benchmark.get("manifest_path", ""))
    _require(manifest_path.is_file(), "Original benchmark manifest is unavailable")
    expected_hash = benchmark.get("manifest_sha256")
    _require(sha256_file(manifest_path) == expected_hash,
             "Original benchmark manifest hash differs from the training configuration")
    manifest = load_benchmark(manifest_path)
    _require(sha256_file(manifest_path) == expected_hash,
             "Original benchmark manifest changed while it was being verified")
    _require(manifest == saved_manifest,
             "Current verified manifest differs from the recorded loaded manifest")
    _require(benchmark.get("mode") == manifest["mode"], "Recorded benchmark mode mismatch")
    condition = benchmark.get("selected_condition")
    _require(condition is None or Decimal(condition) in map(Decimal, manifest["conditions"]),
             "Recorded condition is absent from the manifest")
    rows = _selected_rows(manifest, {"train", "val"}, condition)
    _require(saved_rows == rows,
             "Loaded training/validation sample snapshot differs from the selected manifest rows")
    for partition in ("train", "val"):
        names = [Path(row["path"]).stem for row in rows if row["partition"] == partition]
        _require(names and metadata.get("cohorts", {}).get(partition) == names,
                 f"Recorded {partition} cohort differs from loaded samples")
    test_rows = _selected_rows(manifest, {"test"}, condition)
    _require(bool(test_rows), "The frozen condition selects no test samples")
    payload = (run_dir / "best.pt").read_bytes()
    hashes["best.pt"] = hashlib.sha256(payload).hexdigest()
    _require(hashes["best.pt"] == metadata.get("checkpoint_sha256", {}).get("best.pt"),
             "Best checkpoint checksum differs or was not recorded at training completion")
    # Verify and deserialize the very same checkpoint bytes, without arbitrary pickle loading.
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    _require(isinstance(checkpoint, dict) and checkpoint.get("cfg") == cfg,
             "Checkpoint configuration differs from config.json")
    selection = metadata.get("selection", {})
    metric = cfg["train"].get("selection_metric")
    targets = cfg["train"].get("targets")
    _require(targets in ("velocity", "all") and
             metric in (("vel",) if targets == "velocity" else ("vel", "p", "wss")),
             "Invalid frozen target or selection metric")
    _require(selection == {"partition": "val", "metric": metric,
                           "aggregation": "group_macro", "direction": "min"},
             "Training selection must use validation group-macro error")
    _require(checkpoint.get("selection_metric") == result.get("selection_metric") == metric
             and checkpoint.get("selection_aggregation") == result.get("selection_aggregation") == "group_macro",
             "Checkpoint/result selection policy mismatch")
    _require(checkpoint.get("it") == result.get("iter") == metadata.get("best_iter")
             and result.get("last_iter") == metadata.get("last_iter") == cfg["train"]["iters"],
             "Checkpoint/result/metadata iteration mismatch")
    _require(isinstance(checkpoint.get("it"), int)
             and 0 <= checkpoint["it"] <= cfg["train"]["iters"],
             "Invalid selected checkpoint iteration")
    score = _score(checkpoint.get("selection_score"), "checkpoint selection score")
    for value in (result.get("selection_score"), result.get("val", {}).get("group_macro", {}).get(metric)):
        _require(math.isclose(_score(value, "recorded validation score"), score,
                              rel_tol=1e-6, abs_tol=1e-8),
                 "Checkpoint/result validation score mismatch")
    # Refuse silent changes to model, feature, normalization, or metric implementation.
    code_names = ["models.py", "dataset.py", "constants.py", "train_gen.py"]
    if cfg["model"]["kind"] == "abgatr":
        code_names.append("abgatr_adapter.py")
    source_hashes = metadata.get("source_sha256", {})
    for filename in code_names:
        _require(sha256_file(ROOT / "src" / filename) == source_hashes.get(filename),
                 f"Evaluation code differs from training: src/{filename}; restore the recorded version")
    if device.type == "cuda":
        _require(torch.cuda.is_available(), "CUDA is unavailable; use --device cpu or a GPU host")
    return {"cfg": cfg, "metadata": metadata, "result": result,
            "manifest": manifest, "condition": condition, "test_rows": test_rows,
            "checkpoint": checkpoint, "normalizer": _restore_normalizer(checkpoint),
            "hashes": hashes, "manifest_sha256": expected_hash}


def evaluate_run(run_dir, device="cpu"):
    """Evaluate a previously untouched final partition without any optimization."""
    run_dir = Path(run_dir).expanduser().resolve()
    device = torch.device(device)
    state = _verify_state(run_dir, device)
    cfg, norm = state["cfg"], state["normalizer"]
    options = {"use_sdf": cfg["model"].get("use_sdf", False),
               "use_eig": cfg["model"].get("use_eig", False),
               "use_boundary": cfg["model"].get("use_boundary", False),
               "frame": cfg["model"].get("frame", "global"),
               "field_norm": cfg["train"].get("field_norm", "global"),
               "fluid": cfg["fluid"]}
    # Only the final test arrays are loaded; train/validation were inventory-checked above.
    samples = samples_from_manifest(state["manifest"], "test", options["use_eig"], state["condition"])
    expected_names = [Path(row["path"]).stem for row in state["test_rows"]]
    _require([sample["name"] for sample in samples] == expected_names,
             "Loaded test samples differ from the frozen selected condition")
    set_seed(cfg.get("seed", 1234))
    first = build_tensors(samples[0], norm, device="cpu", **options)
    model = build_model(cfg, first["feat"].shape[1]).to(device)
    model.load_state_dict(state["checkpoint"]["model"], strict=True)
    model.eval()
    model_provenance = model.provenance() if callable(getattr(model, "provenance", None)) else None
    if "model_provenance" in state["metadata"]:
        _require(model_provenance == state["metadata"]["model_provenance"],
                 "Model dependency provenance differs from training")
    # State checks and strict loading finish before the irreversible evaluation reservation.
    output = run_dir / "final_test"
    output.mkdir(exist_ok=False)
    started = time.time()
    provenance = {"status": "running", "run_dir": str(run_dir), "device": str(device),
                  "started_unix": started, "test_evaluations": 0,
                  "declaration": "Validation decisions frozen; no retraining or test-driven selection",
                  "training_artifact_sha256": state["hashes"],
                  "checkpoint_sha256": state["hashes"]["best.pt"],
                  "manifest_sha256": state["manifest_sha256"],
                  "inventory_sha256": state["manifest"]["inventory_sha256"],
                  "selected_condition": state["condition"],
                  "model_provenance": model_provenance,
                  "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                               "numpy": np.__version__},
                  "evaluation_script_sha256": sha256_file(__file__),
                  "metric": "point_weighted_relative_l2; group-macro aggregation; not area/volume weighted"}
    _write_json(output / "provenance.json", provenance)
    _write_json(output / "loaded_test_samples.json", state["test_rows"])
    try:
        provenance["test_evaluations"] = 1
        _write_json(output / "provenance.json", provenance)
        metrics, per_case = evaluate(model, samples, norm, device,
                                     targets=cfg["train"]["targets"], return_cases=True,
                                     prediction_dir=output / "predictions" / "test", **options)
        result = {"test": metrics, "targets": cfg["train"]["targets"],
                  "selected_iteration": state["checkpoint"]["it"],
                  "validation_selection_metric": state["checkpoint"]["selection_metric"],
                  "validation_selection_score": state["checkpoint"]["selection_score"],
                  "checkpoint_sha256": state["hashes"]["best.pt"],
                  "benchmark_mode": state["manifest"]["mode"],
                  "claim_scope": state["manifest"]["claim_scope"],
                  "wall_s": time.time() - started}
        _write_json(output / "per_case_metrics.json", per_case)
        _write_json(output / "result.json", result)
        provenance.update(status="complete", finished_unix=time.time())
        _write_json(output / "provenance.json", provenance)
    except Exception as exc:
        provenance.update(status="failed", finished_unix=time.time(),
                          error=f"{type(exc).__name__}: {exc}")
        _write_json(output / "provenance.json", provenance)
        raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Completed run containing untouched final-test data")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    result = evaluate_run(args.run_dir, args.device)
    print(json.dumps({"output_dir": str(Path(args.run_dir).resolve() / "final_test"),
                      "test": result["test"], "selected_iteration": result["selected_iteration"]}, indent=2))


if __name__ == "__main__":
    main()
