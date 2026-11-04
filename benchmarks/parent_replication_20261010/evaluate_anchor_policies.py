#!/usr/bin/env python3
"""Paired index/FPS evaluation of the SAME saved nearest-AB-GATr weights.

Exactly three completed global-normalization runs and both saved checkpoints
are evaluated on their original validation parents. No optimization, target
normalization fitting, checkpoint selection or final-test evaluation occurs.
The original policy is replayed against saved per-case scores before comparing
the alternative. A new output directory is required, including after failure.
"""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import torch


SEEDS = [2345, 3456, 4567]
POLICIES = ["eval_indices", "geometry_fps"]
CHECKPOINTS = ["best.pt", "last.pt"]
REPLAY_RTOL, REPLAY_ATOL = 1e-5, 1e-7
REPEAT_TOLERANCE = 1e-6
ALLOWED_SOURCE_CHANGES = {
    "src/abgatr_adapter.py", "src/models.py", "src/abgatr_anchors.py",
    "configs/abgatr_geometry_fps.yaml",
}
SPATIAL_KEYS = ["vector_rmse_mps", "fast_speed_ratio", "fast_speed_bias_mps",
                "fast_true_mean_speed_mps", "fast_predicted_mean_speed_mps",
                "direction_mean_degrees", "direction_nearzero_prediction_fraction"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def fingerprint(value):
    """Include keys, dtype, shape and exact data; handle nested batch/state objects."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.dtype.str, item.shape)).encode())
            digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                digest.update(json.dumps(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(str((type(item).__name__, len(item))).encode())
            for child in item:
                visit(child)
        else:
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
        digest.update(b"\0")

    visit(value)
    return digest.hexdigest()


def source_inventory(repo):
    paths = [*sorted((repo / "src").glob("*.py")),
             *sorted((repo / "scripts").glob("*.py")),
             *sorted((repo / "configs").glob("*.yaml"))]
    require(bool(paths), "Scientific source checkout is empty")
    return {str(path.relative_to(repo)): sha(path) for path in paths}


def source_changes(reference, candidate):
    changes = {key: {"before": reference.get(key), "after": candidate.get(key)}
               for key in sorted(set(reference) | set(candidate))
               if reference.get(key) != candidate.get(key)}
    require(not set(reference) - set(candidate) and set(changes) <= ALLOWED_SOURCE_CHANGES,
            "Evaluation source differs beyond the declared geometry-anchor implementation")
    require("src/abgatr_anchors.py" in candidate and "src/abgatr_pooling.py" in candidate,
            "Evaluation requires geometry anchors and nearest pooling")
    return changes


def relocated_snapshot(saved, current):
    """Allow only dataset-root relocation; preserve relative rows and all science.

    The manifest's raw bytes must already match the checkpoint hash. Its relative
    dataset_root legitimately resolves differently on a replacement machine.
    All actual files are still verified by the core benchmark loader.
    """
    original_root, current_root = Path(saved["dataset_root"]), Path(current["dataset_root"])
    require(original_root.is_absolute() and current_root.is_absolute(), "Loaded dataset roots must be absolute")
    rebound = copy.deepcopy(saved)
    rebound["dataset_root"] = str(current_root)
    for row in rebound["rows"]:
        try:
            relative = Path(row["path"]).relative_to(original_root)
        except ValueError as exc:
            raise ValueError("Saved row escaped its original dataset root") from exc
        require(".." not in relative.parts, "Saved row contains path traversal")
        row["path"] = str(current_root / relative)
    require(rebound == current, "Loaded manifest differs beyond dataset-root relocation")
    return {"original_dataset_root": str(original_root), "current_dataset_root": str(current_root)}


def validate_run(run_dir, manifest, manifest_sha, reference_sources):
    """Validate records and bind checkpoint bytes without reading any field arrays."""
    names = ["config.json", "run_metadata.json", "result.json", "source_provenance.json",
             "loaded_manifest.json", "loaded_samples.json", "per_case_metrics.json",
             "last_per_case_metrics.json", *CHECKPOINTS]
    artifacts = {str(run_dir / name): sha(run_dir / name) for name in names}
    cfg, metadata, result, provenance = [read(run_dir / name) for name in names[:4]]
    require(metadata.get("status") == "complete" and metadata.get("reload_verified") is True
            and result.get("reload_verified") is True, "Run must be complete and reload verified")
    require(metadata.get("test_evaluations") == 0 and "test" not in result
            and set(metadata.get("cohorts", {})) == {"train", "val"}
            and "test" not in result.get("last", {}), "Only completed train/validation runs are permitted")
    require(cfg.get("seed") in SEEDS, "Unexpected confirmation seed")
    model_cfg, train_cfg = cfg.get("model", {}), cfg.get("train", {})
    native = model_cfg.get("eval_anchor_policy", "eval_indices")
    require(model_cfg.get("kind") == "abgatr" and model_cfg.get("pooling_neighbors") == "nearest32_radius"
            and native in POLICIES and model_cfg.get("use_boundary") is True,
            "Requires nearest-support AB-GATr with a declared evaluation policy")
    require(train_cfg.get("field_norm") == "global" and train_cfg.get("targets") == "velocity"
            and train_cfg.get("selection_metric") == "vel" and train_cfg.get("report_last") is True
            and cfg.get("physics", {}).get("weight") == 0, "Requires global, supervised, velocity-only runs")
    require(cfg.get("benchmark", {}).get("manifest_sha256") == manifest_sha
            and cfg["benchmark"].get("mode") == "parent_exclusive"
            and cfg["benchmark"].get("selected_condition") == "0.001",
            "Frozen benchmark identity or condition differs")
    saved_manifest = read(run_dir / "loaded_manifest.json")
    relocation = relocated_snapshot(saved_manifest, manifest)
    rows = [row for row in manifest["rows"] if row["partition"] in {"train", "val"}]
    saved_rows = [row for row in saved_manifest["rows"] if row["partition"] in {"train", "val"}]
    require(read(run_dir / "loaded_samples.json") == saved_rows, "Recorded loaded sample identities differ")
    for role in ("train", "val"):
        require(metadata["cohorts"][role] == [Path(row["path"]).stem for row in rows if row["partition"] == role],
                f"Recorded {role} cohort differs")
    expected_src = {key.removeprefix("src/"): digest for key, digest in reference_sources.items()
                    if key.startswith("src/")}
    require(metadata.get("source_sha256") == expected_src, "Frozen training source inventory differs")
    expected_provenance = {key: digest for key, digest in reference_sources.items()
                           if key.startswith("src/") or key == "scripts/run_generalization.py"}
    require(provenance.get("source_sha256") == expected_provenance, "Training source provenance differs")
    require("--evaluate-test" not in provenance.get("command", []), "Training requested final-test evaluation")
    require(metadata.get("selection") == {"partition": "val", "metric": "vel", "aggregation": "group_macro", "direction": "min"},
            "Unexpected checkpoint selection policy")
    require(result.get("checkpoint") == "best.pt" and result.get("selection_metric") == "vel"
            and result.get("selection_aggregation") == "group_macro"
            and result.get("iter") == metadata.get("best_iter")
            and result.get("last_iter") == metadata.get("last_iter") == train_cfg["iters"],
            "Checkpoint/result iteration or selection mismatch")
    require(result.get("last", {}).get("checkpoint") == "last.pt"
            and result["last"].get("iter") == train_cfg["iters"], "Final checkpoint evidence missing")
    for name in CHECKPOINTS:
        require(artifacts[str(run_dir / name)] == metadata.get("checkpoint_sha256", {}).get(name),
                f"Completed checkpoint checksum mismatch: {name}")
    saved_cases = {"best.pt": read(run_dir / "per_case_metrics.json"),
                   "last.pt": read(run_dir / "last_per_case_metrics.json")}
    val_rows = [row for row in rows if row["partition"] == "val"]
    for records in saved_cases.values():
        require(set(records) == {"train", "val"}, "Saved metrics contain an unexpected partition")
        require(len(records["val"]) == len(val_rows), "Saved validation case coverage differs")
        for record, row in zip(records["val"], val_rows):
            require(str(record.get("case")) == row["case_id"] and record.get("parent_id") == row["parent_id"]
                    and record.get("source_sha256") == row["sha256"]
                    and record.get("name") == Path(row["path"]).stem,
                    "Saved per-case validation identity mismatch")
            require(math.isfinite(record["vel"]) and record["vel"] >= 0, "Invalid saved velocity error")
    return {"run_dir": run_dir, "cfg": cfg, "metadata": metadata, "result": result,
            "native_policy": native, "artifacts": artifacts, "saved_cases": saved_cases,
            "dataset_relocation": relocation}


def validate_run_set(states):
    require(len(states) == 3 and sorted(state["cfg"]["seed"] for state in states) == SEEDS,
            "Supply exactly one completed run for each prescribed confirmation seed")
    reference = None
    for state in states:
        cfg = copy.deepcopy(state["cfg"])
        cfg.pop("seed")
        if reference is None:
            reference = cfg
        require(cfg == reference, "Three runs must share the same scientific configuration apart from seed")


def load_checkpoint(state, filename, restore_normalizer):
    path = state["run_dir"] / filename
    payload = path.read_bytes()
    require(hashlib.sha256(payload).hexdigest() == state["artifacts"][str(path)], "Checkpoint changed after verification")
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    cfg, result = state["cfg"], state["result"]
    expected = result if filename == "best.pt" else result["last"]
    require(checkpoint.get("cfg") == cfg and checkpoint.get("it") == expected["iter"]
            and checkpoint.get("selection_metric") == "vel"
            and checkpoint.get("selection_aggregation") == "group_macro", "Checkpoint metadata differs")
    score = checkpoint.get("selection_score")
    require(isinstance(score, (int, float)) and math.isfinite(score)
            and math.isclose(score, expected["val"]["group_macro"]["vel"], rel_tol=1e-6, abs_tol=1e-8),
            "Checkpoint score differs from completed validation result")
    if filename == "best.pt":
        require(math.isclose(score, result["selection_score"], rel_tol=1e-6, abs_tol=1e-8), "Selected checkpoint score differs")
    return checkpoint, restore_normalizer(checkpoint)


@contextmanager
def evaluation_policy(model, policy):
    require(policy in POLICIES and not model.training, "Policy switch requires a supported evaluation-only model")
    old = model.eval_anchor_policy
    model.eval_anchor_policy = policy
    try:
        yield
    finally:
        model.eval_anchor_policy = old


def relative_disagreement(prediction, reference):
    a, b = np.asarray(prediction, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "Malformed/nonfinite prediction pair")
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))


def compare_batch(model, batch, forward_model, native_policy):
    """Reuse upstream forward, with identical tensors and weights for every call."""
    before = fingerprint({"weights": model.state_dict(), "batch": batch})
    predictions, provenances = {}, {}
    order = [native_policy, next(policy for policy in POLICIES if policy != native_policy), native_policy]
    for iteration, policy in enumerate(order):
        with evaluation_policy(model, policy), torch.inference_mode():
            out = forward_model(model, batch).float().cpu().numpy()
            require(out.shape == (len(batch["interior_mask"]), 5) and np.isfinite(out).all(), "Invalid model output")
            prediction = out[batch["interior_mask"].cpu().numpy(), :3] * batch["scales"][0]
            if iteration < 2:
                predictions[policy] = prediction.copy()
                provenances[policy] = model.provenance()
            else:
                repeat = relative_disagreement(prediction, predictions[native_policy])
    require(repeat <= REPEAT_TOLERANCE, "Original-policy repeated prediction exceeds numerical tolerance")
    require(fingerprint({"weights": model.state_dict(), "batch": batch}) == before,
            "Forward changed model weights or physical batch inputs")
    return predictions, provenances, repeat


def validate_policy_provenance(provenances, original, native, geometry_provenance):
    require(set(provenances) == set(POLICIES) and provenances[native] == original,
            "Original evaluation provenance differs")
    index = copy.deepcopy(provenances["eval_indices"])
    expected = {**index, "evaluation_anchors": "deterministic geometry-only farthest-point sampling",
                "eval_anchor_policy": "geometry_fps", "evaluation_anchor_policy": geometry_provenance}
    require(index.get("evaluation_anchors") == "deterministic evenly spaced point indices"
            and "eval_anchor_policy" not in index and "evaluation_anchor_policy" not in index
            and provenances["geometry_fps"] == expected, "Paired model provenance changes beyond evaluation anchors")


def summarize_cases(cases):
    require(bool(cases), "Empty validation case list")
    parents = {}
    for parent in sorted({case["parent_id"] for case in cases}):
        siblings = [case for case in cases if case["parent_id"] == parent]
        parents[parent] = {"geometries": len(siblings), "policies": {}}
        for policy in POLICIES:
            records = [case["policies"][policy] for case in siblings]
            parents[parent]["policies"][policy] = {
                "velocity_relative_l2": statistics.mean(record["velocity_relative_l2"] for record in records),
                **{key: nullable_mean(record["spatial"][key] for record in records) for key in SPATIAL_KEYS},
                "valid_direction_geometries": sum(record["spatial"]["direction_mean_degrees"] is not None for record in records),
            }
        parents[parent]["error_change_geometry_minus_index"] = (
            parents[parent]["policies"]["geometry_fps"]["velocity_relative_l2"]
            - parents[parent]["policies"]["eval_indices"]["velocity_relative_l2"])
    macro = {policy: {key: nullable_mean(parent["policies"][policy][key] for parent in parents.values())
                     for key in ["velocity_relative_l2", *SPATIAL_KEYS]} for policy in POLICIES}
    return {"parents": parents, "parent_macro": macro,
            "error_change_geometry_minus_index": macro["geometry_fps"]["velocity_relative_l2"] - macro["eval_indices"]["velocity_relative_l2"],
            "improved_parents": sum(parent["error_change_geometry_minus_index"] < 0 for parent in parents.values())}


def nullable_mean(values):
    values = [float(value) for value in values if value is not None]
    require(all(math.isfinite(value) for value in values), "Nonfinite metric")
    return statistics.mean(values) if values else None


def aggregate_runs(records):
    require(len(records) == 6 and {(row["seed"], row["checkpoint"]) for row in records}
            == {(seed, checkpoint) for seed in SEEDS for checkpoint in CHECKPOINTS}, "Incomplete checkpoint/seed comparison")
    def distribution(values):
        return {"values": values, "mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
    result = {}
    for checkpoint in CHECKPOINTS:
        subset = sorted([row for row in records if row["checkpoint"] == checkpoint], key=lambda row: row["seed"])
        parent_ids = set(subset[0]["summary"]["parents"])
        require(all(set(row["summary"]["parents"]) == parent_ids for row in subset), "Validation parents differ across seeds")
        result[checkpoint] = {"policies": {
            policy: distribution([row["summary"]["parent_macro"][policy]["velocity_relative_l2"] for row in subset])
            for policy in POLICIES},
            "paired_error_change_geometry_minus_index": distribution([row["summary"]["error_change_geometry_minus_index"] for row in subset]),
            "parents": {parent: {"policies": {
                policy: distribution([row["summary"]["parents"][parent]["policies"][policy]["velocity_relative_l2"] for row in subset])
                for policy in POLICIES},
                "paired_error_change_geometry_minus_index": distribution([
                    row["summary"]["parents"][parent]["error_change_geometry_minus_index"] for row in subset])}
                for parent in sorted(parent_ids)}}
    return result


def run(args):
    repo = Path(args.repo_root).expanduser().resolve()
    reference_repo = Path(args.reference_repo or args.repo_root).expanduser().resolve()
    manifest_path = Path(args.manifest).expanduser().resolve()
    run_dirs = [Path(value).expanduser().resolve() for value in args.run_dir]
    output = Path(args.output_dir).expanduser().resolve()
    require(not output.exists(), "Output must be new; failed attempts cannot be overwritten")
    require(all(not output.is_relative_to(path) and not path.is_relative_to(output) for path in run_dirs),
            "Output must be separate from historical run directories")
    sys.path.insert(0, str(repo))
    modules = {name: importlib.import_module(name) for name in (
        "src.benchmark", "src.dataset", "src.models", "src.train_gen", "src.abgatr_anchors",
        "scripts.evaluate_benchmark", "scripts.run_parent_queue", "scripts.analyze_parent_queue")}
    require(all(Path(module.__file__).resolve().is_relative_to(repo) for module in modules.values()),
            "Imported scientific modules do not belong to --repo-root; use a fresh process")
    sources, reference_sources = source_inventory(repo), source_inventory(reference_repo)
    changes = source_changes(reference_sources, sources)
    manifest_sha = sha(manifest_path)
    # load_benchmark verifies byte hashes/scalar identities. It does not load
    # test velocity arrays. This program never calls evaluate_run or _verify_state.
    manifest = modules["src.benchmark"].load_benchmark(manifest_path)
    modules["scripts.run_parent_queue"]._validate_manifest(manifest)
    require(sha(manifest_path) == manifest_sha, "Manifest changed during verification")
    states = [validate_run(path, manifest, manifest_sha, reference_sources) for path in run_dirs]
    validate_run_set(states)
    states.sort(key=lambda state: state["cfg"]["seed"])
    val_rows = [row for row in manifest["rows"] if row["partition"] == "val"]
    artifacts = {str(manifest_path): manifest_sha, str(Path(__file__).resolve()): sha(__file__)}
    for state in states:
        artifacts.update(state["artifacts"])
    device = torch.device(args.device)
    require(device.type in {"cuda", "cpu"} and (device.type != "cuda" or torch.cuda.is_available()), "Requested device is unavailable")
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    plan = {"schema_version": 1, "kind": "same_weight_anchor_policy_comparison", "status": "running",
            "seeds": SEEDS, "checkpoints": CHECKPOINTS, "policies": POLICIES,
            "source_sha256": sources, "reference_source_sha256": reference_sources, "source_changes": changes,
            "dataset_relocations": {str(state["run_dir"]): state["dataset_relocation"] for state in states},
            "artifact_sha256": artifacts, "manifest_sha256": manifest_sha,
            "replay_tolerance": {"rtol": REPLAY_RTOL, "atol": REPLAY_ATOL, "prediction_repeat": REPEAT_TOLERANCE},
            "validation_case_ids": [row["case_id"] for row in val_rows], "device": str(device),
            "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__},
            "normalization": "Restore training-only fitted global checkpoint normalization; no refitting",
            "optimizer_updates": 0, "test_evaluations": 0, "field_loads": {"train": 0, "val": 0, "test": 0},
            "claim_scope": "Original validation parents only. Same saved weights isolate evaluation-policy effects. Best checkpoints were selected under their original policy; this cannot recover alternative-policy best checkpoints, establish universal invariance or measure independent-test performance.",
            "metric_scope": "Point-weighted vector relative L2; mean siblings within parent then equal mean parents. Fastest10% is a reference-speed proxy, not an anatomical jet. Direction excludes low-reference and nearzero-prediction speeds. Null directions remain null.",
            "started_unix": started}
    write(output / "plan.json", plan)
    records = []
    try:
        samples = []
        for row in val_rows:
            require(row["partition"] == "val", "Final-test and training field loading is forbidden")
            sample = modules["src.dataset"].load_sample(row["path"], expected_sha256=row["sha256"],
                                                        with_eig=states[0]["cfg"]["model"].get("use_eig", False))
            require(str(sample["case"]) == row["case_id"] and sample["name"] == Path(row["path"]).stem,
                    "Validation source identity mismatch")
            sample.update({key: row.get(key) for key in ("parent_id", "group_id", "partition", "ancestry_status")})
            samples.append(sample)
            plan["field_loads"]["val"] += 1
        sample_before = fingerprint(samples)
        shared_norm_hash = None
        for state in states:
            norm_hash = None
            for filename in CHECKPOINTS:
                checkpoint, norm = load_checkpoint(state, filename, modules["scripts.evaluate_benchmark"]._restore_normalizer)
                current_norm = fingerprint(norm.state())
                require(norm_hash is None or norm_hash == current_norm, "Best/final checkpoint normalization differs")
                require(shared_norm_hash is None or shared_norm_hash == current_norm, "Training-fitted normalization differs across seeds")
                norm_hash = current_norm
                shared_norm_hash = current_norm
                cfg = state["cfg"]
                options = modules["src.train_gen"]._tensor_options(cfg)
                first = modules["src.dataset"].build_tensors(samples[0], norm, device="cpu", **options)
                modules["src.train_gen"].set_seed(cfg["seed"])
                model = modules["src.models"].build_model(cfg, first["feat"].shape[1]).to(device)
                model.load_state_dict(checkpoint["model"], strict=True)
                model.eval()
                require(model.provenance() == state["metadata"]["model_provenance"], "Model dependency/native-policy provenance differs")
                weights_before = fingerprint(model.state_dict())
                require(weights_before == fingerprint(checkpoint["model"]), "Loaded weights differ from saved checkpoint")
                cases, policy_provenance = [], None
                child = output / f"seed{cfg['seed']}" / filename.removesuffix(".pt")
                child.mkdir(parents=True, exist_ok=False)
                for index, (row, sample, saved) in enumerate(zip(val_rows, samples, state["saved_cases"][filename]["val"])):
                    batch = modules["src.dataset"].build_tensors(sample, norm, device=device, **options)
                    batch_hash = fingerprint(batch)
                    predictions, provenances, repeat = compare_batch(model, batch, modules["src.models"].forward_model, state["native_policy"])
                    if policy_provenance is None:
                        policy_provenance = provenances
                        validate_policy_provenance(provenances, state["metadata"]["model_provenance"], state["native_policy"],
                                                   modules["src.abgatr_anchors"].geometry_fps_provenance())
                    require(policy_provenance == provenances, "Policy provenance changed across validation cases")
                    truth = (batch["t_v"][batch["interior_mask"]].cpu().numpy() * batch["scales"][0])
                    require(np.allclose(truth, sample["interior"][:, 4:7], rtol=1e-6, atol=1e-8), "Physical targets differ from source fields")
                    policy_records = {policy: {"velocity_relative_l2": modules["src.dataset"].relative_l2(prediction.reshape(-1), truth.reshape(-1)),
                        "spatial": modules["scripts.analyze_parent_queue"]._spatial_one(prediction, truth)} for policy, prediction in predictions.items()}
                    native_error = policy_records[state["native_policy"]]["velocity_relative_l2"]
                    require(math.isclose(native_error, saved["vel"], rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL),
                            f"Native-policy replay does not reproduce saved error: {row['case_id']}")
                    prediction_file = child / f"{index:03d}_{row['case_id']}.npz"
                    np.savez_compressed(prediction_file, interior_xyz=sample["interior"][:, :3], true_velocity=truth,
                                        velocity_eval_indices=predictions["eval_indices"], velocity_geometry_fps=predictions["geometry_fps"])
                    cases.append({"case_id": row["case_id"], "parent_id": row["parent_id"], "source_sha256": row["sha256"],
                                  "batch_sha256": batch_hash, "policies": policy_records,
                                  "saved_native_error": saved["vel"], "native_replay_error_difference": native_error - saved["vel"],
                                  "native_repeat_prediction_disagreement": repeat,
                                  "prediction_disagreement_relative_to_index": relative_disagreement(predictions["geometry_fps"], predictions["eval_indices"]),
                                  "prediction_file": str(prediction_file.relative_to(output))})
                    require(fingerprint(norm.state()) == norm_hash, "Normalization mutated")
                    print(f"seed={cfg['seed']} checkpoint={filename} validation={index+1}/{len(val_rows)} case={row['case_id']}", flush=True)
                require(fingerprint(model.state_dict()) == weights_before and fingerprint(samples) == sample_before,
                        "Weights or validation sample values changed")
                record = {"seed": cfg["seed"], "run_dir": str(state["run_dir"]), "checkpoint": filename,
                          "checkpoint_sha256": state["artifacts"][str(state["run_dir"] / filename)],
                          "checkpoint_iteration": checkpoint["it"], "original_policy": state["native_policy"],
                          "weights_before_after_sha256": weights_before, "normalizer_before_after_sha256": norm_hash,
                          "policy_provenance": policy_provenance, "cases": cases, "summary": summarize_cases(cases)}
                expected = state["result"] if filename == "best.pt" else state["result"]["last"]
                require(math.isclose(record["summary"]["parent_macro"][state["native_policy"]]["velocity_relative_l2"],
                                     expected["val"]["group_macro"]["vel"], rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL),
                        "Native-policy parent-macro replay differs")
                write(child / "results.json", record)
                records.append(record)
                del model, checkpoint, batch, first
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        require(source_inventory(repo) == sources and source_inventory(reference_repo) == reference_sources,
                "Scientific source changed during evaluation")
        require(all(sha(path) == digest for path, digest in artifacts.items()), "Bound run/checkpoint/manifest/helper artifact changed")
        require(all(sha(row["path"]) == row["sha256"] for row in val_rows), "Validation source changed")
        plan.update(status="complete", wall_s=time.time() - started, finished_unix=time.time())
        result = {**plan, "records": records, "comparison": aggregate_runs(records),
                  "validation_sample_before_after_sha256": sample_before,
                  "output_artifact_sha256": {str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*")) if path.is_file()}}
        write(output / "results.json", result)
        return result
    except Exception as exc:
        write(output / "failure.json", {**plan, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                       "finished_unix": time.time(), "completed_checkpoint_comparisons": len(records)})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--reference-repo", help="Frozen training checkout; defaults to --repo-root")
    parser.add_argument("--run-dir", action="append", required=True, help="Repeat exactly three times for seeds 2345,3456,4567")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps({"status": result["status"], "comparison": result["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
