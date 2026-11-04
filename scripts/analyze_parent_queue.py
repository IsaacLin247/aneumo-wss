"""Summarize frozen parent-exclusive development runs without opening test fields.

Completed queues require verified source, input, configuration, cohort, checkpoint,
sampling and metric identities. Incomplete queues yield status only, never a
partial winner or fabricated full comparison. All scientific scores are validation
scores; the six test parents remain outside this analysis.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_parent_queue as queue

METRICS = {
    "per_geometry": "Euclidean relative L2 of all velocity components over sampled interior nodes; point weighted, not volume weighted",
    "geometry_mean": "Equal arithmetic mean of per-geometry relative L2; not pooled-point micro relative L2",
    "parent_macro": "Equal arithmetic mean of parent means, each parent averaging its three variant errors",
    "equality_on_this_validation_set": "Parent macro equals geometry mean because every validation parent has exactly three variants",
    "units": "JSON errors and contrasts are fractions; Markdown errors are percentages and contrasts are percentage points",
    "zero_predictor": 1.0,
    "contrast_sign": "Negative candidate-minus-reference error favors the candidate",
}
LIMITATIONS = [
    "Only six validation parents; these same parents select checkpoints and learning rates, so these are development scores, not independent-test estimates.",
    "Three fresh confirmation seeds quantify optimization variability on the same split; seed-parent observations are not independent anatomical samples.",
    "The three diversity replicates change training subsets while keeping optimization seed 2345 fixed; they are not three optimization-seed repeats.",
    "Learning-rate screening used seed 1234; screen runs are excluded from confirmation means.",
    "Selected checkpoints may be initialization; step 0 scores are not learned generalization.",
    "Equal update budgets do not imply equal compute. Runtime includes training, evaluation and geometry-cache preparation.",
    "One flow condition and velocity-only targets; these runs establish neither WSS accuracy, SOTA performance nor methodological novelty.",
]


def _distribution(values):
    values = [float(value) for value in values]
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Summary requires finite nonempty observations")
    return {"n": len(values), "values": values, "mean": statistics.mean(values),
            "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values), "max": max(values)}


def _close(actual, expected, message):
    if not math.isfinite(float(actual)) or not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(message)


def _case_metrics(run, manifest, aggregate, *, last=False, retrieval=False):
    """Verify case identities and recompute all parent/geometry validation means."""
    filename = "last_per_case_metrics.json" if last else "per_case_metrics.json"
    payload = queue.read(run / filename)
    if set(payload) != ({"val"} if retrieval else {"train", "val"}):
        raise ValueError("Per-case metric partitions are missing or include test data")
    records = payload["val"]
    rows = [row for row in manifest["rows"] if row["partition"] == "val"]
    expected = {row["case_id"]: row for row in rows}
    if len(records) != 18 or len({str(record["case"]) for record in records}) != 18:
        raise ValueError("Validation per-case metrics must contain all 18 distinct geometries")
    groups = {}
    for record in records:
        case = str(record["case"])
        if case not in expected:
            raise ValueError("Unexpected validation case")
        row = expected[case]
        parent = row["parent_id"]
        if (record.get("parent_id") != parent or record.get("aggregation_group") != f"parent_id:{parent}"
                or record.get("name") != Path(row["path"]).stem
                or (not retrieval and record.get("source_sha256") != row["sha256"])):
            raise ValueError("Per-case metric identity/source/parent mismatch")
        value = float(record["vel"])
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid per-case velocity error")
        groups.setdefault(parent, []).append(value)
    if len(groups) != 6 or any(len(values) != 3 for values in groups.values()):
        raise ValueError("Expected six validation parents with three variants each")
    means = {parent: statistics.mean(values) for parent, values in sorted(groups.items())}
    _close(aggregate["vel"], statistics.mean(r["vel"] for r in records), "Geometry mean differs from saved cases")
    _close(aggregate["group_macro"]["vel"], statistics.mean(means.values()), "Parent macro differs from saved cases")
    if aggregate.get("n_groups") != 6 or aggregate.get("n_samples") != 18:
        raise ValueError("Validation count summary differs from case records")
    if set(aggregate.get("per_group", {})) != {f"parent_id:{parent}" for parent in means}:
        raise ValueError("Aggregate parent identities differ from case records")
    for parent, value in means.items():
        _close(aggregate["per_group"][f"parent_id:{parent}"]["vel"], value, "Saved parent mean differs from cases")
    return means


def _curve(run, job, result):
    with (run / "log.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    expected_iterations = list(range(0, job["iters"] + 1, 450))
    if [int(row["iter"]) for row in rows] != expected_iterations:
        raise ValueError("Validation curve has missing, duplicate or unexpected updates")
    scores = [float(row["selection_group_macro"]) for row in rows]
    if any(not math.isfinite(value) or value < 0 for value in scores):
        raise ValueError("Validation curve contains invalid errors")
    best_index = min(range(len(scores)), key=scores.__getitem__)
    if expected_iterations[best_index] != result["iter"]:
        raise ValueError("Selected iteration differs from first minimum in recorded curve")
    _close(scores[best_index], result["selection_score"], "Selected curve score mismatch")
    _close(scores[-1], result["last"]["val"]["group_macro"]["vel"], "Final curve score mismatch")
    return scores[0]


def _spatial_one(prediction, truth):
    """Point-weighted descriptive velocity endpoints; no anatomical jet mask."""
    prediction, truth = np.asarray(prediction, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if (prediction.shape != truth.shape or prediction.ndim != 2 or prediction.shape[1] != 3
            or not len(truth) or not np.isfinite(prediction).all() or not np.isfinite(truth).all()):
        raise ValueError("Malformed or nonfinite spatial velocity arrays")
    epsilon = 1e-12  # m/s; only excludes undefined numerical directions.
    true_speed, pred_speed = np.linalg.norm(truth, axis=1), np.linalg.norm(prediction, axis=1)
    fast_count = max(1, math.ceil(len(truth) * 0.1))
    fast = np.argsort(true_speed, kind="stable")[-fast_count:]
    fast_true, fast_pred = float(true_speed[fast].mean()), float(pred_speed[fast].mean())
    threshold = float(true_speed.max() * 0.1)
    eligible = (true_speed >= threshold) & (true_speed > epsilon)
    valid = eligible & (pred_speed > epsilon)
    eligible_count, valid_count = int(eligible.sum()), int(valid.sum())
    angle = None
    if valid_count:
        cosine = np.sum(prediction[valid] * truth[valid], axis=1) / (pred_speed[valid] * true_speed[valid])
        angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))).mean())
    return {"n_points": len(truth),
            "vector_rmse_mps": float(np.sqrt(np.mean(np.sum((prediction - truth) ** 2, axis=1)))),
            "fast_point_count": fast_count, "fast_true_mean_speed_mps": fast_true,
            "fast_predicted_mean_speed_mps": fast_pred,
            "fast_speed_ratio": fast_pred / fast_true if fast_true > epsilon else None,
            "fast_speed_bias_mps": fast_pred - fast_true,
            "direction_mean_degrees": angle, "direction_reference_threshold_mps": threshold,
            "direction_eligible_points": eligible_count, "direction_valid_points": valid_count,
            "direction_excluded_low_reference_points": len(truth) - eligible_count,
            "direction_excluded_nearzero_prediction_points": eligible_count - valid_count,
            "direction_nearzero_prediction_fraction": (eligible_count - valid_count) / eligible_count
            if eligible_count else None}


def _nullable_mean(values):
    finite = [float(value) for value in values if value is not None]
    if any(not math.isfinite(value) for value in finite):
        raise ValueError("Nonfinite spatial summary")
    return statistics.mean(finite) if finite else None


def _spatial(run, manifest, parent_errors):
    """Open selected validation predictions and matching validation source fields only."""
    records = queue.read(run / "per_case_metrics.json")["val"]
    expected = {row["case_id"]: row for row in manifest["rows"] if row["partition"] == "val"}
    cases, prediction_hashes, loaded_paths = [], {}, set()
    for record in records:
        row = expected[str(record["case"])]
        relative = record.get("prediction_file")
        if not isinstance(relative, str):
            raise ValueError("Validation case has no saved prediction path")
        path = (run / relative).resolve()
        if not path.is_relative_to((run / "predictions" / "val").resolve()) or path in loaded_paths:
            raise ValueError("Prediction path escapes validation directory or is duplicated")
        loaded_paths.add(path)
        prediction_bytes = path.read_bytes()
        prediction_hashes[relative] = hashlib.sha256(prediction_bytes).hexdigest()
        with np.load(io.BytesIO(prediction_bytes), allow_pickle=False) as prediction_file:
            if str(prediction_file["name"].item()) != record["name"]:
                raise ValueError("Saved prediction sample name mismatch")
            xyz = prediction_file["interior_xyz"].copy()
            prediction, truth = prediction_file["velocity"].copy(), prediction_file["true_velocity"].copy()
        # Only explicitly validated rows enter this load; test identities/hashes
        # were checked by load_benchmark without opening their field arrays.
        source_bytes = Path(row["path"]).read_bytes()
        if hashlib.sha256(source_bytes).hexdigest() != row["sha256"]:
            raise ValueError("Validation source changed before spatial loading")
        with np.load(io.BytesIO(source_bytes), allow_pickle=False) as source:
            interior = source["interior"]
            source_xyz, source_truth = interior[:, :3], interior[:, 4:7]
            if (not np.array_equal(xyz, source_xyz) or truth.shape != source_truth.shape
                    or not np.allclose(truth, source_truth, rtol=1e-6, atol=1e-8)):
                raise ValueError("Prediction coordinates/reference fields do not match frozen validation source")
        denominator = max(float(np.linalg.norm(truth.astype(np.float64))), 1e-12)
        relative_l2 = float(np.linalg.norm(prediction.astype(np.float64) - truth) / denominator)
        _close(relative_l2, record["vel"], "Prediction-derived velocity error differs from saved case metric")
        cases.append({"case_id": row["case_id"], "parent_id": row["parent_id"],
                      "relative_l2": relative_l2, **_spatial_one(prediction, truth)})
    if loaded_paths != {path.resolve() for path in (run / "predictions" / "val").glob("*.npz")}:
        raise ValueError("Saved validation prediction inventory differs from case records")
    metrics = ("vector_rmse_mps", "fast_speed_ratio", "fast_speed_bias_mps", "fast_true_mean_speed_mps",
               "fast_predicted_mean_speed_mps", "direction_mean_degrees", "direction_nearzero_prediction_fraction")
    parents = {}
    for parent in sorted(parent_errors):
        siblings = [case for case in cases if case["parent_id"] == parent]
        parents[parent] = {key: _nullable_mean(case[key] for case in siblings) for key in metrics}
        parents[parent].update(geometries=len(siblings),
                               valid_direction_geometries=sum(case["direction_mean_degrees"] is not None for case in siblings),
                               selected_relative_l2=parent_errors[parent])
    worst = max(parent_errors, key=parent_errors.get)
    return {"weighting": "Mean points within each geometry; mean siblings within each parent; equal mean over parents",
            "velocity_units": "m/s", "fast_region": "Highest ceil(0.1*N) reference-speed points, stable row-order tie breaking; velocity proxy, not anatomical jet segmentation",
            "direction_rule": "Reference speed >= 0.1 * geometry maximum and >1e-12 m/s; prediction speed must exceed 1e-12 m/s",
            "undefined_policy": "Undefined direction or zero-reference fast ratios remain null; means omit null values and report valid direction geometry/parent counts",
            "valid_direction_parents": sum(values["direction_mean_degrees"] is not None for values in parents.values()),
            "valid_direction_geometries": sum(case["direction_mean_degrees"] is not None for case in cases),
            "parent_macro": {key: _nullable_mean(values[key] for values in parents.values()) for key in metrics},
            "worst_parent_by_relative_l2": {"parent_id": worst, "relative_l2": parent_errors[worst]},
            "parents": parents, "cases": cases, "prediction_sha256": prediction_hashes}


def _verify_freeze(root):
    frozen = queue.read(root / "frozen_sources.json")
    if queue._source_hashes(ROOT) != frozen:
        raise ValueError("Analysis source/config inventory differs from frozen queue")
    hashes = queue.read(root / "frozen_input_hashes.json")
    for path, expected in hashes.items():
        if queue.sha(path) != expected:
            raise ValueError(f"Frozen input/gate/protocol changed: {path}")
    manifests = queue.read(root / "frozen_manifests.json")
    for path, expected in manifests.items():
        if queue.load_benchmark(path) != expected:
            raise ValueError("Frozen dataset or manifest changed")
    status = queue.read(root / "status.json")
    continuation_path = root / "continuation.json"
    if continuation_path.exists() or "continuation" in status:
        binding = status.get("continuation", {})
        if (binding.get("record") != "continuation.json" or not continuation_path.is_file()
                or binding.get("sha256") != queue.sha(continuation_path)):
            raise ValueError("Continuation status/record binding mismatch")
        continuation = queue.read(continuation_path)
        if (hashes.get(continuation["amendment_path"]) != continuation["amendment_sha256"]
                or binding.get("source_queue") != continuation["source_queue"]
                or binding.get("imported_jobs") != list(queue.CONTINUATION_IMPORTS)
                or binding.get("new_neural_jobs") != 20):
            raise ValueError("Continuation amendment/provenance binding mismatch")
        queue._verify_imports(root, continuation)
    return frozen, hashes, manifests


def _validated_records(root, status):
    frozen, hashes, manifests = _verify_freeze(root)
    protocol = queue.read(root / "protocol.json")
    queue._validate_protocol(protocol)
    protocol_candidates = [path for path, digest in hashes.items()
                           if digest == status.get("protocol_sha256")]
    if len(protocol_candidates) != 1 or queue.read(protocol_candidates[0]) != protocol:
        raise ValueError("Queue protocol binding mismatch")
    jobs = status.get("jobs", [])
    if (len(jobs) != 22 or status.get("test_evaluations") != 0
            or any(job.get("status") != "complete" or job.get("exit_code") != 0 for job in jobs)):
        raise ValueError("Completed analysis requires the exact 22 successful validation-only jobs")
    main_path = jobs[0].get("manifest")
    if main_path not in manifests:
        raise ValueError("Main manifest is not in frozen inventory")
    queue._validate_manifest(manifests[main_path])
    plans, gate_bundles = [], []
    for path in hashes:
        if Path(path).suffix == ".json":
            candidate = queue.read(path)
            if isinstance(candidate, dict) and isinstance(candidate.get("replicates"), list):
                plans.append(path)
            if isinstance(candidate, dict) and "fit_gates" in candidate and "preflights" in candidate:
                gate_bundles.append(path)
    if len(plans) != 1:
        raise ValueError("Expected exactly one frozen diversity plan")
    if len(gate_bundles) != 1:
        raise ValueError("Expected exactly one frozen prerequisite-gates bundle")
    verified_gates = queue._validate_gates(Path(gate_bundles[0]), Path(main_path), frozen)
    if any(hashes.get(path) != digest for path, digest in verified_gates.items()):
        raise ValueError("Prerequisite gate artifact set differs from frozen inputs")
    subset_manifests, entries = queue._load_diversity(Path(plans[0]), manifests[main_path])
    if {**subset_manifests, main_path: manifests[main_path]} != manifests:
        raise ValueError("Frozen subset manifest set differs from declared plan")
    expected_jobs = queue._jobs(Path(main_path), entries)
    candidates = queue.read(root / "frozen_job_candidates.json")
    if set(candidates) != {j["name"] for j in expected_jobs if j["stage"] != "retrieval"}:
        raise ValueError("Frozen candidate job inventory differs from protocol")
    records, digests = [], {}
    continuation = queue.read(root / "continuation.json") if "continuation" in status else None
    for job, expected in zip(jobs, expected_jobs):
        for field in ("name", "stage", "manifest", "arm", "seed", "iters", "subset_replicate", "subset_kind"):
            if job.get(field) != expected.get(field):
                raise ValueError(f"Completed run identity differs from protocol: {field}")
        run = root / job["name"]
        imported = continuation is not None and job["name"] in continuation["imports"]
        if bool(job.get("imported_from")) != imported or (imported and job.get("execution") != "imported"):
            raise ValueError("Imported job identity differs from continuation record")
        cfg = None
        if job["stage"] != "retrieval":
            rates = [expected["lr"]] if expected["lr"] is not None else queue.RATES[job["arm"]]
            frozen_candidates = candidates[job["name"]]
            if set(frozen_candidates) != {str(lr) for lr in rates}:
                raise ValueError("Frozen learning-rate options differ from protocol")
            for lr in rates:
                command = queue._command(ROOT, root, expected, lr)
                candidate = {"command": command, "config": queue._resolved_config(command, manifests[job["manifest"]])}
                if frozen_candidates[str(lr)] != candidate:
                    raise ValueError("Frozen command/configuration differs from declared experiment")
            if job.get("lr") not in rates:
                raise ValueError("Executed learning rate was not a frozen candidate")
            candidate = frozen_candidates[str(job["lr"])]
            if not imported and job.get("command") != candidate["command"]:
                raise ValueError("Executed command differs from frozen candidate")
            cfg = candidate["config"]
            planned_command = candidate["command"]
        else:
            expected_command = [sys.executable, "-u", str(ROOT / "scripts/run_retrieval.py"),
                                "--manifest", job["manifest"], "--condition", "0.001", "--run-dir", str(run)]
            if not imported and job.get("command") != expected_command:
                raise ValueError("Retrieval command differs from frozen validation-only baseline")
            planned_command = expected_command
        if imported:
            result, sampling = queue._validate_import(root, job, planned_command, cfg,
                manifests[job["manifest"]], frozen, continuation)
        else:
            result, sampling = queue._check_result(run, job, cfg, manifests[job["manifest"]], frozen)
        selected_parents = _case_metrics(run, manifests[job["manifest"]], result["val"],
                                        retrieval=job["stage"] == "retrieval")
        record = {k: job[k] for k in ("name", "stage", "arm", "seed", "lr", "iters",
                                      "subset_replicate", "subset_kind") if k in job}
        record.update(selected_parent_macro=result["val"]["group_macro"]["vel"],
                      selected_geometry_mean=result["val"]["vel"], selected_parent_errors=selected_parents,
                      wall_s=result["wall_s"], spatial=_spatial(run, manifests[job["manifest"]], selected_parents),
                      execution="imported" if imported else "new")
        if imported:
            record["imported_from"] = job["imported_from"]
        if sampling is not None:
            key = (job["manifest"], job["seed"], job["iters"])
            if digests.setdefault(key, sampling) != sampling or job.get("sampling_sha256") != sampling:
                raise ValueError("Paired ordered supervision digests disagree")
            for field, value in (("selection_score", result["selection_score"]), ("selected_iteration", result["iter"])):
                if job.get(field) != value:
                    raise ValueError("Queue status selection differs from child artifact")
            last_parents = _case_metrics(run, manifests[job["manifest"]], result["last"]["val"], last=True)
            initial = _curve(run, job, result)
            cache_time = float(result["geometry_cache_preparation_s"])
            if not math.isfinite(cache_time) or not 0 <= cache_time <= result["wall_s"]:
                raise ValueError("Invalid geometry cache timing")
            record.update(selected_iteration=result["iter"], selected_initialization=result["iter"] == 0,
                          initial_parent_macro=initial, last_parent_macro=result["last"]["val"]["group_macro"]["vel"],
                          last_geometry_mean=result["last"]["val"]["vel"], last_parent_errors=last_parents,
                          selected_train_parent_macro=result["train"]["group_macro"]["vel"],
                          last_train_parent_macro=result["last"]["train"]["group_macro"]["vel"],
                          last_train_geometry_mean=result["last"]["train"]["vel"],
                          geometry_cache_preparation_s=cache_time,
                          selected_below_zero_baseline=record["selected_parent_macro"] < 1.0,
                          last_below_zero_baseline=result["last"]["val"]["group_macro"]["vel"] < 1.0,
                          final_improved_over_initialization=result["last"]["val"]["group_macro"]["vel"] < initial)
        records.append(record)
    selected = queue._select_rates(jobs)
    if (selected != status.get("selected_learning_rates")
            or selected != queue.read(root / "selected_learning_rates.json")):
        raise ValueError("Learning-rate choice differs from completed screen results")
    for job in jobs:
        if job["stage"] in ("confirmation", "diversity") and job["lr"] != selected[job["arm"]]["lr"]:
            raise ValueError("Post-screen run used a different learning rate")
    _verify_freeze(root)
    return records, selected


def _paired(records, candidate, reference, repeat_field):
    paired = []
    for repeat in sorted({r[repeat_field] for r in records}):
        matching = [r for r in records if r[repeat_field] == repeat]
        key = "subset_kind" if repeat_field == "subset_replicate" else "arm"
        a = next(r for r in matching if r[key] == candidate)
        b = next(r for r in matching if r[key] == reference)
        row = {repeat_field: repeat}
        for metric in ("selected", "last"):
            pa, pb = a[f"{metric}_parent_errors"], b[f"{metric}_parent_errors"]
            if set(pa) != set(pb) or len(pa) != 6:
                raise ValueError("Paired runs have different validation parent identities")
            differences = {parent: pa[parent] - pb[parent] for parent in sorted(pa)}
            row[metric] = {"parent_macro_delta": a[f"{metric}_parent_macro"] - b[f"{metric}_parent_macro"],
                           "per_parent_delta": differences,
                           "improved_parents": sum(value < 0 for value in differences.values()),
                           "tied_parents": sum(value == 0 for value in differences.values())}
            _close(row[metric]["parent_macro_delta"], statistics.mean(differences.values()), "Paired macro mismatch")
        paired.append(row)
    return {"candidate": candidate, "reference": reference, "repeat_unit": repeat_field,
            "pairs": paired,
            "selected_delta": _distribution(row["selected"]["parent_macro_delta"] for row in paired),
            "last_delta": _distribution(row["last"]["parent_macro_delta"] for row in paired),
            "last_improved_repeats": sum(row["last"]["parent_macro_delta"] < 0 for row in paired)}


def _aggregate(records):
    if len(records) != 3:
        raise ValueError("Exactly three repetitions required")
    metrics = ("selected_parent_macro", "last_parent_macro", "selected_geometry_mean", "last_geometry_mean",
               "initial_parent_macro", "last_train_parent_macro", "last_train_geometry_mean", "wall_s",
               "geometry_cache_preparation_s")
    spatial_keys = records[0]["spatial"]["parent_macro"]
    spatial = {}
    for key in spatial_keys:
        values = [r["spatial"]["parent_macro"][key] for r in records
                  if r["spatial"]["parent_macro"][key] is not None]
        spatial[key] = _distribution(values) if values else None
    parent_ids = set(records[0]["selected_parent_errors"])
    if any(set(record["selected_parent_errors"]) != parent_ids for record in records):
        raise ValueError("Repeated runs have different validation parents")
    per_parent = {parent: _distribution(record["selected_parent_errors"][parent] for record in records)
                  for parent in sorted(parent_ids)}
    worst = max(per_parent, key=lambda parent: per_parent[parent]["mean"])
    return {**{key: _distribution(r[key] for r in records) for key in metrics},
            "selected_spatial_parent_macro": spatial,
            "selected_error_by_parent": per_parent,
            "worst_parent": {"parent_id": worst, "mean_selected_relative_l2": per_parent[worst]["mean"]},
            "selected_initialization_count": sum(r["selected_initialization"] for r in records),
            "final_improved_over_initialization_count": sum(r["final_improved_over_initialization"] for r in records),
            "final_below_zero_baseline_count": sum(r["last_below_zero_baseline"] for r in records)}


def summarize(root):
    root = Path(root).resolve()
    status = queue.read(root / "status.json")
    if status.get("status") != "complete":
        jobs = status.get("jobs", [])
        return {"analysis_status": "incomplete", "queue_status": status.get("status"),
                "completed_jobs": sum(j.get("status") == "complete" for j in jobs),
                "planned_jobs": len(jobs), "scientific_comparisons_available": False,
                "note": "Status-only observation; completed artifacts and absence of test evaluation were not verified.",
                "failures": [{k: j.get(k) for k in ("name", "status", "error", "exit_code")}
                             for j in jobs if j.get("status") == "failed"],
                "active_jobs": [j.get("name") for j in jobs if j.get("status") == "running"]}
    records, rates = _validated_records(root, status)
    confirmation = [r for r in records if r["stage"] == "confirmation"]
    diversity = [r for r in records if r["stage"] == "diversity"]
    arm_summaries = {arm: _aggregate([r for r in confirmation if r["arm"] == arm]) for arm in queue.ARMS}
    contrasts = [_paired(confirmation, candidate, reference, "seed") for candidate, reference in
                 (("full_fixed", "control"), ("abgatr", "control"), ("abgatr", "full_fixed"))]
    subset_summaries = {kind: _aggregate([r for r in diversity if r["subset_kind"] == kind])
                        for kind in ("wide", "narrow")}
    by_stage = {stage: sum(r["wall_s"] for r in records if r["stage"] == stage)
                for stage in ("retrieval", "screen", "confirmation", "diversity")}
    elapsed = (datetime.fromisoformat(status["finished_at"]) - datetime.fromisoformat(status["started_at"])).total_seconds()
    if elapsed < 0:
        raise ValueError("Queue completion timestamp precedes start")
    return {"analysis_status": "complete", "queue_status": "complete", "test_evaluations": 0,
            "claim_scope": status["claim_scope"], "metrics": METRICS, "limitations": LIMITATIONS,
            "validation_parents": 6, "validation_geometries": 18, "confirmation_seeds": [2345, 3456, 4567],
            "selected_learning_rates": rates, "confirmation": arm_summaries,
            "paired_confirmation_contrasts": contrasts,
            "diversity": {"optimization_seed": 2345, "repeat_unit": "prespecified training-subset draw",
                          "training_geometry_count_per_run": 18, "wide_parents": 18, "narrow_parents": 6,
                          "summaries": subset_summaries,
                          "paired_contrast": _paired(diversity, "wide", "narrow", "subset_replicate")},
            "cost": {"child_wall_s_by_stage": by_stage, "total_child_wall_s": sum(by_stage.values()),
                     "imported_child_wall_s": sum(r["wall_s"] for r in records if r["execution"] == "imported"),
                     "new_child_wall_s": sum(r["wall_s"] for r in records if r["execution"] == "new"),
                     "imported_optimizer_updates": sum(r.get("iters", 0) for r in records if r["execution"] == "imported"),
                     "new_optimizer_updates": sum(r.get("iters", 0) for r in records if r["execution"] == "new"),
                     "total_geometry_cache_preparation_s": sum(r.get("geometry_cache_preparation_s", 0) for r in records),
                     "queue_elapsed_s": elapsed,
                     "includes": "All child costs include imported completed work once. Neural costs cover training, normalization, cache construction and evaluations; retrieval wall_s covers evaluation only. Queue elapsed covers this queue invocation and excludes original execution time of imported children.",
                     "excludes": "Dataset acquisition/preprocessing, prerequisite audits, fit gates, preflights and this analysis; these costs must be reported separately"},
            "jobs": records}


def _formatted(distribution):
    return f"{100 * distribution['mean']:.2f} ± {100 * distribution['sample_sd']:.2f}"


def markdown(summary):
    if summary["analysis_status"] == "incomplete":
        lines = [f"Queue status: **{summary['queue_status']}**; {summary['completed_jobs']}/{summary['planned_jobs']} jobs marked complete.",
                 "", "No completed scientific comparison is available. " + summary["note"]]
        for failure in summary["failures"]:
            lines.extend(["", f"Failed job `{failure['name']}`: {failure.get('error') or 'No recorded error detail.'}"])
        if summary["active_jobs"]:
            lines.extend(["", "Active jobs: " + ", ".join(summary["active_jobs"]) + "."])
        return "\n".join(lines) + "\n"
    lines = ["All 21 neural runs and the retrieval baseline passed completion and artifact checks. Test evaluations: **0**.",
             "", "Validation velocity relative L2 (%), mean ± sample SD across fresh seeds 2345, 3456 and 4567. Lower is better; zero velocity scores 100%.",
             "", "| Arm | Selected validation | Final validation | Final training | Selected initialization |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, values in summary["confirmation"].items():
        lines.append(f"| {arm} | {_formatted(values['selected_parent_macro'])} | {_formatted(values['last_parent_macro'])} | "
                     f"{_formatted(values['last_train_parent_macro'])} | {values['selected_initialization_count']}/3 |")
    lines.extend(["", "Scores average variants within each parent, then average the six validation parents. The equal-geometry mean is numerically identical here because each parent has three variants; it is not pooled-point or volume-weighted error.",
                  "", "Paired final-validation changes (candidate minus reference, percentage points):"])
    for contrast in summary["paired_confirmation_contrasts"]:
        values = contrast["last_delta"]
        lines.extend(["", f"- {contrast['candidate']} versus {contrast['reference']}: {_formatted(values)}; "
                      f"improved in {contrast['last_improved_repeats']}/3 seeds. Individual changes: "
                      + ", ".join(f"{100*v:+.2f}" for v in values["values"]) + "."])
    retrieval = next(r for r in summary["jobs"] if r["stage"] == "retrieval")
    lines.extend(["", f"Geometry retrieval validation error: {100 * retrieval['selected_parent_macro']:.2f}%.",
                  "", "Selected-checkpoint spatial diagnostics (means across confirmation seeds, with siblings averaged within parents):",
                  "", "| Arm | Vector RMSE (m/s) | Fastest-reference 10% speed ratio | Direction error (degrees) | Near-zero predicted direction fraction |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for arm, values in summary["confirmation"].items():
        spatial = values["selected_spatial_parent_macro"]
        def field(key, scale=1, digits=3):
            return "undefined" if spatial[key] is None else f"{spatial[key]['mean'] * scale:.{digits}f}"
        lines.append(f"| {arm} | {field('vector_rmse_mps')} | {field('fast_speed_ratio')} | "
                     f"{field('direction_mean_degrees', digits=1)} | {field('direction_nearzero_prediction_fraction', 100, 1)}% |")
    lines.extend(["", "The fastest 10% is a reference-speed proxy, not an anatomical jet region. Direction uses reference speed at least 10% of each geometry's maximum; near-zero predictions are excluded from the angle and counted separately. Undefined angles remain undefined. Point sampling is not volume weighting.",
                  "", "Worst validation parent by mean selected error across confirmation seeds: "
                  + "; ".join(f"{arm}: parent {values['worst_parent']['parent_id']} "
                              f"({100 * values['worst_parent']['mean_selected_relative_l2']:.2f}%)"
                              for arm, values in summary["confirmation"].items()) + ".",
                  "", "Matched-count diversity comparison uses 18 training geometries in each arm: 18 parents × one variant versus six parents × three variants. Three prespecified subset draws share optimization seed 2345.",
                  "", "| Training coverage | Selected validation | Final validation | Selected initialization |",
                  "| --- | ---: | ---: | ---: |"])
    for kind, values in summary["diversity"]["summaries"].items():
        lines.append(f"| {kind} | {_formatted(values['selected_parent_macro'])} | {_formatted(values['last_parent_macro'])} | {values['selected_initialization_count']}/3 |")
    contrast = summary["diversity"]["paired_contrast"]
    lines.extend(["", f"Wide-minus-narrow final error: {_formatted(contrast['last_delta'])} percentage points; improved in {contrast['last_improved_repeats']}/3 subset draws.",
                  "", f"Total child runtime: {summary['cost']['total_child_wall_s']/3600:.2f} hours; queue elapsed: {summary['cost']['queue_elapsed_s']/3600:.2f} hours. "
                  "Dataset preparation, audits, prerequisite gates and this analysis are excluded from those totals.",
                  "", f"Imported completed work: {summary['cost']['imported_optimizer_updates']} optimizer updates, "
                  f"{summary['cost']['imported_child_wall_s']/3600:.2f} child hours. Newly executed work: "
                  f"{summary['cost']['new_optimizer_updates']} updates, {summary['cost']['new_child_wall_s']/3600:.2f} child hours. "
                  "Queue elapsed covers this invocation only; total child runtime counts each imported child once.",
                  "", "Learning rates were chosen separately per arm using seed 1234: "
                  + ", ".join(f"{arm}={choice['lr']:g}" for arm, choice in summary["selected_learning_rates"].items()) + ".",
                  "", "These are development results on six repeatedly used validation parents. Repeated seeds and subset draws do not add independent validation anatomies. "
                  "Selected initialization is explicitly counted and cannot be credited to learning. No WSS, SOTA or novelty claim follows from this comparison."])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError("Analysis output directory must be new")
    summary = summarize(args.queue_root)
    # Spatial analysis loads only matched validation predictions/reference arrays;
    # no test field arrays, models or checkpoint tensors are loaded.
    output.mkdir(parents=True, exist_ok=False)
    queue.write(output / "summary.json", summary)
    (output / "summary.md").write_text(markdown(summary))
    print(f"{summary['analysis_status']}: {output / 'summary.md'}", flush=True)
    return 0 if summary["analysis_status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
