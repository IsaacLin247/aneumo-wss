"""Recompute the four disposable allocator proofs before recovery admission."""
import hashlib
import io
import json
import math
from pathlib import Path

from benchmarks.parent_recovery_20261012 import memory_probe as probe

NAMES = ("native_production", "expandable_production", "native_equivalence", "expandable_equivalence")
EQUIVALENCE_CASE = "9555"  # Largest TRAIN case; declared before numerical probes.


def verify_inventory(directory, result):
    expected = result.get("output_artifact_sha256", {})
    probe.require(isinstance(expected, dict) and bool(expected), "Probe lacks a nonempty output inventory")
    actual = {str(path.relative_to(directory)): probe.sha(path) for path in sorted(directory.rglob("*"))
              if path.is_file() and path != directory / "results.json"}
    probe.require(expected == actual and "plan.json" in expected, "Probe output inventory differs")
    artifacts = result.get("artifact_sha256", {})
    probe.require(bool(artifacts) and all(probe.sha(path) == digest for path, digest in artifacts.items()), "Probe input artifact changed")
    plan = probe.read(directory / "plan.json")
    for key in ("mode", "allocator", "source_sha256", "config_sha256", "manifest_sha256", "probe_script_sha256",
                "artifact_sha256", "original_config", "training_schedule_updates", "stop_after_optimizer_updates",
                "versions", "gpu", "tolerances"):
        probe.require(plan.get(key) == result.get(key), f"Probe result differs from pre-execution plan: {key}")


def verify_production_trace(directory, result, train_ids, val_names):
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    prepared = [row for row in events if row["phase"] == "prepare_complete"]
    completed = [row for row in events if row["phase"] == "optimizer_step_complete"]
    attempted = [row for row in events if row["phase"] == "prepare_begin"]
    probe.require(len(completed) == result["optimizer_updates"] and len(prepared) == result["prepared_batches"]
                  and len(attempted) == result["attempted_updates"], "Probe event/update counts differ")
    probe.require([row["completed_updates"] for row in completed] == list(range(1, len(completed)+1)), "Probe optimizer sequence is incomplete")
    probe.require([row["prepared_batches"] for row in prepared] == list(range(1, len(prepared)+1)), "Probe query sequence is incomplete")
    probe.require([row["next_update"] for row in attempted] == list(range(1, len(attempted)+1)), "Probe attempt sequence is incomplete")
    for rows in (prepared, completed, attempted):
        probe.require(all(row["case_id"] in train_ids for row in rows), "Probe trace contains nontraining cases")
    for key, rows in (("completed_sampling_sha256", completed), ("prepared_sampling_sha256", prepared)):
        expected = rows[-1][key] if rows else hashlib.sha256().hexdigest()
        probe.require(result[key] == expected, "Probe final query digest differs from its trace")
    probe.require(result["visited_train_case_ids"] == sorted({row["case_id"] for row in completed})
                  and result["expected_train_case_ids"] == sorted(train_ids), "Probe training coverage differs")
    evaluations = [row for row in events if row["phase"] == "validation_complete"]
    probe.require(len(evaluations) == len(result["evaluations"]), "Validation event count differs")
    for event, evaluation in zip(evaluations, result["evaluations"]):
        probe.require(event["completed_updates"] == evaluation["after_updates"]
                      and event["validation_parent_macro"] == evaluation["velocity_parent_macro"]
                      and evaluation["case_names"] == val_names, "Probe validation coverage/score differs")
    for evaluation in result["evaluations"]:
        cases = [row["sample_name"] for row in events if row["phase"] == "validation_case_complete"
                 and row["completed_updates"] == evaluation["after_updates"]]
        probe.require(cases == val_names, "Probe did not complete every validation geometry")
    initialized = [row for row in events if row["phase"] == "model_initialized"]
    probe.require(len(initialized) == 1 and initialized[0]["initial_weight_sha256"] == result["initial_weight_sha256"], "Initial model event binding differs")
    probe.require(events[-1]["phase"] == "probe_stopped" and events[-1]["stop_status"] == result["status"], "Probe did not record its explicit termination")
    return prepared, completed


def validate_recovery_gate(probes, original, frozen):
    import numpy as np
    import torch
    from benchmarks.parent_replication_20261010.evaluate_anchor_policies import fingerprint
    from scripts.evaluate_benchmark import _restore_normalizer

    probes, original = Path(probes).resolve(), Path(original).resolve()
    config_path = original / "configs/fold2_baseline.json"
    cfg = probe.read(config_path)
    manifest_path = Path(cfg["benchmark"]["manifest_path"])
    config_sha, manifest_sha = probe.sha(config_path), probe.sha(manifest_path)
    manifests = probe.read(original / "frozen_manifests.json")
    manifest = manifests[str(manifest_path)]
    train_ids = [row["case_id"] for row in manifest["rows"] if row["partition"] == "train"]
    val_names = [Path(row["path"]).stem for row in manifest["rows"] if row["partition"] == "val"]
    probe.require(len(train_ids) == 54 and len(set(train_ids)) == 54 and len(val_names) == 18,
                  "Recovery probes must use the original fold2 full cohort")
    model_provenance = probe.read(original / "model_provenance.json")
    original_environment = probe.read(original / "environment.json")
    results = {name: probe.read(probes / name / "results.json") for name in NAMES}
    helper_sha = probe.sha(probe.__file__)
    for name, result in results.items():
        arm, mode = name.split("_")
        probe.require(result.get("schema_version") == 1 and result.get("kind") == "abgatr_allocator_recovery_probe"
                      and result.get("mode") == mode and result.get("allocator", {}).get("arm") == arm,
                      "Missing or misidentified allocator probe")
        probe.require(result.get("source_sha256") == frozen and result.get("original_config") == cfg
                      and result.get("config_sha256") == config_sha and result.get("manifest_sha256") == manifest_sha
                      and result.get("probe_script_sha256") == helper_sha, "Probe binding differs from frozen fold2 scientific state")
        probe.require(result.get("discarded") is True and result.get("training_complete") is False
                      and result.get("test_evaluations") == 0 and result.get("training_schedule_updates") == 6750
                      and result.get("field_loads") == {"train": 54, "val": 18 if mode == "production" else 0, "test": 0},
                      "Probe changed the budget, loaded forbidden fields or claimed training completion")
        environment = probe.validate_allocator_environment(arm, {"PYTORCH_CUDA_ALLOC_CONF": result["allocator"]["PYTORCH_CUDA_ALLOC_CONF"]})
        probe.require(environment == result["allocator"] and result.get("tolerances") == probe.TOLERANCES, "Probe allocator/tolerance contract differs")
        probe.require(result.get("stop_after_optimizer_updates") == (500 if mode == "production" else 0), "Probe stop budget differs")
        probe.require(all(result.get("versions", {}).get(key) == original_environment["versions"][key] for key in ("python", "torch")),
                      "Probe Python/PyTorch runtime differs from original training")
        verify_inventory(probes/name, result)
    native, candidate = results["native_production"], results["expandable_production"]
    probe.require(native.get("status") == "failed_oom" and native.get("passed") is False
                  and 0 <= native.get("optimizer_updates", -1) < 500
                  and native.get("attempted_updates") == native["optimizer_updates"] + 1
                  and native.get("prepared_batches") in {native["optimizer_updates"], native["optimizer_updates"] + 1}
                  and [row["after_updates"] for row in native.get("evaluations", [])] == [0],
                  "Native control must reproduce a training OOM after complete initial validation")
    probe.require(candidate.get("status") == "passed_discarded_probe" and candidate.get("passed") is True
                  and candidate.get("attempted_updates") == 500 and probe.production_passed(candidate),
                  "Expandable production probe did not pass the complete500-update gate")
    native_prepared, native_completed = verify_production_trace(probes/"native_production", native, train_ids, val_names)
    candidate_prepared, candidate_completed = verify_production_trace(probes/"expandable_production", candidate, train_ids, val_names)
    for control, treatment in zip(native_prepared, candidate_prepared):
        probe.require(all(control[key] == treatment[key] for key in ("case_id", "sample_name", "query_count", "ordered_query_sha256", "prepared_sampling_sha256")),
                      "Native/candidate ordered query prefix differs")
    for control, treatment in zip(native_completed, candidate_completed):
        probe.require(all(control[key] == treatment[key] for key in ("case_id", "sample_name", "learning_rates", "completed_sampling_sha256")),
                      "Native/candidate optimizer schedule/query prefix differs")

    original_checkpoint = original / "fold2_baseline/best.pt"
    payload = original_checkpoint.read_bytes()
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    probe.require(checkpoint.get("it") == 0 and checkpoint.get("cfg") == cfg, "Original failed run no longer retains its exact initialized checkpoint")
    initial_sha = fingerprint(checkpoint["model"])
    norm_sha = fingerprint(_restore_normalizer(checkpoint).state())
    for result in results.values():
        probe.require(result.get("initial_weight_sha256") == initial_sha, "Probe initialization differs from original fold2 saved weights")
        probe.require(result["versions"] == native["versions"] and result["gpu"] == native["gpu"], "Probe runtime/GPU differs across arms")
    for result in (native, candidate):
        probe.require(math.isclose(result["evaluations"][0]["velocity_parent_macro"], checkpoint["selection_score"], rel_tol=1e-6, abs_tol=1e-8),
                      "Probe initial validation differs from original checkpoint")

    eq_native, eq_candidate = results["native_equivalence"], results["expandable_equivalence"]
    arrays = {}
    for name, result in (("native_equivalence", eq_native), ("expandable_equivalence", eq_candidate)):
        probe.require(result.get("status") == "complete_equivalence" and result.get("passed") is True
                      and result.get("optimizer_updates") == 0 and result.get("case_id") == EQUIVALENCE_CASE
                      and EQUIVALENCE_CASE in train_ids and result.get("case_id") == native.get("last_case_id")
                      and result.get("normalizer_sha256") == norm_sha and result.get("model_provenance") == model_provenance
                      and result.get("final_model_state_sha256") == initial_sha and bool(result.get("gradient_layout")),
                      "Equivalence lacks unchanged initialization, training normalization or the frozen model")
        probe.require(all(isinstance(result.get(key), str) and len(result[key]) == 64 for key in
                          ("batch_sha256", "ordered_query_sha256", "normalizer_sha256")), "Equivalence lacks exact input fingerprints")
        with np.load(probes/name/"equivalence_arrays.npz", allow_pickle=False) as data:
            probe.require(set(data.files) == {"prediction", "gradient", "post_clip_gradient"}, "Equivalence array inventory differs")
            arrays[name] = {key: data[key] for key in data.files}
    comparison = probe.compare_equivalence(eq_candidate, eq_native, arrays["expandable_equivalence"], arrays["native_equivalence"])
    probe.require(comparison["passed"] and comparison == eq_candidate.get("comparison"), "Recomputed allocator mathematical equivalence failed")
    probe.require(eq_candidate.get("reference_dir") == str(probes/"native_equivalence")
                  and eq_candidate.get("reference_result_sha256") == probe.sha(probes/"native_equivalence/results.json"), "Candidate equivalence references a different native proof")
    return {"passed": True, "probe_script_sha256": helper_sha, "source_sha256": frozen,
            "original_initialized_checkpoint_sha256": hashlib.sha256(payload).hexdigest(),
            "initial_weight_sha256": initial_sha, "native_completed_updates": native["optimizer_updates"],
            "native_attempted_updates": native["attempted_updates"], "candidate_completed_updates": candidate["optimizer_updates"],
            "matched_completed_query_prefix_sha256": native["completed_sampling_sha256"],
            "equivalence": comparison, "probe_result_sha256": {name: probe.sha(probes/name/"results.json") for name in NAMES},
            "discarded_optimizer_updates": native["optimizer_updates"] + candidate["optimizer_updates"],
            "scope": "Bounded allocator recovery evidence; does not guarantee future memory fits or bitwise-identical training trajectories"}
