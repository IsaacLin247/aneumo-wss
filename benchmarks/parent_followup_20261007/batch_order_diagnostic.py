#!/usr/bin/env python3
"""Frozen TRAIN-only permutation probe of a constructed nearest-AB-GATr batch.

Natural evaluation retains the adapter's index-based anchor-selection policy.
The paired control remaps both anchor lists to preserve their physical IDs AND
order. Interior predictions are aligned back to their original physical rows.
This tests constructed-batch order, not raw preprocessing/meshing invariance.
"""
import argparse
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
HELPER_PATH = HERE.parent / "parent_followup_20261006/anchor_order_diagnostic.py"
spec = importlib.util.spec_from_file_location("frozen_anchor_diagnostic", HELPER_PATH)
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)

CASE_IDS = ["1005", "4698", "3967"]
PERMUTATIONS = [{"name": "identity_repeat", "kind": "identity"}, {"name": "reverse", "kind": "reverse"},
                *[{"name": f"shuffle_{i + 1}", "kind": "shuffle", "seed": 610701 + i} for i in range(3)]]
THRESHOLDS = {"relative_prediction_disagreement": .01, "absolute_velocity_error_difference": .01,
              "control_disagreement": 1e-5, "baseline_jitter": 1e-6}


def validate_protocol(protocol, manifest):
    if (protocol.get("schema_version") != 1 or protocol.get("kind") != "abgatr_batch_order_diagnostic"
            or protocol.get("case_ids") != CASE_IDS or protocol.get("permutations") != PERMUTATIONS
            or protocol.get("thresholds") != THRESHOLDS
            or protocol.get("regions") not in (["surface", "interior", "both"], ["both"])):
        raise ValueError("Protocol differs from the declared batch-order cases, permutations, regions or thresholds")
    rows = []
    for case in CASE_IDS:
        matching = [row for row in manifest["rows"] if row["case_id"] == case]
        if len(matching) != 1 or matching[0]["partition"] != "train":
            raise ValueError("Batch-order diagnostic only loads the three prescribed training cases")
        rows.append(matching[0])
    return rows


def permutations(n_interior, n_wall, variant, region, device):
    """Arrays map new row -> original physical row; RNG streams are independent."""
    if region not in ("surface", "interior", "both"):
        raise ValueError("Invalid region")
    if variant not in PERMUTATIONS:
        raise ValueError("Undeclared permutation")
    values = []
    for size, name, stream in ((n_interior, "interior", 0), (n_wall, "surface", 1)):
        index = np.arange(size, dtype=np.int64)
        if region in (name, "both"):
            if variant["kind"] == "reverse":
                index = index[::-1].copy()
            elif variant["kind"] == "shuffle":
                index = np.random.default_rng(np.random.SeedSequence([variant["seed"], stream])).permutation(size)
        values.append(torch.as_tensor(index, device=device))
    return tuple(values)


def validate_permutation(index, size, device):
    if (not isinstance(index, torch.Tensor) or index.dtype != torch.long or index.device != device
            or index.shape != (size,) or not torch.equal(index.sort().values, torch.arange(size, device=device))):
        raise ValueError("Rows must form a complete, device-local permutation")


def reorder_batch(batch, interior_order, surface_order):
    row_fields = {"feat", "xyz", "interior_mask", "wall_mask", "t_v", "t_p", "t_wss", "dist",
                  "abgatr_pos", "abgatr_scalars", "abgatr_vectors"}
    metadata_fields = {"n_interior", "n_wall", "Re", "name", "scales"}
    unknown = set(batch) - row_fields - metadata_fields
    if unknown:
        raise ValueError(f"Unhandled batch fields, including any pairwise/index structures: {sorted(unknown)}")
    ni, nw = int(batch["interior_mask"].sum()), int(batch["wall_mask"].sum())
    device = batch["interior_mask"].device
    validate_permutation(interior_order, ni, device)
    validate_permutation(surface_order, nw, device)
    if (not torch.equal(batch["interior_mask"], torch.arange(ni + nw, device=device) < ni)
            or not torch.equal(batch["wall_mask"], ~batch["interior_mask"])):
        raise ValueError("Expected the existing evaluation batch's interior-then-wall layout")
    for key in row_fields & set(batch):
        value = batch[key]
        if key == "dist" and value is None:
            continue
        if not isinstance(value, torch.Tensor) or not value.ndim or len(value) != ni + nw or value.device != device:
            raise ValueError(f"Malformed declared row-aligned field: {key}")
    if any(isinstance(batch[key], torch.Tensor) for key in metadata_fields & set(batch)):
        raise ValueError("Unexpected tensor metadata requires an explicit reindexing rule")
    order = torch.cat((interior_order, surface_order + ni))
    return {key: value[order] if key in row_fields and isinstance(value, torch.Tensor)
            else value for key, value in batch.items()}


def remap_anchors(physical_anchor_ids, new_to_old):
    """Preserve ordered physical identities, not just their unordered set."""
    remapped = torch.argsort(new_to_old)[physical_anchor_ids]
    if not torch.equal(new_to_old[remapped], physical_anchor_ids):
        raise RuntimeError("Anchor remapping did not preserve physical IDs and order")
    return remapped


def align_predictions(prediction, new_to_old):
    order = np.asarray(new_to_old, dtype=np.int64)
    if prediction.shape[0] != len(order) or not np.array_equal(np.sort(order), np.arange(len(order))):
        raise ValueError("Cannot align an incomplete query permutation")
    result = np.empty_like(prediction)
    result[order] = prediction
    return result


class PhysicalPoolCapture:
    def __init__(self, original, interior_order, surface_order, max_anchors):
        self.original = original
        self.interior_order = interior_order.detach().cpu().numpy()
        self.surface_order = surface_order.detach().cpu().numpy()
        self.max_anchors, self.records = max_anchors, []

    def __call__(self, data):
        result = self.original(data)
        graph, arrays, _ = diagnostic.capture_graph(result, self.max_anchors)
        volume_slots = result["volume"]["anchors_index"].detach().cpu().numpy()
        if (volume_slots.dtype.kind not in "iu" or volume_slots.ndim != 1 or not len(volume_slots)
                or volume_slots.min() < 0 or volume_slots.max() >= len(self.interior_order)):
            raise ValueError("Invalid captured volume anchor indices")
        physical_volume = self.interior_order[volume_slots]
        physical_surface = self.surface_order[arrays["surface_anchor_ids"]]
        sources = self.surface_order[arrays["edge_source_wall_ids"]]
        targets = self.surface_order[arrays["edge_target_anchor_wall_ids"]]
        codes = np.sort(sources * len(self.surface_order) + targets)
        graph.update(physical_edge_sha256=diagnostic.fingerprint(codes),
                     surface_anchor_set_sha256=diagnostic.fingerprint(np.sort(physical_surface)),
                     surface_anchor_order_sha256=diagnostic.fingerprint(physical_surface),
                     volume_anchor_set_sha256=diagnostic.fingerprint(np.sort(physical_volume)),
                     volume_anchor_order_sha256=diagnostic.fingerprint(physical_volume))
        graph.pop("anchor_set_sha256")
        graph.pop("anchor_order_sha256")
        graph["capture_safety_upper_bound"] = graph.pop("neighbor_cap_per_surface_point")
        graph["surface_points_at_capture_upper_bound"] = graph.pop("surface_points_at_cap")
        graph["policy"] = "nearest32_radius_with_exact_cutoff_ties"
        graph["cap_note"] = "Capture bound is total anchor count; nearest32 policy permits exact cutoff ties."
        physical = {"volume_anchor_physical_ids": physical_volume, "surface_anchor_physical_ids": physical_surface,
                    "edge_source_wall_physical_ids": sources, "edge_target_wall_physical_ids": targets,
                    "query_new_to_original": self.interior_order, "wall_new_to_original": self.surface_order}
        self.records.append((graph, physical, codes))
        return result


def forward(model, batch, interior_order, surface_order, control_anchors=None, *, capture=True):
    from src.models import forward_model
    observer = PhysicalPoolCapture(model._pooler, interior_order, surface_order, model.surface_anchors)
    with torch.no_grad(), patch.object(model, "_pooler", observer if capture else model._pooler):
        if control_anchors is None:
            prediction = forward_model(model, batch)
        else:
            with diagnostic.anchor_override(model, batch, *control_anchors):
                prediction = forward_model(model, batch)
    if prediction.shape != (len(batch["feat"]), 5) or not torch.isfinite(prediction).all():
        raise RuntimeError("Invalid frozen model output")
    prediction = prediction[batch["interior_mask"], :3].float().cpu().numpy() * batch["scales"][0]
    aligned = align_predictions(prediction, interior_order.cpu().numpy())
    if not capture:
        return aligned
    if len(observer.records) != 1:
        raise RuntimeError("Expected exactly one actual nearest pooler call")
    return aligned, *observer.records[0]


def anchor_changes(actual, baseline):
    values = {}
    for region in ("surface", "volume"):
        key = f"{region}_anchor_physical_ids"
        first, second = actual[key], baseline[key]
        intersection = len(np.intersect1d(first, second))
        values[region] = {"same_ordered_physical_ids": np.array_equal(first, second),
                          "same_physical_set": np.array_equal(np.sort(first), np.sort(second)),
                          "fraction_baseline_anchors_lost": 1 - intersection / len(second)}
    return values


def gate(cases, thresholds, regions=("surface", "interior", "both")):
    if (thresholds != THRESHOLDS or list(regions) not in (["surface", "interior", "both"], ["both"])
            or [case.get("case_id") for case in cases] != CASE_IDS):
        raise ValueError("Gate requires all prescribed cases and declared thresholds/regions")
    expected_trials = [(region, variant) for region in regions for variant in PERMUTATIONS[1:]]
    expected_checks = {"capture_vs_plain", "checkpoint_replay_vs_saved", "identity_repeat_disagreement",
                       "absolute_saved_error_difference"}
    numerical, structural, material = [], [], []
    for case in cases:
        trials = case.get("trials", [])
        if (set(case.get("baseline_checks", {})) != expected_checks or len(trials) != len(expected_trials)
                or any(trial.get("region") != region or any(trial.get(key) != variant.get(key)
                    for key in ("name", "kind", "seed"))
                    for trial, (region, variant) in zip(trials, expected_trials))):
            raise ValueError("Gate requires the complete original-order trial and baseline-check inventory")
        for check, value in case["baseline_checks"].items():
            if not np.isfinite(value) or not 0 <= value <= thresholds["baseline_jitter"]:
                numerical.append({"case_id": case["case_id"], "check": check, "value": value})
        for trial in case["trials"]:
            control = trial["remapped_control"]
            if (control["graph_vs_baseline"]["physical_edges_changed"]
                    or any(not value["same_ordered_physical_ids"] for value in control["anchors_vs_baseline"].values())):
                structural.append({"case_id": case["case_id"], "region": trial["region"], "permutation": trial["name"]})
            score = control["relative_prediction_disagreement"]
            if not np.isfinite(score) or not 0 <= score <= thresholds["control_disagreement"]:
                numerical.append({"case_id": case["case_id"], "check": f"{trial['region']}/{trial['name']}/remapped", "value": score})
            natural = trial["natural"]
            if (not np.isfinite(natural["relative_prediction_disagreement"]) or natural["relative_prediction_disagreement"] < 0
                    or not np.isfinite(natural["velocity_error_difference"])):
                raise ValueError("Natural trial has invalid or nonfinite metrics")
            if (natural["relative_prediction_disagreement"] >= thresholds["relative_prediction_disagreement"]
                    or abs(natural["velocity_error_difference"]) >= thresholds["absolute_velocity_error_difference"]):
                material.append({"case_id": case["case_id"], "region": trial["region"], "permutation": trial["name"]})
    status = ("inconclusive_control_failure" if numerical or structural else
              "material_index_based_anchor_sensitivity" if material else "no_material_batch_order_sensitivity_detected")
    return {"status": status, "numerical_failures": numerical, "structural_failures": structural,
            "material_natural_trials": material, "normalization_experiment_may_proceed": not numerical and not structural and not material,
            "scope": "Three prescribed TRAIN cases and one checkpoint; constructed-batch order only, not raw preprocessing or universal permutation invariance."}


def verify_completed_run(repo, run_dir, manifest_path, manifest, protocol, queue):
    root = run_dir.parent
    if (run_dir.name != "confirm_seed2345_nearest" or protocol.get("reference_run") != str(run_dir)
            or protocol.get("checkpoint_sha256") != diagnostic.sha(run_dir / "best.pt")
            or protocol.get("manifest_sha256") != diagnostic.sha(manifest_path)
            or protocol.get("completed_queue_status_sha256") != diagnostic.sha(root / "status.json")):
        raise ValueError("Completed run differs from the prescribed first confirmation/checkpoint/manifest")
    status = diagnostic.read(root / "status.json")
    sources = queue._source_hashes(repo)
    if (status.get("status") != "complete" or status.get("test_evaluations") != 0
            or len(status.get("jobs", [])) != 5
            or any(job.get("status") != "complete" or job.get("exit_code") != 0 for job in status["jobs"])
            or diagnostic.read(root / "frozen_sources.json") != sources
            or status.get("summary_sha256") != diagnostic.sha(root / "summary.json")):
        raise ValueError("Nearest comparison is not an intact complete validation-only run")
    expected_core = {"protocol.json", "frozen_sources.json", "frozen_input_hashes.json", "frozen_manifests.json",
                     "frozen_job_candidates.json", "reference.json", "source_changes.json"}
    if set(status.get("core_sha256", {})) != expected_core:
        raise ValueError("Completed comparison core inventory differs")
    artifacts = {str(root / "status.json"): diagnostic.sha(root / "status.json"),
                 str(root / "summary.json"): diagnostic.sha(root / "summary.json")}
    for relative, expected in status["core_sha256"].items():
        path = root / relative
        if diagnostic.sha(path) != expected:
            raise ValueError("Completed comparison core changed")
        artifacts[str(path)] = expected
    for path, expected in diagnostic.read(root / "frozen_input_hashes.json").items():
        if diagnostic.sha(path) != expected:
            raise ValueError("Completed comparison input/proof changed")
        artifacts[path] = expected
    matches = [job for job in status["jobs"] if job.get("name") == run_dir.name]
    if len(matches) != 1 or matches[0].get("seed") != 2345 or matches[0].get("stage") != "confirmation":
        raise ValueError("Missing/ambiguous first fixed confirmation")
    job = matches[0]
    candidate = diagnostic.read(root / "frozen_job_candidates.json")[job["name"]][str(job["lr"])]
    if job.get("command") != candidate["command"] or "--evaluate-test" in job["command"]:
        raise ValueError("Completed command differs from frozen candidate")
    cfg = candidate["config"]
    if (cfg.get("seed") != 2345 or cfg["model"].get("pooling_neighbors") != "nearest32_radius"
            or cfg["train"].get("targets") != "velocity" or cfg["train"].get("field_norm") != "global"):
        raise ValueError("Require the completed global-scale nearest-support velocity model")
    result, sampling = queue._check_result(run_dir, job, cfg, manifest, sources)
    if job.get("sampling_sha256") != sampling or job.get("selection_score") != result["selection_score"]:
        raise ValueError("Completed result differs from queue status")
    artifacts.update({str(run_dir / relative): value for relative, value in queue._artifact_inventory(run_dir).items()})
    return cfg, result, sources, artifacts


def run(args):
    repo, run_dir, manifest_path, protocol_path, output = (Path(value).resolve() for value in
        (args.repo_root, args.run_dir, args.manifest, args.protocol, args.output_dir))
    if output.exists() or output.is_relative_to(run_dir.parent) or run_dir.parent.is_relative_to(output):
        raise FileExistsError("Diagnostic output must be new and separate from the completed queue")
    sys.path.insert(0, str(repo))
    from scripts import run_parent_queue as queue
    from scripts.analyze_parent_queue import _spatial_one
    from src.benchmark import load_benchmark
    from src.dataset import Normalizer, build_tensors, load_sample
    from src.models import build_model
    from src.train_gen import _tensor_options, set_seed
    if Path(inspect.getfile(queue)).resolve() != repo / "scripts/run_parent_queue.py":
        raise RuntimeError("Imported scientific source differs from requested repository")
    protocol = diagnostic.read(protocol_path)
    manifest = load_benchmark(manifest_path)  # All rows: hashes/scalar case+m only, not solution arrays.
    rows = validate_protocol(protocol, manifest)
    cfg, completed, sources, artifacts = verify_completed_run(repo, run_dir, manifest_path, manifest, protocol, queue)
    for path in (protocol_path, manifest_path, Path(__file__).resolve(), HELPER_PATH):
        artifacts[str(path)] = diagnostic.sha(path)
    if protocol.get("diagnostic_helper_sha256") is not None and protocol["diagnostic_helper_sha256"] != diagnostic.sha(HELPER_PATH):
        raise ValueError("Frozen diagnostic helper changed")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("This declared diagnostic requires actual CUDA inference")
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if (checkpoint["cfg"] != cfg or checkpoint["it"] != completed["iter"]
            or checkpoint["selection_score"] != completed["selection_score"]):
        raise ValueError("Checkpoint metadata differs from completed training")
    norm = Normalizer()
    for key, value in checkpoint["norm"].items():
        setattr(norm, key, np.asarray(value, dtype=checkpoint["norm_dtypes"].get(key)) if isinstance(value, list) else value)
    norm_hash = diagnostic.fingerprint(vars(norm))
    metadata = diagnostic.read(run_dir / "run_metadata.json")
    saved_cases = diagnostic.read(run_dir / "per_case_metrics.json")["train"]
    output.mkdir(parents=True, exist_ok=False)
    diagnostic.write(output / "protocol.json", protocol)
    started, cases, model = time.time(), [], None
    for row in rows:
        print(f"TRAIN case {row['case_id']}: fixed-feature constructed-batch permutations", flush=True)
        sample = load_sample(row["path"], with_eig=cfg["model"].get("use_eig", False), expected_sha256=row["sha256"])
        batch = build_tensors(sample, norm, device=device, **_tensor_options(cfg))
        original_hash = diagnostic.fingerprint(batch)
        sample_hash = diagnostic.fingerprint(sample)
        if model is None:
            set_seed(cfg["seed"])
            model = build_model(cfg, batch["feat"].shape[1]).to(device).eval()
            model.load_state_dict(checkpoint["model"], strict=True)
            if model.provenance() != metadata["model_provenance"]:
                raise ValueError("Frozen model/dependency provenance changed")
            weights_hash = diagnostic.fingerprint(model.state_dict())
        ni, nw = int(batch["interior_mask"].sum()), int(batch["wall_mask"].sum())
        identity_v, identity_s = permutations(ni, nw, PERMUTATIONS[0], "both", batch["feat"].device)
        volume = model._anchors(ni, model.volume_anchors, device)
        surface = model._anchors(nw, model.surface_anchors, device)
        truth = sample["interior"][:, 4:7]
        baseline, base_graph, base_arrays, base_codes = forward(model, batch, identity_v, identity_s)
        plain = forward(model, batch, identity_v, identity_s, capture=False)
        repeated, repeat_graph, repeat_arrays, repeat_codes = forward(model, batch, identity_v, identity_s, (volume, surface))
        if not np.array_equal(base_codes, repeat_codes):
            raise RuntimeError("Identity repeat changed physical edges")
        matching = [case for case in saved_cases if str(case["case"]) == row["case_id"]]
        if len(matching) != 1 or matching[0]["source_sha256"] != row["sha256"]:
            raise ValueError("Missing/ambiguous saved training prediction")
        saved_path = (run_dir / matching[0]["prediction_file"]).resolve()
        if not saved_path.is_relative_to(run_dir / "predictions/train"):
            raise ValueError("Saved prediction is outside training artifacts")
        with np.load(saved_path, allow_pickle=False) as saved:
            if (str(saved["name"]) != sample["name"] or not np.array_equal(saved["interior_xyz"], sample["interior"][:, :3])
                    or not np.allclose(saved["true_velocity"], truth, rtol=1e-6, atol=1e-8)):
                raise ValueError("Saved prediction geometry/identity differs")
            saved_velocity = saved["velocity"].copy()
        baseline_error = diagnostic.relative_disagreement(baseline, truth)
        checks = {"capture_vs_plain": diagnostic.relative_disagreement(baseline, plain),
                  "checkpoint_replay_vs_saved": diagnostic.relative_disagreement(baseline, saved_velocity),
                  "identity_repeat_disagreement": diagnostic.relative_disagreement(repeated, baseline),
                  "absolute_saved_error_difference": abs(baseline_error - matching[0]["vel"])}
        case = {"case_id": row["case_id"], "parent_id": row["parent_id"], "source_sha256": row["sha256"],
                "sample_sha256": sample_hash, "batch_sha256": original_hash, "baseline_checks": checks,
                "baseline": {"velocity_relative_l2": baseline_error, "graph": base_graph,
                             "spatial": _spatial_one(baseline, truth)}, "trials": []}
        case_dir = output / row["case_id"]
        case_dir.mkdir()
        np.savez_compressed(case_dir / "baseline.npz", velocity=baseline, true_velocity=truth, **base_arrays)
        for region in protocol["regions"]:
            for variant in PERMUTATIONS[1:]:
                order_v, order_s = permutations(ni, nw, variant, region, batch["feat"].device)
                changed = reorder_batch(batch, order_v, order_s)
                changed_hash = diagnostic.fingerprint(changed)
                restored = reorder_batch(changed, torch.argsort(order_v), torch.argsort(order_s))
                if diagnostic.fingerprint(restored) != original_hash:
                    raise RuntimeError("Constructed batch changed beyond row ordering")
                controlled_anchors = (remap_anchors(volume, order_v), remap_anchors(surface, order_s))
                trial = {**variant, "region": region, "batch_sha256": changed_hash}
                for name, anchors in (("natural", None), ("remapped_control", controlled_anchors)):
                    prediction, graph, arrays, codes = forward(model, changed, order_v, order_s, anchors)
                    error = diagnostic.relative_disagreement(prediction, truth)
                    record = {"relative_prediction_disagreement": diagnostic.relative_disagreement(prediction, baseline),
                              "velocity_relative_l2": error, "velocity_error_difference": error - baseline_error,
                              "spatial": _spatial_one(prediction, truth), "graph": graph,
                              "graph_vs_baseline": diagnostic.compare_graph(codes, base_codes),
                              "anchors_vs_baseline": anchor_changes(arrays, base_arrays)}
                    trial[name] = record
                    np.savez_compressed(case_dir / f"{region}_{variant['name']}_{name}.npz", velocity=prediction, **arrays)
                    if diagnostic.fingerprint(changed) != changed_hash:
                        raise RuntimeError("Forward modified permuted input tensors")
                case["trials"].append(trial)
                print(f"  {region}/{variant['name']}: natural={trial['natural']['relative_prediction_disagreement']:.7g}; remapped={trial['remapped_control']['relative_prediction_disagreement']:.7g}", flush=True)
                del changed, restored
        if (diagnostic.fingerprint(model.state_dict()) != weights_hash or diagnostic.fingerprint(vars(norm)) != norm_hash
                or diagnostic.fingerprint(batch) != original_hash or diagnostic.fingerprint(sample) != sample_hash):
            raise RuntimeError("Weights, normalizer, features, geometry or targets mutated")
        cases.append(case)
        diagnostic.write(case_dir / "summary.json", case)
        del batch
    if queue._source_hashes(repo) != sources or any(diagnostic.sha(path) != expected for path, expected in artifacts.items()):
        raise RuntimeError("Frozen source or completed artifact changed during diagnostic")
    if any(diagnostic.sha(row["path"]) != row["sha256"] for row in rows):
        raise RuntimeError("Training sample changed during diagnostic")
    summary = {"schema_version": 1, "kind": protocol["kind"], "status": "complete", "protocol_sha256": diagnostic.sha(protocol_path),
               "scope": "Constructed-batch row order with frozen weights/features/queries; does not test raw preprocessing or all unseen meshes",
               "source_sha256": sources, "artifact_sha256": artifacts, "model_provenance": model.provenance(),
               "weights_before_after_sha256": weights_hash, "normalizer_before_after_sha256": norm_hash,
               "field_loads": {"train_case_ids": CASE_IDS, "val": 0, "test": 0}, "optimizer_updates": 0,
               "device": str(device), "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
               "numpy": np.__version__, "wall_s": time.time() - started, "thresholds": THRESHOLDS,
               "cases": cases, "gate": gate(cases, THRESHOLDS, protocol["regions"])}
    summary["output_artifact_sha256"] = {str(path.relative_to(output)): diagnostic.sha(path)
        for path in sorted(output.rglob("*")) if path.is_file()}
    diagnostic.write(output / "results.json", summary)
    print(json.dumps({"status": "complete", "gate": summary["gate"], "output": str(output)}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "run-dir", "manifest", "protocol", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
