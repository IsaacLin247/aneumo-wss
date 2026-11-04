#!/usr/bin/env python3
"""TRAIN-only replay of a deliberately changed nearest-radius pooling support.

This does not train or establish an accuracy improvement. It verifies whether
the candidate graph policy removes material anchor-order sensitivity for the
same frozen weights, normalization, geometries, queries and physical anchor sets.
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


def load_helper(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


diagnostic = load_helper("anchor_order_diagnostic")
nearest = load_helper("nearest_radius_pooling")


def validate_protocol(protocol, original):
    if protocol.get("schema_version") != 1 or protocol.get("kind") != "abgatr_nearest_pooling_replay":
        raise ValueError("Unsupported nearest pooling replay protocol")
    for key in ("case_ids", "permutations", "manifest_sha256", "checkpoint_sha256", "reference_run"):
        if protocol.get(key) != original.get(key):
            raise ValueError(f"Replay must retain the original frozen {key}")
    expected_thresholds = {"relative_prediction_disagreement": 1e-5, "baseline_jitter": 1e-6}
    if protocol.get("thresholds") != expected_thresholds:
        raise ValueError("Replay numerical thresholds differ from the predeclared 1e-5/1e-6 gate")
    if protocol.get("pooling") != {"radius": 1.0, "max_neighbors": 32, "chunk_size": 512}:
        raise ValueError("Replay must use the predeclared nearest-radius support parameters")


def verify_diagnostic(directory, expected_results_sha, sources):
    directory = Path(directory).resolve()
    result_path = directory / "results.json"
    if diagnostic.sha(result_path) != expected_results_sha:
        raise ValueError("Original diagnostic results hash mismatch")
    original = diagnostic.read(result_path)
    protocol = diagnostic.read(directory / "protocol.json")
    if (original.get("schema_version") != 1 or original.get("status") != "complete"
            or original.get("kind") != "abgatr_anchor_order_diagnostic"
            or original.get("source_sha256") != sources
            or original.get("protocol_sha256") != diagnostic.sha(directory / "protocol.json")
            or original.get("optimizer_updates") != 0
            or original.get("field_loads") != {"train_case_ids": protocol["case_ids"], "val": 0, "test": 0}
            or original.get("gate", {}).get("status") != "material_sensitivity"
            or original.get("gate", {}).get("normalization_experiment_may_proceed") is not False
            or [case.get("case_id") for case in original.get("cases", [])] != protocol["case_ids"]):
        raise ValueError("Original diagnostic status, source, scope or case identity is invalid")
    artifacts = original.get("artifact_sha256", {})
    outputs = original.get("output_artifact_sha256", {})
    if not artifacts or not outputs:
        raise ValueError("Original diagnostic lacks artifact fingerprints")
    checked = {str(result_path): expected_results_sha}
    for path, expected in artifacts.items():
        if diagnostic.sha(path) != expected:
            raise ValueError(f"Original diagnostic artifact changed: {path}")
        checked[str(Path(path).resolve())] = expected
    for relative, expected in outputs.items():
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory) or diagnostic.sha(path) != expected:
            raise ValueError(f"Original diagnostic output changed or escaped directory: {relative}")
        checked[str(path)] = expected
    return original, protocol, checked


def replay_gate(cases, thresholds):
    numerical, graph = [], []
    for case in cases:
        for name, value in case["baseline_checks"].items():
            if not np.isfinite(value) or value > thresholds["baseline_jitter"]:
                numerical.append({"case_id": case["case_id"], "check": name, "value": value})
        for variant in case["permutations"]:
            if variant["graph_vs_nearest_baseline"]["physical_edges_changed"]:
                graph.append({"case_id": case["case_id"], "permutation": variant["name"]})
            if (not np.isfinite(variant["relative_prediction_disagreement"])
                    or variant["relative_prediction_disagreement"] > thresholds["relative_prediction_disagreement"]):
                numerical.append({"case_id": case["case_id"], "check": variant["name"],
                                  "value": variant["relative_prediction_disagreement"]})
    return {"status": "passed" if not graph and not numerical else "failed",
            "physical_edge_invariance": not graph, "graph_failures": graph,
            "numerical_failures": numerical,
            "new_baseline_training_may_proceed": not graph and not numerical,
            "interpretation": "Changed support policy passed only if physical edges match exactly and numerical gates hold. Frozen-weight TRAIN errors do not establish improved generalization."}


def execute_forward(model, batch, pooler, volume, surface, variant=None, *, capture=True):
    """Only pooler replacement and optional anchor ordering; original forward API."""
    from src.models import forward_model
    wrapper = diagnostic.PoolCapture(pooler, len(surface)) if capture else pooler
    with torch.no_grad(), patch.object(model, "_pooler", wrapper):
        if variant is None:
            output = forward_model(model, batch)
        else:
            ordered = diagnostic.permuted_indices(surface, variant)
            if not torch.equal(ordered.sort().values, surface.sort().values):
                raise RuntimeError("Physical surface anchor set changed")
            with diagnostic.anchor_override(model, batch, volume, ordered):
                output = forward_model(model, batch)
    if output.shape != (len(batch["feat"]), 5) or not torch.isfinite(output).all():
        raise RuntimeError("Invalid frozen model output")
    velocity = output[batch["interior_mask"], :3].float().cpu().numpy() * batch["scales"][0]
    if not capture:
        return velocity
    if len(wrapper.records) != 1:
        raise RuntimeError("Expected one actual pooler invocation")
    graph, arrays, codes = wrapper.records[0]
    # capture_graph's count is a validation upper bound. Nearest ties are allowed
    # above 32; do not mislabel the total anchor count as the support policy cap.
    graph["capture_safety_upper_bound"] = graph.pop("neighbor_cap_per_surface_point")
    graph["surface_points_at_capture_upper_bound"] = graph.pop("surface_points_at_cap")
    graph["neighbor_target_before_ties"] = 32
    graph["surface_points_with_32_edges"] = int((arrays["outgoing_counts_by_wall_id"] == 32).sum())
    graph["surface_points_with_more_than_32_edges"] = int((arrays["outgoing_counts_by_wall_id"] > 32).sum())
    graph["cap_note"] = "Nearest support includes all exact cutoff ties; more than32 neighbors are permitted."
    return velocity, graph, arrays, codes


def run(args):
    repo, run_dir, manifest_path, protocol_path, old_dir, output = (
        Path(value).resolve() for value in (args.repo_root, args.run_dir, args.manifest,
                                          args.protocol, args.diagnostic_dir, args.output_dir))
    if output.exists() or any(output == path or output.is_relative_to(path) or path.is_relative_to(output)
                              for path in (run_dir, old_dir)):
        raise FileExistsError("Replay output must be a new directory outside original artifacts")
    sys.path.insert(0, str(repo))
    from scripts import run_parent_queue as queue
    from scripts.analyze_parent_queue import _spatial_one
    from src.benchmark import load_benchmark
    from src.dataset import Normalizer, build_tensors, load_sample
    from src.models import build_model
    from src.train_gen import _tensor_options, set_seed

    if Path(inspect.getfile(queue)).resolve() != repo / "scripts/run_parent_queue.py":
        raise RuntimeError("Imported source differs from the requested frozen repository")
    protocol = diagnostic.read(protocol_path)
    sources = queue._source_hashes(repo)
    old, original_protocol, frozen = verify_diagnostic(old_dir, protocol["diagnostic_results_sha256"], sources)
    validate_protocol(protocol, original_protocol)
    for key, path in (("manifest_sha256", manifest_path), ("checkpoint_sha256", run_dir / "best.pt"),
                      ("nearest_pooling_sha256", HERE / "nearest_radius_pooling.py"),
                      ("diagnostic_script_sha256", HERE / "anchor_order_diagnostic.py")):
        if protocol.get(key) != diagnostic.sha(path):
            raise ValueError(f"Replay protocol fingerprint differs: {key}")
    if Path(protocol["reference_run"]).resolve() != run_dir:
        raise ValueError("Replay run differs from the frozen checkpoint location")
    manifest = load_benchmark(manifest_path)
    rows = diagnostic.validate_protocol(original_protocol, manifest)
    cfg, metadata = diagnostic.read(run_dir / "config.json"), diagnostic.read(run_dir / "run_metadata.json")
    result, _ = queue._check_result(run_dir, {"stage": "confirm", "manifest": str(manifest_path),
                                  "iters": cfg["train"]["iters"]}, cfg, manifest, sources)
    if (cfg["model"].get("kind") != "abgatr" or cfg["model"].get("pooling_mode") != "message_passing"
            or cfg["model"].get("pooling_radius") != protocol["pooling"]["radius"]):
        raise ValueError("Replay requires the unchanged original AB-GATr geometry radius")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Replay requires actual CUDA inference")
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if (checkpoint["cfg"] != cfg or checkpoint["it"] != result["iter"]
            or checkpoint["selection_score"] != result["selection_score"]):
        raise ValueError("Frozen checkpoint metadata differs from the verified result")
    norm = Normalizer()
    for key, value in checkpoint["norm"].items():
        setattr(norm, key, np.asarray(value, dtype=checkpoint["norm_dtypes"].get(key)) if isinstance(value, list) else value)
    norm_hash = diagnostic.fingerprint(vars(norm))
    if norm_hash != old["normalizer_before_after_sha256"]:
        raise ValueError("Normalizer differs from the original diagnostic")
    for path in (protocol_path, manifest_path, Path(__file__), HERE / "nearest_radius_pooling.py", HERE / "anchor_order_diagnostic.py"):
        frozen[str(path.resolve())] = diagnostic.sha(path)
    cases, model = [], None
    started = time.time()
    output.mkdir(parents=True, exist_ok=False)
    diagnostic.write(output / "protocol.json", protocol)
    for row, old_case in zip(rows, old["cases"]):
        print(f"TRAIN case {row['case_id']}: frozen original vs changed nearest support", flush=True)
        sample = load_sample(row["path"], with_eig=cfg["model"].get("use_eig", False), expected_sha256=row["sha256"])
        batch = build_tensors(sample, norm, device=device, **_tensor_options(cfg))
        sample_hash, batch_hash = diagnostic.fingerprint(sample), diagnostic.fingerprint(batch)
        if (sample_hash != old_case["sample_sha256"] or batch_hash != old_case["batch_sha256"]
                or row["case_id"] != old_case["case_id"] or row["sha256"] != old_case["source_sha256"]):
            raise ValueError("Replay geometry/features/targets differ from the original diagnostic")
        if model is None:
            set_seed(cfg["seed"])
            model = build_model(cfg, batch["feat"].shape[1]).to(device).eval()
            model.load_state_dict(checkpoint["model"], strict=True)
            if model.provenance() != metadata["model_provenance"] or model.provenance() != old["model_provenance"]:
                raise ValueError("Model/dependency provenance differs from frozen training/diagnostic")
            weights_hash = diagnostic.fingerprint(model.state_dict())
            if weights_hash != old["weights_before_after_sha256"]:
                raise ValueError("Weights differ from original diagnostic")
        volume = model._anchors(int(batch["interior_mask"].sum()), model.volume_anchors, device)
        surface = model._anchors(int(batch["wall_mask"].sum()), model.surface_anchors, device)
        pooler = nearest.NearestRadiusPooling(r=protocol["pooling"]["radius"],
            max_neighbors=protocol["pooling"]["max_neighbors"], chunk_size=protocol["pooling"]["chunk_size"])
        truth = sample["interior"][:, 4:7]
        original_pooler = model._pooler
        original_velocity, original_graph, _, original_codes = execute_forward(model, batch, original_pooler, volume, surface)
        with np.load(old_dir / row["case_id"] / "baseline.npz", allow_pickle=False) as payload:
            saved_original = payload["velocity"].copy()
            if (not np.array_equal(payload["surface_anchor_ids"], surface.cpu().numpy())
                    or not np.array_equal(payload["volume_anchor_ids"], volume.cpu().numpy())
                    or not np.array_equal(payload["true_velocity"], truth)):
                raise ValueError("Frozen anchor sets/order or diagnostic truth differ")
        if original_graph["physical_edge_sha256"] != old_case["baseline"]["graph"]["physical_edge_sha256"]:
            raise ValueError("Original graph failed exact replay")
        baseline, baseline_graph, base_arrays, baseline_codes = execute_forward(model, batch, pooler, volume, surface)
        plain = execute_forward(model, batch, pooler, volume, surface, capture=False)
        baseline_error = diagnostic.relative_disagreement(baseline, truth)
        original_error = diagnostic.relative_disagreement(original_velocity, truth)
        checks = {"original_replay_vs_original_diagnostic": diagnostic.relative_disagreement(original_velocity, saved_original),
                  "nearest_capture_vs_plain": diagnostic.relative_disagreement(baseline, plain)}
        case = {"case_id": row["case_id"], "parent_id": row["parent_id"], "source_sha256": row["sha256"],
                "sample_sha256": sample_hash, "batch_sha256": batch_hash, "baseline_checks": checks,
                "original": {"velocity_relative_l2": original_error, "spatial": _spatial_one(original_velocity, truth),
                             "physical_edge_sha256": original_graph["physical_edge_sha256"]},
                "nearest_baseline": {"velocity_relative_l2": baseline_error, "spatial": _spatial_one(baseline, truth),
                                     "graph": baseline_graph},
                "changed_support_vs_original": {"relative_prediction_disagreement": diagnostic.relative_disagreement(baseline, original_velocity),
                    "velocity_error_difference": baseline_error - original_error,
                    "graph": diagnostic.compare_graph(baseline_codes, original_codes)}, "permutations": []}
        case_dir = output / row["case_id"]
        case_dir.mkdir()
        np.savez_compressed(case_dir / "nearest_baseline.npz", velocity=baseline, true_velocity=truth,
                            volume_anchor_ids=volume.cpu().numpy(), **base_arrays)
        for variant in protocol["permutations"]:
            prediction, graph, arrays, codes = execute_forward(model, batch, pooler, volume, surface, variant)
            error = diagnostic.relative_disagreement(prediction, truth)
            disagreement = diagnostic.relative_disagreement(prediction, baseline)
            if variant["name"] == "identity_repeat":
                checks["nearest_identity_repeat"] = disagreement
            record = {**variant, "relative_prediction_disagreement": disagreement,
                      "velocity_relative_l2": error, "velocity_error_difference": error - baseline_error,
                      "spatial": _spatial_one(prediction, truth), "graph": graph,
                      "graph_vs_nearest_baseline": diagnostic.compare_graph(codes, baseline_codes)}
            case["permutations"].append(record)
            np.savez_compressed(case_dir / f"{variant['name']}.npz", velocity=prediction,
                                volume_anchor_ids=volume.cpu().numpy(), **arrays)
            print(f"  {variant['name']}: disagreement={disagreement:.9g}; physical edges identical={np.array_equal(codes, baseline_codes)}", flush=True)
        if (model._pooler is not original_pooler or diagnostic.fingerprint(model.state_dict()) != weights_hash
                or diagnostic.fingerprint(vars(norm)) != norm_hash or diagnostic.fingerprint(batch) != batch_hash
                or diagnostic.fingerprint(sample) != sample_hash):
            raise RuntimeError("Model/pooler, weights, normalization or input changed outside scoped intervention")
        cases.append(case)
        diagnostic.write(case_dir / "summary.json", case)
        del batch
    if queue._source_hashes(repo) != sources or any(diagnostic.sha(path) != expected for path, expected in frozen.items()):
        raise RuntimeError("Original source, artifact or candidate helper changed during replay")
    if any(diagnostic.sha(row["path"]) != row["sha256"] for row in rows):
        raise RuntimeError("Training sample changed during replay")
    summary = {"schema_version": 1, "kind": protocol["kind"], "status": "complete",
               "protocol_sha256": diagnostic.sha(protocol_path), "diagnostic_results_sha256": protocol["diagnostic_results_sha256"],
               "claim_scope": "TRAIN-only fixed-checkpoint support intervention verification; neither equivalence repair nor generalization/accuracy improvement evidence",
               "source_sha256": sources, "artifact_sha256": frozen,
               "weights_before_after_sha256": weights_hash, "normalizer_before_after_sha256": norm_hash,
               "pooling_provenance": pooler.provenance(), "model_provenance": model.provenance(),
               "device": str(device), "gpu": torch.cuda.get_device_name(device),
               "torch": str(torch.__version__), "numpy": np.__version__,
               "field_loads": {"train_case_ids": protocol["case_ids"], "val": 0, "test": 0},
               "optimizer_updates": 0, "wall_s": time.time() - started, "thresholds": protocol["thresholds"],
               "cases": cases, "gate": replay_gate(cases, protocol["thresholds"])}
    summary["output_artifact_sha256"] = {str(path.relative_to(output)): diagnostic.sha(path)
        for path in sorted(output.rglob("*")) if path.is_file()}
    diagnostic.write(output / "results.json", summary)
    print(json.dumps({"status": "complete", "gate": summary["gate"], "output": str(output)}, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "run-dir", "manifest", "protocol", "diagnostic-dir", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
