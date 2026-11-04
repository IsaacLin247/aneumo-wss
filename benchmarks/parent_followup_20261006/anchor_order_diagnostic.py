#!/usr/bin/env python3
"""Frozen-weight, TRAIN-only CUDA sensitivity test of existing AB-GATr anchors.

No fitting, optimizer, source edits, or held-out solution-field loading occurs.
Only the order of the SAME surface anchor IDs changes. The actual adapter and
upstream CUDA pooler execute; graph edges are captured after the upstream call.
"""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def fingerprint(value):
    """Stable exact fingerprint, including tensor dtype/shape and container keys."""
    digest = hashlib.sha256()

    def update(item):
        if isinstance(item, torch.Tensor):
            array = item.detach().cpu().contiguous().numpy()
            update(array)
        elif isinstance(item, np.ndarray):
            digest.update(str(item.dtype).encode())
            digest.update(str(item.shape).encode())
            digest.update(np.ascontiguousarray(item).tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                update(key)
                update(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(type(item).__name__.encode())
            for child in item:
                update(child)
        else:
            digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode())
        digest.update(b"\x00")

    update(value)
    return digest.hexdigest()


def validate_protocol(protocol, manifest):
    if protocol.get("schema_version") != 1 or protocol.get("kind") != "abgatr_anchor_order_diagnostic":
        raise ValueError("Unsupported diagnostic protocol")
    ids = protocol.get("case_ids")
    if (not isinstance(ids, list) or not ids or len(ids) > 12
            or any(not isinstance(case, str) for case in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Provide 1 to 12 unique explicit training case_ids")
    selected = []
    for case in ids:
        rows = [row for row in manifest["rows"] if row["case_id"] == case]
        if len(rows) != 1 or rows[0]["partition"] != "train":
            raise ValueError(f"Diagnostic case {case} is not one unique training sample")
        selected.append(rows[0])
    variants = protocol.get("permutations", [])
    if (len(variants) != 5 or variants[:2] != [
            {"name": "identity_repeat", "kind": "identity"},
            {"name": "reverse", "kind": "reverse"}]
            or len({item.get("name") for item in variants}) != 5):
        raise ValueError("Require identity_repeat, reverse, and three named seeded shuffles")
    seeds = []
    for item in variants[2:]:
        if (set(item) != {"name", "kind", "seed"} or item["kind"] != "shuffle"
                or type(item["seed"]) is not int or not 0 <= item["seed"] < 2**32
                or not isinstance(item["name"], str) or item["name"] == "baseline"
                or not item["name"].replace("_", "").isalnum()):
            raise ValueError("Invalid seeded permutation")
        seeds.append(item["seed"])
    if len(set(seeds)) != 3:
        raise ValueError("Shuffle seeds must be distinct")
    thresholds = protocol.get("thresholds", {})
    names = {"relative_prediction_disagreement", "absolute_velocity_error_difference", "baseline_jitter"}
    if set(thresholds) != names or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                                       for v in thresholds.values()):
        raise ValueError("Supply all positive finite gate thresholds")
    if thresholds["baseline_jitter"] >= min(thresholds[name] for name in names - {"baseline_jitter"}):
        raise ValueError("Baseline jitter must be lower than material sensitivity thresholds")
    return selected


def permuted_indices(indices, variant):
    if variant["kind"] == "identity":
        return indices.clone()
    if variant["kind"] == "reverse":
        return indices.flip(0)
    if variant["kind"] == "shuffle":
        order = np.random.default_rng(variant["seed"]).permutation(len(indices))
        return indices[torch.as_tensor(order, device=indices.device)]
    raise ValueError("Unknown permutation")


@contextmanager
def anchor_override(model, batch, volume, surface):
    """Intercept the two existing _anchors calls; retain the entire forward path."""
    calls = []
    expected = [(int(batch["interior_mask"].sum()), model.volume_anchors, volume),
                (int(batch["wall_mask"].sum()), model.surface_anchors, surface)]

    def anchors(size, count, device):
        if len(calls) >= 2:
            raise RuntimeError("Unexpected extra anchor call")
        want_size, want_count, value = expected[len(calls)]
        if (size, count) != (want_size, want_count) or value.device != torch.device(device):
            raise RuntimeError("Adapter anchor call order/signature changed")
        if (value.dtype != torch.long or value.shape != (min(size, count),)
                or value.unique().numel() != len(value) or int(value.min()) < 0 or int(value.max()) >= size):
            raise ValueError("Invalid anchor indices")
        calls.append(value.detach().clone())
        return value

    with patch.object(model, "_anchors", anchors):
        yield calls
    if len(calls) != 2:
        raise RuntimeError("Adapter did not execute exactly the two expected anchor calls")


def capture_graph(data, cap):
    surface = data["surface"]
    raw = [surface[key].detach().cpu().numpy() for key in
           ("anchors_index", "scale0_pool_source", "scale0_pool_target")]
    if any(array.dtype.kind not in "iu" for array in raw) or not torch.isfinite(surface["pos"]).all():
        raise ValueError("Pool indices must be integral and positions finite")
    anchors, source, target_slot = [array.astype(np.int64) for array in raw]
    n_surface = len(surface["pos"])
    if (anchors.ndim != 1 or not len(anchors) or anchors.min() < 0 or anchors.max() >= n_surface
            or source.ndim != 1 or target_slot.shape != source.shape or not len(source)
            or source.min() < 0 or source.max() >= n_surface
            or target_slot.min() < 0 or target_slot.max() >= len(anchors)
            or len(np.unique(anchors)) != len(anchors)):
        raise ValueError("Malformed captured CUDA pool graph")
    physical_target = anchors[target_slot]
    codes = np.sort(source * n_surface + physical_target)
    if len(np.unique(codes)) != len(codes):
        raise ValueError("Duplicate physical pool edges")
    outgoing = np.bincount(source, minlength=n_surface)
    incoming = np.bincount(target_slot, minlength=len(anchors))
    if int(outgoing.max()) > cap:
        raise ValueError("Pool graph exceeds pinned radius neighbor cap")
    summary = {"edge_count": len(source), "surface_count": n_surface,
               "surface_anchor_count": len(anchors), "neighbor_cap_per_surface_point": cap,
               "surface_points_at_cap": int((outgoing == cap).sum()),
               "surface_points_without_edges": int((outgoing == 0).sum()),
               "dead_anchors": int((incoming == 0).sum()),
               "incoming_min": int(incoming.min()), "incoming_median": float(np.median(incoming)),
               "incoming_max": int(incoming.max()),
               "physical_edge_sha256": fingerprint(codes),
               "anchor_set_sha256": fingerprint(np.sort(anchors)),
               "anchor_order_sha256": fingerprint(anchors),
               "cap_note": "At-cap counts do not prove truncation; captured graph only, no uncapped emulation."}
    arrays = {"surface_anchor_ids": anchors, "edge_source_wall_ids": source,
              "edge_target_anchor_wall_ids": physical_target,
              "incoming_counts_by_anchor_slot": incoming,
              "outgoing_counts_by_wall_id": outgoing}
    return summary, arrays, codes


class PoolCapture:
    def __init__(self, original, cap):
        self.original, self.cap, self.records = original, cap, []

    def __call__(self, data):
        result = self.original(data)
        self.records.append(capture_graph(result, self.cap))
        return result


def relative_disagreement(value, reference):
    value, reference = np.asarray(value, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    denominator = float(np.linalg.norm(reference))
    if denominator <= 1e-12 or not np.isfinite(value).all() or not np.isfinite(reference).all():
        raise ValueError("Cannot interpret relative discrepancy for nonfinite or zero reference")
    return float(np.linalg.norm(value - reference) / denominator)


def compare_graph(codes, baseline):
    intersection = int(np.intersect1d(codes, baseline, assume_unique=True).size)
    union = len(codes) + len(baseline) - intersection
    return {"edge_jaccard": intersection / union if union else 1.0,
            "fraction_baseline_edges_lost": 1 - intersection / len(baseline),
            "physical_edges_changed": not np.array_equal(codes, baseline)}


def sensitivity_gate(cases, thresholds):
    failures, material = [], []
    for case in cases:
        for label, score in case["baseline_checks"].items():
            if score > thresholds["baseline_jitter"]:
                failures.append({"case_id": case["case_id"], "check": label, "value": score})
        for run in case["permutations"]:
            if run["name"] == "identity_repeat":
                continue
            if (run["relative_prediction_disagreement"] >= thresholds["relative_prediction_disagreement"]
                    or abs(run["velocity_error_difference"]) >= thresholds["absolute_velocity_error_difference"]):
                material.append({"case_id": case["case_id"], "permutation": run["name"]})
    return {"status": "inconclusive_baseline_jitter" if failures else
                      ("material_sensitivity" if material else "no_material_sensitivity_detected"),
            "baseline_failures": failures, "material_cases_and_permutations": material,
            "normalization_experiment_may_proceed": not failures and not material,
            "scope": "These explicit training geometries and frozen weights only; no population/generalization claim."}


def run(args):
    repo = Path(args.repo_root).resolve()
    run_dir, manifest_path, protocol_path = (Path(x).resolve() for x in (args.run_dir, args.manifest, args.protocol))
    output = Path(args.output_dir).resolve()
    if output.exists() or output == run_dir or output.is_relative_to(run_dir) or run_dir.is_relative_to(output):
        raise FileExistsError("Output must be a new directory outside the completed run")
    sys.path.insert(0, str(repo))
    from scripts import run_parent_queue as queue
    from scripts.analyze_parent_queue import _spatial_one
    from src.benchmark import load_benchmark
    from src.dataset import Normalizer, build_tensors, load_sample
    from src.models import build_model, forward_model
    from src.train_gen import _tensor_options, set_seed

    if Path(inspect.getfile(queue)).resolve() != repo / "scripts/run_parent_queue.py":
        raise RuntimeError("Imported source differs from requested repository")
    protocol = read(protocol_path)
    if protocol.get("manifest_sha256") != sha(manifest_path) or protocol.get("checkpoint_sha256") != sha(run_dir / "best.pt"):
        raise ValueError("Protocol manifest/checkpoint hash mismatch")
    if protocol.get("reference_run") is not None and Path(protocol["reference_run"]).resolve() != run_dir:
        raise ValueError("Run differs from the protocol's frozen reference")
    # load_benchmark verifies metadata/NPZ identity/hash for all rows, but never
    # reads solution arrays. Only the explicit TRAIN rows below reach load_sample.
    manifest = load_benchmark(manifest_path)
    rows = validate_protocol(protocol, manifest)
    cfg, metadata = read(run_dir / "config.json"), read(run_dir / "run_metadata.json")
    if (cfg["model"].get("kind") != "abgatr" or cfg["model"].get("pooling_mode") != "message_passing"
            or cfg["train"].get("targets") != "velocity"):
        raise ValueError("Require a completed velocity-only message-passing AB-GATr run")
    sources = queue._source_hashes(repo)
    job = {"stage": "confirm", "manifest": str(manifest_path), "iters": cfg["train"]["iters"]}
    result, _ = queue._check_result(run_dir, job, cfg, manifest, sources)
    artifacts = {str(path): sha(path) for path in [manifest_path, protocol_path, Path(__file__).resolve(),
        *[run_dir / name for name in ("best.pt", "last.pt", "config.json", "run_metadata.json",
          "result.json", "source_provenance.json", "loaded_manifest.json", "loaded_samples.json", "per_case_metrics.json")]]}
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The declared diagnostic requires actual CUDA inference")
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if (checkpoint["cfg"] != cfg or checkpoint["it"] != result["iter"]
            or checkpoint["selection_score"] != result["selection_score"]
            or checkpoint["selection_metric"] != "vel" or checkpoint["selection_aggregation"] != "group_macro"):
        raise ValueError("Checkpoint metadata differs from completed result")
    norm = Normalizer()
    for key, value in checkpoint["norm"].items():
        setattr(norm, key, np.asarray(value, dtype=checkpoint["norm_dtypes"].get(key)) if isinstance(value, list) else value)
    original_norm = fingerprint(vars(norm))
    tensor_options = _tensor_options(cfg)
    model = None
    cases = []
    saved_cases = read(run_dir / "per_case_metrics.json")["train"]
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", protocol)
    started = time.time()
    for row in rows:
        print(f"TRAIN case {row['case_id']}: loading fixed full evaluation cloud", flush=True)
        sample = load_sample(row["path"], with_eig=cfg["model"].get("use_eig", False), expected_sha256=row["sha256"])
        sample_before = fingerprint(sample)
        batch = build_tensors(sample, norm, device=device, **tensor_options)
        batch_before = fingerprint(batch)
        if model is None:
            set_seed(cfg["seed"])
            model = build_model(cfg, batch["feat"].shape[1]).to(device).eval()
            model.load_state_dict(checkpoint["model"], strict=True)
            if model.provenance() != metadata["model_provenance"]:
                raise ValueError("Pinned model/dependency provenance differs from training")
            before_weights = fingerprint(model.state_dict())
            pool_module = inspect.getmodule(type(model._pooler))
            radius = getattr(pool_module, "radius")
            cap = inspect.signature(radius).parameters["max_num_neighbors"].default
            if type(cap) is not int or cap != 32:
                raise ValueError("Unexpected pinned radius neighbor cap")
            upstream_files = {str(Path(inspect.getfile(module)).resolve()): sha(inspect.getfile(module))
                for module in (pool_module, inspect.getmodule(type(model.upstream)))}
            artifacts.update(upstream_files)
        volume = model._anchors(int(batch["interior_mask"].sum()), model.volume_anchors, device)
        surface = model._anchors(int(batch["wall_mask"].sum()), model.surface_anchors, device)
        truth = sample["interior"][:, 4:7]
        mask = batch["interior_mask"]

        def forward(variant=None):
            capture = PoolCapture(model._pooler, cap)
            with torch.no_grad(), patch.object(model, "_pooler", capture):
                if variant is None:
                    prediction = forward_model(model, batch)
                else:
                    ordered = permuted_indices(surface, variant)
                    if not torch.equal(ordered.sort().values, surface.sort().values):
                        raise RuntimeError("Surface anchor set changed")
                    with anchor_override(model, batch, volume, ordered):
                        prediction = forward_model(model, batch)
            if len(capture.records) != 1 or prediction.shape != (len(batch["feat"]), 5):
                raise RuntimeError("Expected exactly one captured pool call and full model output")
            velocity = prediction[mask, :3].float().cpu().numpy() * batch["scales"][0]
            if fingerprint(batch) != batch_before or fingerprint(sample) != sample_before:
                raise RuntimeError("Input tensors or sample mutated during diagnostic")
            graph, arrays, codes = capture.records[0]
            return velocity, graph, arrays, codes

        # No anchor override here: graph-capture wrapper delegates without changing data.
        baseline, baseline_graph, base_arrays, baseline_codes = forward()
        if not np.array_equal(base_arrays["surface_anchor_ids"], surface.cpu().numpy()):
            raise RuntimeError("Captured baseline anchors differ from the unmodified evaluation policy")
        # A fully unpatched forward establishes wrapper parity independently.
        with torch.no_grad():
            plain = forward_model(model, batch)[mask, :3].float().cpu().numpy() * batch["scales"][0]
        baseline_error = relative_disagreement(baseline, truth)
        saved = [case for case in saved_cases if str(case["case"]) == row["case_id"]]
        if len(saved) != 1 or saved[0]["source_sha256"] != row["sha256"]:
            raise ValueError("Missing/ambiguous saved training case")
        saved_path = (run_dir / saved[0]["prediction_file"]).resolve()
        if not saved_path.is_relative_to(run_dir / "predictions/train"):
            raise ValueError("Saved prediction is outside training artifacts")
        artifacts[str(saved_path)] = sha(saved_path)
        with np.load(saved_path, allow_pickle=False) as payload:
            if (str(payload["name"]) != sample["name"]
                    or not np.array_equal(payload["interior_xyz"], sample["interior"][:, :3])
                    or not np.allclose(payload["true_velocity"], truth, rtol=1e-6, atol=1e-8)):
                raise ValueError("Saved training prediction identities or truth differ")
            saved_prediction = payload["velocity"].copy()
        baseline_checks = {"capture_vs_unpatched": relative_disagreement(baseline, plain),
                           "checkpoint_replay_vs_saved": relative_disagreement(baseline, saved_prediction),
                           "absolute_saved_error_difference": abs(baseline_error - saved[0]["vel"])}
        case = {"case_id": row["case_id"], "parent_id": row["parent_id"], "source_sha256": row["sha256"],
                "batch_sha256": batch_before, "sample_sha256": sample_before,
                "baseline": {"velocity_relative_l2": baseline_error, "spatial": _spatial_one(baseline, truth),
                             "graph": baseline_graph}, "baseline_checks": baseline_checks, "permutations": []}
        case_dir = output / row["case_id"]
        case_dir.mkdir()
        np.savez_compressed(case_dir / "baseline.npz", velocity=baseline, true_velocity=truth,
                            volume_anchor_ids=volume.cpu().numpy(), **base_arrays)
        for variant in protocol["permutations"]:
            prediction, graph, arrays, codes = forward(variant)
            error = relative_disagreement(prediction, truth)
            disagreement = relative_disagreement(prediction, baseline)
            if variant["name"] == "identity_repeat":
                baseline_checks["identity_repeat_disagreement"] = disagreement
                baseline_checks["identity_repeat_error_difference"] = abs(error - baseline_error)
                if not np.array_equal(codes, baseline_codes):
                    raise RuntimeError("Identical anchors produced a different CUDA pool graph")
            record = {**variant, "relative_prediction_disagreement": disagreement,
                      "velocity_relative_l2": error, "velocity_error_difference": error - baseline_error,
                      "spatial": _spatial_one(prediction, truth), "graph": graph,
                      "graph_vs_baseline": compare_graph(codes, baseline_codes)}
            case["permutations"].append(record)
            np.savez_compressed(case_dir / f"{variant['name']}.npz", velocity=prediction,
                                volume_anchor_ids=volume.cpu().numpy(), **arrays)
            print(f"  {variant['name']}: prediction disagreement={disagreement:.6f}; velocity error={error:.6f}", flush=True)
        if (fingerprint(model.state_dict()) != before_weights or fingerprint(vars(norm)) != original_norm
                or fingerprint(batch) != batch_before or fingerprint(sample) != sample_before):
            raise RuntimeError("Weights, frozen normalization or inputs mutated")
        cases.append(case)
        write(case_dir / "summary.json", case)
        del batch
    if queue._source_hashes(repo) != sources or any(sha(path) != expected for path, expected in artifacts.items()):
        raise RuntimeError("Frozen source or artifact changed during diagnostic")
    if any(sha(row["path"]) != row["sha256"] for row in rows):
        raise RuntimeError("Training sample changed during diagnostic")
    summary = {"schema_version": 1, "status": "complete", "kind": protocol["kind"],
               "scope": "Frozen-weight TRAIN-only diagnostic, full evaluation inputs; surface anchor order only",
               "protocol_sha256": sha(protocol_path), "device": str(device),
               "gpu": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
               "numpy": np.__version__, "model_provenance": model.provenance(),
               "source_sha256": sources, "upstream_source_sha256": upstream_files,
               "artifact_sha256": artifacts, "weights_before_after_sha256": before_weights,
               "normalizer_before_after_sha256": original_norm,
               "field_loads": {"train_case_ids": [row["case_id"] for row in rows], "val": 0, "test": 0},
               "optimizer_updates": 0, "wall_s": time.time() - started,
               "thresholds": protocol["thresholds"], "cases": cases,
               "gate": sensitivity_gate(cases, protocol["thresholds"])}
    summary["output_artifact_sha256"] = {str(path.relative_to(output)): sha(path)
        for path in sorted(output.rglob("*")) if path.is_file()}
    write(output / "results.json", summary)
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
