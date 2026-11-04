#!/usr/bin/env python3
"""TRAIN-only frozen-weight gate for geometry-selected evaluation anchors.

The historical nearest-support checkpoint is replayed with its original policy
first. Candidate checks separately test constructed-batch order, proper rigid
rotations of that batch, and raw region reordering followed by preprocessing.
No candidate accuracy improvement or universal mesh invariance is inferred.
"""
import argparse
import copy
import importlib.util
import inspect
from pathlib import Path
import sys
import time

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
PROBE_PATH = HERE.parent / "parent_followup_20261007/batch_order_diagnostic.py"
spec = importlib.util.spec_from_file_location("geometry_reference_probe", PROBE_PATH)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
diagnostic = probe.diagnostic
CASE_IDS = ["1005", "4698", "3967"]
REGIONS = ["surface", "interior", "both"]
PERMUTATIONS = copy.deepcopy(probe.PERMUTATIONS)
ROTATIONS = [
    {"name": "axis_z_90", "matrix": [[0, -1, 0], [1, 0, 0], [0, 0, 1]]},
    {"name": "quaternion_1_2_3_4", "matrix": [[-2/3, 2/15, 11/15], [2/3, -1/3, 2/3], [1/3, 14/15, 2/15]]},
    {"name": "quaternion_2_minus1_3_1", "matrix": [[-1/3, -2/3, 2/3], [-2/15, 11/15, 2/3], [-14/15, 2/15, -1/3]]},
]
THRESHOLDS = {"baseline_jitter": 1e-6, "permutation_prediction_disagreement": 1e-5,
              "rotation_prediction_disagreement": 1e-4, "raw_rebuild_prediction_disagreement": 1e-4}
BASELINE_CHECKS = {"old_capture_vs_plain", "old_checkpoint_replay_vs_saved", "old_saved_error_difference",
                   "candidate_capture_vs_plain", "candidate_identity_repeat_disagreement"}
KINDS = ("batch_permutations", "rotations", "raw_rebuilds")


def validate_protocol(protocol, manifest):
    required = {"schema_version": 1, "kind": "abgatr_geometry_anchor_replay", "case_ids": CASE_IDS,
                "regions": REGIONS, "permutations": PERMUTATIONS, "rotations": ROTATIONS,
                "thresholds": THRESHOLDS, "eval_anchor_policy": "geometry_fps", "raw_rebuild": True,
                "require_exact_physical_anchor_order": True, "require_exact_graph_edges": True}
    if any(protocol.get(key) != expected for key, expected in required.items()):
        raise ValueError("Geometry replay differs from declared cases, transforms, policy or thresholds")
    rows = []
    for case in CASE_IDS:
        matching = [row for row in manifest["rows"] if row["case_id"] == case]
        if len(matching) != 1 or matching[0]["partition"] != "train":
            raise ValueError("Geometry replay may load only the three prescribed training cases")
        rows.append(matching[0])
    for rotation in ROTATIONS:
        matrix = np.asarray(rotation["matrix"], dtype=np.float64)
        if not np.allclose(matrix.T @ matrix, np.eye(3), rtol=0, atol=1e-14) or not np.isclose(np.linalg.det(matrix), 1., atol=1e-14):
            raise ValueError("Declared transform is not a proper rotation")
    return rows


def rotate_batch(batch, matrix):
    """Rotate all Cartesian batch fields; scalar channels and row IDs stay fixed."""
    if batch["abgatr_vectors"].shape[1:] != (3, 3):
        raise ValueError("Replay requires the frozen three-vector boundary feature contract")
    rotation = torch.as_tensor(matrix, dtype=batch["abgatr_pos"].dtype, device=batch["abgatr_pos"].device)
    if rotation.shape != (3, 3):
        raise ValueError("Rotation must be a 3 by 3 matrix")
    result = {key: value.clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
              for key, value in batch.items()}
    for key in ("xyz", "abgatr_pos", "abgatr_vectors", "t_v"):
        result[key] = batch[key] @ rotation.T
    # build_tensors ends in [five boundary scalars, nine vector entries, Re].
    # Other optional scalars may precede these entries and are left unchanged.
    if result["feat"].shape[1] < 18:
        raise ValueError("Frozen boundary feature layout is missing")
    result["feat"][:, :3] = batch["feat"][:, :3] @ rotation.T
    flat_vectors = batch["feat"][:, -10:-1].reshape(-1, 3, 3)
    if not torch.equal(flat_vectors, batch["abgatr_vectors"]):
        raise ValueError("Generic and AB-GATr vector features disagree before rotation")
    result["feat"][:, -10:-1] = (flat_vectors @ rotation.T).reshape(-1, 9)
    return result


def reorder_raw_sample(sample, variant):
    """Permute complete raw rows without modifying physical values or identities."""
    known = {"interior", "wall", "inlet", "outlet", "wall_wss", "eig_interior", "eig_wall",
             "Re", "case", "m", "name", "source_sha256", "parent_id", "group_id", "partition", "ancestry_status"}
    if set(sample) - known:
        raise ValueError("Unmapped raw sample fields require explicit row-alignment handling")
    if variant not in PERMUTATIONS[1:]:
        raise ValueError("Raw rebuild requires a declared nonidentity permutation")
    result, orders = copy.deepcopy(sample), {}
    for stream, region in enumerate(("interior", "wall", "inlet", "outlet")):
        size = len(sample[region])
        order = (np.arange(size - 1, -1, -1, dtype=np.int64) if variant["kind"] == "reverse" else
                 np.random.default_rng(np.random.SeedSequence([variant["seed"], stream])).permutation(size))
        orders[region] = order
        result[region] = sample[region][order].copy()
    result["wall_wss"] = sample["wall_wss"][orders["wall"]].copy()
    for key, region in (("eig_interior", "interior"), ("eig_wall", "wall")):
        if key in sample:
            result[key] = sample[key][orders[region]].copy()
    restored = copy.deepcopy(result)
    for region, order in orders.items():
        restored[region] = result[region][np.argsort(order)]
    restored["wall_wss"] = result["wall_wss"][np.argsort(orders["wall"])]
    for key, region in (("eig_interior", "interior"), ("eig_wall", "wall")):
        if key in sample:
            restored[key] = result[key][np.argsort(orders[region])]
    if diagnostic.fingerprint(restored) != diagnostic.fingerprint(sample):
        raise RuntimeError("Raw rebuilding changed more than row order")
    return result, orders


def expected_trials():
    return {
        "batch_permutations": [{"name": variant["name"], "region": region} for region in REGIONS for variant in PERMUTATIONS[1:]],
        "rotations": [{"name": rotation["name"]} for rotation in ROTATIONS],
        "raw_rebuilds": [{"name": variant["name"]} for variant in PERMUTATIONS[1:]],
    }


def gate(cases, thresholds=THRESHOLDS):
    if thresholds != THRESHOLDS or [case.get("case_id") for case in cases] != CASE_IDS:
        raise ValueError("Gate requires exact prescribed cases and thresholds")
    failures = []
    limits = dict(zip(KINDS, (thresholds["permutation_prediction_disagreement"],
                            thresholds["rotation_prediction_disagreement"], thresholds["raw_rebuild_prediction_disagreement"])))
    expectations = expected_trials()
    for case in cases:
        if "candidate_error" in case:
            failures.append({"case_id": case["case_id"], "scope": "candidate_baseline", "error": case["candidate_error"]})
            continue
        if set(case.get("baseline_checks", {})) != BASELINE_CHECKS:
            raise ValueError("Missing complete baseline replay checks")
        for key, value in case["baseline_checks"].items():
            if not np.isfinite(value) or not 0 <= value <= thresholds["baseline_jitter"]:
                failures.append({"case_id": case["case_id"], "scope": "baseline", "check": key, "value": value})
        for scope in KINDS:
            trials = case.get(scope, [])
            if len(trials) != len(expectations[scope]) or any(any(trial.get(k) != v for k, v in expected.items())
                    for trial, expected in zip(trials, expectations[scope])):
                raise ValueError("Incomplete or reordered transform evidence")
            for trial in trials:
                identity = {"case_id": case["case_id"], "scope": scope, "name": trial["name"]}
                if "error" in trial:
                    failures.append({**identity, "error": trial["error"]})
                    continue
                score = trial["relative_prediction_disagreement"]
                anchors = trial["anchors_vs_baseline"]
                if set(anchors) != {"surface", "volume"}:
                    raise ValueError("Both ordered physical anchor lists must be checked")
                if (not np.isfinite(score) or not 0 <= score <= limits[scope]
                        or trial["graph_vs_baseline"]["physical_edges_changed"]
                        or any(value.get("same_ordered_physical_ids") is not True for value in anchors.values())):
                    failures.append({**identity, "prediction_disagreement": score,
                                     "physical_edges_changed": trial["graph_vs_baseline"]["physical_edges_changed"],
                                     "anchors": anchors})
    return {"passed": not failures, "failures": failures,
            "training_may_proceed": not failures,
            "scope": "Three fixed TRAIN geometries and one historical checkpoint; separate finite order, rotation and raw rebuild probes, not universal invariance"}


def _source_changes(old, new):
    allowed = {"src/abgatr_adapter.py", "src/models.py", "src/abgatr_anchors.py", "configs/abgatr_geometry_fps.yaml"}
    changes = {key: {"before": old.get(key), "after": new.get(key)} for key in sorted(set(old) | set(new)) if old.get(key) != new.get(key)}
    if set(old) - set(new) or not set(changes) <= allowed or "src/abgatr_anchors.py" not in new:
        raise ValueError("Candidate changes exceed the declared evaluation-anchor implementation")
    return changes


def _compare(prediction, graph, arrays, codes, baseline, truth):
    base_prediction, _, base_arrays, base_codes = baseline
    return {"relative_prediction_disagreement": diagnostic.relative_disagreement(prediction, base_prediction),
            "velocity_relative_l2": diagnostic.relative_disagreement(prediction, truth),
            "velocity_error_difference": diagnostic.relative_disagreement(prediction, truth) - diagnostic.relative_disagreement(base_prediction, truth),
            "graph": graph, "graph_vs_baseline": diagnostic.compare_graph(codes, base_codes),
            "anchors_vs_baseline": probe.anchor_changes(arrays, base_arrays)}


def _attempt(model, transformed, orders, baseline, truth, path, *, inverse_rotation=None):
    batch_hash = diagnostic.fingerprint(transformed)
    try:
        prediction, graph, arrays, codes = probe.forward(model, transformed, *orders)
        if inverse_rotation is not None:
            prediction = prediction.astype(np.float64) @ np.asarray(inverse_rotation, dtype=np.float64)
        record = _compare(prediction, graph, arrays, codes, baseline, truth)
        np.savez_compressed(path, velocity=prediction, **arrays)
        record["prediction_file"] = path.name
    except (ValueError, RuntimeError) as exc:
        record = {"error": f"{type(exc).__name__}: {exc}"}
    if diagnostic.fingerprint(transformed) != batch_hash:
        raise RuntimeError("Transform probe mutated its input batch")
    return record


def validate_result_for_training(path, expected_sources, manifest, reference_run=None, manifest_path=None):
    """Reject incomplete/failed evidence; return every bound prerequisite hash."""
    path = Path(path).resolve()
    result = diagnostic.read(path)
    if (result.get("schema_version") != 1 or result.get("kind") != "abgatr_geometry_anchor_replay"
            or result.get("status") != "complete" or result.get("passed") is not True
            or result.get("test_evaluations") != 0 or result.get("optimizer_updates") != 0
            or result.get("field_loads") != {"train_case_ids": CASE_IDS, "val": 0, "test": 0}
            or result.get("source_sha256") != expected_sources):
        raise ValueError("Geometry replay is not complete passing TRAIN-only evidence for this source")
    protocol_path = path.parent / "protocol.json"
    protocol = diagnostic.read(protocol_path)
    validate_protocol(protocol, manifest)
    if diagnostic.sha(protocol_path) != result.get("protocol_sha256"):
        raise ValueError("Replay protocol hash differs")
    if reference_run is not None and protocol.get("reference_run") != str(Path(reference_run).resolve()):
        raise ValueError("Replay reference checkpoint identity differs")
    if manifest_path is not None and protocol.get("manifest_sha256") != diagnostic.sha(manifest_path):
        raise ValueError("Replay manifest hash differs")
    calculated_gate = gate(result.get("cases", []), result.get("thresholds"))
    if calculated_gate != result.get("gate") or not calculated_gate["passed"]:
        raise ValueError("Replay gate is incomplete, altered or failed")
    bindings = result.get("artifact_sha256", {})
    outputs = result.get("output_artifact_sha256", {})
    if not bindings or not outputs or outputs.get("protocol.json") != result["protocol_sha256"]:
        raise ValueError("Replay lacks its frozen input/output artifact inventory")
    helpers = (Path(__file__).resolve(), PROBE_PATH.resolve(), probe.HELPER_PATH.resolve())
    if any(bindings.get(str(helper)) != diagnostic.sha(helper) for helper in helpers):
        raise ValueError("Replay or transitive validator helper changed")
    hashes = {str(path): diagnostic.sha(path), **bindings}
    for relative, value in outputs.items():
        actual = (path.parent / relative).resolve()
        if not actual.is_relative_to(path.parent) or relative == "results.json":
            raise ValueError("Replay output inventory escapes its directory")
        hashes[str(actual)] = value
    for actual, value in hashes.items():
        if diagnostic.sha(actual) != value:
            raise ValueError(f"Replay bound artifact changed: {actual}")
    return hashes


def run(args):
    repo, reference_repo, run_dir, manifest_path, protocol_path, output = (Path(value).resolve() for value in
        (args.repo_root, args.reference_repo, args.run_dir, args.manifest, args.protocol, args.output_dir))
    if repo == reference_repo or output.exists() or output.is_relative_to(run_dir.parent) or run_dir.parent.is_relative_to(output):
        raise ValueError("Use separate scientific checkouts and a new replay output outside historical results")
    sys.path.insert(0, str(repo))
    from scripts import run_parent_queue as queue
    from src.benchmark import load_benchmark
    from src.dataset import Normalizer, build_tensors, load_sample
    from src.models import build_model
    from src.train_gen import _tensor_options, set_seed
    from src.abgatr_anchors import geometry_fps_provenance
    if Path(inspect.getfile(queue)).resolve() != repo / "scripts/run_parent_queue.py":
        raise RuntimeError("Imported scientific source differs from candidate checkout")
    manifest, protocol = load_benchmark(manifest_path), diagnostic.read(protocol_path)
    rows = validate_protocol(protocol, manifest)
    cfg, completed, old_sources, artifacts = probe.verify_completed_run(reference_repo, run_dir, manifest_path, manifest, protocol, queue)
    sources = queue._source_hashes(repo)
    changes = _source_changes(old_sources, sources)
    if protocol.get("candidate_source_sha256") is not None and protocol["candidate_source_sha256"] != sources:
        raise ValueError("Candidate source differs from frozen protocol inventory")
    if not output.is_relative_to(repo):
        raise ValueError("Replay artifacts must reside in the isolated candidate checkout")
    for root, inventory in ((repo, sources), (reference_repo, old_sources)):
        artifacts.update({str(root / name): value for name, value in inventory.items()})
    for helper in (protocol_path, manifest_path, Path(__file__).resolve(), PROBE_PATH.resolve(), probe.HELPER_PATH.resolve()):
        artifacts[str(helper)] = diagnostic.sha(helper)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("The frozen geometry replay requires CUDA inference")
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    if (checkpoint["cfg"] != cfg or checkpoint["it"] != completed["iter"]
            or checkpoint["selection_score"] != completed["selection_score"]):
        raise ValueError("Historical checkpoint metadata differs from completed reference")
    norm = Normalizer()
    for key, value in checkpoint["norm"].items():
        setattr(norm, key, np.asarray(value, dtype=checkpoint["norm_dtypes"].get(key)) if isinstance(value, list) else value)
    norm_hash = diagnostic.fingerprint(vars(norm))
    metadata = diagnostic.read(run_dir / "run_metadata.json")
    saved_cases = diagnostic.read(run_dir / "per_case_metrics.json")["train"]
    candidate_cfg = copy.deepcopy(cfg)
    candidate_cfg["model"]["eval_anchor_policy"] = "geometry_fps"
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_bytes(protocol_path.read_bytes())
    started, cases, reference_model, candidate_model = time.time(), [], None, None
    for row in rows:
        print(f"TRAIN case {row['case_id']}: geometry evaluation-anchor replay", flush=True)
        sample = load_sample(row["path"], with_eig=cfg["model"].get("use_eig", False), expected_sha256=row["sha256"])
        sample_hash = diagnostic.fingerprint(sample)
        batch = build_tensors(sample, norm, device=device, **_tensor_options(cfg))
        batch_hash = diagnostic.fingerprint(batch)
        if reference_model is None:
            set_seed(cfg["seed"])
            reference_model = build_model(cfg, batch["feat"].shape[1]).to(device).eval()
            candidate_model = build_model(candidate_cfg, batch["feat"].shape[1]).to(device).eval()
            for model in (reference_model, candidate_model):
                model.load_state_dict(checkpoint["model"], strict=True)
            if reference_model.provenance() != metadata["model_provenance"]:
                raise ValueError("Historical model/dependency provenance changed")
            expected_provenance = {**metadata["model_provenance"],
                "evaluation_anchors": "deterministic geometry-only farthest-point sampling",
                "eval_anchor_policy": "geometry_fps", "evaluation_anchor_policy": geometry_fps_provenance()}
            if candidate_model.provenance() != expected_provenance:
                raise ValueError("Candidate provenance changes more than evaluation anchor selection")
            weights_hash = diagnostic.fingerprint(reference_model.state_dict())
            if diagnostic.fingerprint(candidate_model.state_dict()) != weights_hash:
                raise ValueError("Candidate weights differ from historical checkpoint")
        ni, nw = int(batch["interior_mask"].sum()), int(batch["wall_mask"].sum())
        identity = probe.permutations(ni, nw, PERMUTATIONS[0], "both", batch["feat"].device)
        truth = sample["interior"][:, 4:7]
        old = probe.forward(reference_model, batch, *identity)
        old_plain = probe.forward(reference_model, batch, *identity, capture=False)
        matching = [case for case in saved_cases if str(case["case"]) == row["case_id"]]
        if len(matching) != 1 or matching[0]["source_sha256"] != row["sha256"]:
            raise ValueError("Historical saved training prediction identity differs")
        saved_path = (run_dir / matching[0]["prediction_file"]).resolve()
        if not saved_path.is_relative_to(run_dir / "predictions/train"):
            raise ValueError("Replay may only load saved training predictions")
        with np.load(saved_path, allow_pickle=False) as saved:
            if (str(saved["name"]) != sample["name"] or not np.array_equal(saved["interior_xyz"], sample["interior"][:, :3])
                    or not np.allclose(saved["true_velocity"], truth, rtol=1e-6, atol=1e-8)):
                raise ValueError("Historical prediction physical queries or targets differ")
            saved_velocity = saved["velocity"].copy()
        case = {"case_id": row["case_id"], "parent_id": row["parent_id"], "source_sha256": row["sha256"],
                "sample_sha256": sample_hash, "batch_sha256": batch_hash,
                "baseline_checks": {"old_capture_vs_plain": diagnostic.relative_disagreement(old[0], old_plain),
                    "old_checkpoint_replay_vs_saved": diagnostic.relative_disagreement(old[0], saved_velocity),
                    "old_saved_error_difference": abs(diagnostic.relative_disagreement(old[0], truth) - matching[0]["vel"])},
                **{scope: [] for scope in KINDS}}
        if any(value > THRESHOLDS["baseline_jitter"] for value in case["baseline_checks"].values()):
            raise RuntimeError("Historical checkpoint replay does not reproduce frozen predictions")
        case_dir = output / row["case_id"]
        case_dir.mkdir()
        np.savez_compressed(case_dir / "historical_baseline.npz", velocity=old[0], true_velocity=truth, **old[2])
        try:
            baseline = probe.forward(candidate_model, batch, *identity)
            plain = probe.forward(candidate_model, batch, *identity, capture=False)
            repeat = probe.forward(candidate_model, batch, *identity)
            if not np.array_equal(baseline[3], repeat[3]) or any(not value["same_ordered_physical_ids"]
                    for value in probe.anchor_changes(baseline[2], repeat[2]).values()):
                raise RuntimeError("Candidate baseline repeat changed physical anchors or graph")
        except (ValueError, RuntimeError) as exc:
            case["candidate_error"] = f"{type(exc).__name__}: {exc}"
        else:
            case["baseline_checks"].update(candidate_capture_vs_plain=diagnostic.relative_disagreement(baseline[0], plain),
                candidate_identity_repeat_disagreement=diagnostic.relative_disagreement(repeat[0], baseline[0]))
            case["candidate_vs_historical"] = _compare(*baseline, old, truth)
            case["candidate_baseline"] = {"graph": baseline[1], "velocity_relative_l2": diagnostic.relative_disagreement(baseline[0], truth)}
            np.savez_compressed(case_dir / "candidate_baseline.npz", velocity=baseline[0], true_velocity=truth, **baseline[2])
            for region in REGIONS:
                for variant in PERMUTATIONS[1:]:
                    orders = probe.permutations(ni, nw, variant, region, batch["feat"].device)
                    changed = probe.reorder_batch(batch, *orders)
                    restored = probe.reorder_batch(changed, *(torch.argsort(index) for index in orders))
                    if diagnostic.fingerprint(restored) != batch_hash:
                        raise RuntimeError("Constructed-batch permutation changed physical inputs")
                    record = _attempt(candidate_model, changed, orders, baseline, truth, case_dir / f"batch_{region}_{variant['name']}.npz")
                    case["batch_permutations"].append({"name": variant["name"], "region": region, **record})
            for rotation in ROTATIONS:
                changed = rotate_batch(batch, rotation["matrix"])
                record = _attempt(candidate_model, changed, identity, baseline, truth, case_dir / f"rotation_{rotation['name']}.npz",
                                  inverse_rotation=rotation["matrix"])
                case["rotations"].append({"name": rotation["name"], **record})
            for variant in PERMUTATIONS[1:]:
                raw, raw_orders = reorder_raw_sample(sample, variant)
                raw_hash = diagnostic.fingerprint(raw)
                rebuilt = build_tensors(raw, norm, device=device, **_tensor_options(cfg))
                if diagnostic.fingerprint(raw) != raw_hash:
                    raise RuntimeError("Raw preprocessing mutated its physical sample")
                orders = tuple(torch.as_tensor(raw_orders[region], device=batch["feat"].device) for region in ("interior", "wall"))
                record = _attempt(candidate_model, rebuilt, orders, baseline, truth, case_dir / f"raw_{variant['name']}.npz")
                aligned = probe.reorder_batch(rebuilt, *(torch.argsort(index) for index in orders))
                record["rebuilt_input_max_absolute_changes"] = {key: float((aligned[key] - batch[key]).abs().max())
                    for key in ("abgatr_pos", "abgatr_scalars", "abgatr_vectors", "feat")}
                case["raw_rebuilds"].append({"name": variant["name"], **record})
        if (diagnostic.fingerprint(reference_model.state_dict()) != weights_hash
                or diagnostic.fingerprint(candidate_model.state_dict()) != weights_hash
                or diagnostic.fingerprint(vars(norm)) != norm_hash
                or diagnostic.fingerprint(sample) != sample_hash or diagnostic.fingerprint(batch) != batch_hash):
            raise RuntimeError("Weights, normalization or original physical inputs changed")
        diagnostic.write(case_dir / "summary.json", case)
        cases.append(case)
        print(f"  case complete; candidate baseline error={case.get('candidate_error')}; probes={sum(len(case[k]) for k in KINDS)}", flush=True)
    if (queue._source_hashes(repo) != sources or queue._source_hashes(reference_repo) != old_sources
            or any(diagnostic.sha(path) != expected for path, expected in artifacts.items())
            or any(diagnostic.sha(row["path"]) != row["sha256"] for row in rows)):
        raise RuntimeError("Frozen input, helper, scientific source or reference result changed during replay")
    decision = gate(cases)
    summary = {"schema_version": 1, "kind": protocol["kind"], "status": "complete", "passed": decision["passed"],
               "gate": decision, "protocol_sha256": diagnostic.sha(protocol_path), "source_sha256": sources,
               "reference_source_sha256": old_sources, "source_changes": changes, "artifact_sha256": artifacts,
               "reference_run": str(run_dir), "candidate_config": candidate_cfg, "model_provenance": candidate_model.provenance(),
               "weights_before_after_sha256": weights_hash, "normalizer_before_after_sha256": norm_hash,
               "field_loads": {"train_case_ids": CASE_IDS, "val": 0, "test": 0}, "test_evaluations": 0,
               "optimizer_updates": 0, "device": str(device), "gpu": torch.cuda.get_device_name(device),
               "torch": str(torch.__version__), "numpy": np.__version__, "wall_s": time.time() - started,
               "thresholds": THRESHOLDS, "cases": cases,
               "claim_scope": "Frozen TRAIN-only implementation gate; candidate versus historical error changes are descriptive, not new-parent accuracy or novelty evidence"}
    summary["output_artifact_sha256"] = {str(path.relative_to(output)): diagnostic.sha(path)
        for path in sorted(output.rglob("*")) if path.is_file()}
    diagnostic.write(output / "results.json", summary)
    print(f"Geometry replay passed={summary['passed']}; failures={len(decision['failures'])}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "reference-repo", "run-dir", "manifest", "protocol", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    return 0 if run(parser.parse_args(argv))["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
