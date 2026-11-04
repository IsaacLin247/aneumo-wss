"""Summarize every frozen arm and isolate context sensitivity at final weights.

Only historical training samples enter the mechanism check. No new-parent final
test data are loaded. Run after the entire queue completes, in the frozen checkout.
"""
import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_context_queue import ARMS, _check_result, _source_hashes, _validate_protocol
from src.dataset import Normalizer, relative_l2, load_sample
from src.geometry_cache import GeometryFeatureCache
from src.models import build_model, forward_model
from src.train_gen import prepare_training_batch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _training_samples(manifest):
    """Verify frozen bytes, but parse solution arrays only for training queries."""
    if (manifest.get("selected_condition") != "0.001" or manifest.get("n_test_samples") != 0
            or manifest.get("ready_for_parent_exclusive") is not False):
        raise ValueError("Mechanism analysis requires the frozen validation-only pilot")
    for field, hash_field in (("source_split_path", "source_split_sha256"),
                              ("parent_map_path", "parent_map_sha256")):
        if field in manifest and digest(Path(manifest[field])) != manifest[hash_field]:
            raise ValueError(f"Frozen pilot provenance changed: {field}")
    for row in manifest["rows"]:
        if digest(Path(row["path"])) != row["sha256"]:
            raise ValueError("Frozen dataset bytes changed before mechanism analysis")
    selected = [row for row in manifest["rows"]
                if row["partition"] == "train" and row["condition"] == "0.001"]
    if (len(selected) != 16 or {row["case_id"] for row in selected} != {str(i) for i in range(1, 17)}
            or any(row["partition"] not in ("train", "val") for row in manifest["rows"])):
        raise ValueError("Mechanism queries must be exactly historical training cases 1-16")
    samples = []
    for row in selected:
        sample = load_sample(row["path"], expected_sha256=row["sha256"])
        if str(sample["case"]) != row["case_id"]:
            raise ValueError("Parsed training case differs from frozen manifest")
        samples.append(sample)
    return samples


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queue-root", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    root, output = Path(args.queue_root).resolve(), Path(args.output_dir).resolve()
    status = json.loads((root / "status.json").read_text())
    if status["status"] != "complete" or len(status["jobs"]) != 15:
        raise ValueError("All 15 preregistered jobs must complete before analysis")
    expected_jobs = [(seed, arm[0], f"seed{seed}_{arm[0]}")
                     for seed in (1234, 2345, 3456) for arm in ARMS]
    if ([(job["seed"], job["arm"], job["name"]) for job in status["jobs"]] != expected_jobs
            or any(job.get("status") != "complete" for job in status["jobs"])
            or status.get("independent_test") is not False):
        raise ValueError("Queue does not contain the exact completed preregistered arms and seeds")
    frozen = json.loads((root / "frozen_sources.json").read_text())
    if _source_hashes(ROOT) != frozen:
        raise ValueError("Frozen analysis source/config inventory changed")
    protocol_path = root / "protocol.json"
    if digest(protocol_path) != status["protocol_sha256"]:
        raise ValueError("Frozen analysis protocol hash mismatch")
    _validate_protocol(json.loads(protocol_path.read_text()))
    manifest = json.loads((root / "frozen_pilot_manifest.json").read_text())
    configs = json.loads((root / "frozen_job_configs.json").read_text())
    validated = {}
    sampling_by_seed = {}
    for job in status["jobs"]:
        result, sampling = _check_result(root / job["name"], job, configs[job["name"]], manifest, frozen)
        if (job.get("sampling_sha256") != sampling
                or sampling_by_seed.setdefault(job["seed"], sampling) != sampling):
            raise ValueError("Frozen queue supervision sequences disagree")
        validated[job["name"]] = result
    samples = _training_samples(manifest)
    if output.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Analysis output must be outside the frozen dataset inventory")
    output.mkdir(parents=True, exist_ok=False)
    summary = {"claim_scope": status["claim_scope"], "metric": "mean case relative velocity L2",
               "mechanism_cohort": "All 16 historical training geometries; fixed final weights; 4096 identical queries per geometry across input/center choices",
               "query_seed": 9151, "query_seed_rule": "9151 + integer historical case ID",
               "queries_per_case": "min(4096, original interior count)",
               "contrast_sign": "negative error contrasts favor the named change",
               "protocol_sha256": status["protocol_sha256"],
               "test_evaluations": 0, "jobs": [], "paired_contrasts": []}
    cache = GeometryFeatureCache()
    for job in status["jobs"]:
        run = root / job["name"]
        result = validated[job["name"]]
        metadata = json.loads((run / "run_metadata.json").read_text())
        checkpoint_path = run / "last.pt"
        checkpoint_bytes = checkpoint_path.read_bytes()
        if hashlib.sha256(checkpoint_bytes).hexdigest() != metadata["checkpoint_sha256"]["last.pt"]:
            raise ValueError("Final checkpoint hash mismatch")
        ckpt = torch.load(io.BytesIO(checkpoint_bytes), map_location=args.device, weights_only=True)
        del checkpoint_bytes
        if ckpt["it"] != 2000:
            raise ValueError("Mechanism analysis requires final trained weights")
        if ckpt["cfg"] != json.loads((run / "config.json").read_text()):
            raise ValueError("Final checkpoint configuration differs from frozen run")
        cfg = copy.deepcopy(ckpt["cfg"])
        norm = Normalizer()
        for key, value in ckpt["norm"].items():
            setattr(norm, key, np.asarray(value, dtype=ckpt["norm_dtypes"].get(key))
                    if isinstance(value, list) else value)
        cfg["train"]["geometry_cache"] = True
        cfg["augment"]["n_sensors"] = 4096
        first, _ = prepare_training_batch(samples[0], norm, cfg,
                                           np.random.default_rng(9151 + int(samples[0]["case"])),
                                           device=args.device, geometry_cache=cache)
        model = build_model(cfg, first["feat"].shape[1]).to(args.device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        del first, ckpt
        records = []
        for sample in samples:
            predictions, record = {}, {"sample": sample["name"]}
            reference_indices = None
            for context in ("sampled", "full"):
                for center in ("sampled", "fixed"):
                    cfg["train"].update(input_context=context, centroid_mode=center)
                    batch, indices = prepare_training_batch(
                        sample, norm, cfg, np.random.default_rng(9151 + int(sample["case"])),
                        device=args.device, geometry_cache=cache)
                    if reference_indices is None:
                        reference_indices = indices.copy()
                        record["n_queries"] = len(indices)
                        record["ordered_query_sha256"] = hashlib.sha256(
                            np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
                    elif not np.array_equal(reference_indices, indices):
                        raise RuntimeError("Mechanism contexts did not preserve identical ordered queries")
                    with torch.no_grad():
                        pred = forward_model(model, batch).float()[batch["supervision_indices"], :3]
                    pred = pred.cpu().numpy() * batch["scales"][0]
                    truth = sample["interior"][indices, 4:7]
                    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
                        raise FloatingPointError("Nonfinite mechanism prediction or target")
                    key = f"{context}_{center}"
                    predictions[key] = pred
                    record[key] = float(relative_l2(pred.ravel(), truth.ravel()))
                    del pred, batch
            for center in ("sampled", "fixed"):
                difference = predictions[f"sampled_{center}"] - predictions[f"full_{center}"]
                record[f"prediction_context_sensitivity_{center}_center"] = float(
                    np.linalg.norm(difference) / max(np.linalg.norm(truth), 1e-12))
            records.append(record)
        with (run / "log.csv").open() as stream:
            initial = next(csv.DictReader(stream))
        if int(initial["iter"]) != 0 or not np.isfinite(float(initial["val_vel"])):
            raise ValueError("Initial validation metric is missing or nonfinite")
        record = {"name": job["name"], "seed": job["seed"], "arm": job["arm"],
                  "initial_val": float(initial["val_vel"]), "selected_iteration": result["iter"],
                  "selected_val": result["val"]["vel"], "last_val": result["last"]["val"]["vel"],
                  "last_train": result["last"]["train"]["vel"], "wall_s": result["wall_s"],
                  "geometry_cache_preparation_s": result["geometry_cache_preparation_s"],
                  "last_checkpoint_sha256": metadata["checkpoint_sha256"]["last.pt"],
                  "same_query_means": {key: float(np.mean([r[key] for r in records]))
                                       for key in records[0]
                                       if key not in ("sample", "n_queries", "ordered_query_sha256")}}
        summary["jobs"].append(record)
        (output / f"{job['name']}_mechanism.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        del model
    for seed in (1234, 2345, 3456):
        arms = {j["arm"]: j for j in summary["jobs"] if j["seed"] == seed}
        contrasts = {"seed": seed}
        for metric in ("selected_val", "last_val", "last_train"):
            a, b, c, d = [arms[name][metric] for name in
                         ("sampled_sampled", "sampled_fixed", "full_sampled", "full_fixed")]
            contrasts[metric] = {"fixed_center_effect_sampled_input": b-a,
                                 "fixed_center_effect_full_input": d-c,
                                 "full_input_effect_sampled_center": c-a,
                                 "full_input_effect_fixed_center": d-b,
                                 "interaction": d-c-b+a,
                                 "combined_full_fixed_minus_control": d-a}
        summary["paired_contrasts"].append(contrasts)
    if _source_hashes(ROOT) != frozen:
        raise ValueError("Frozen analysis source/config inventory changed during analysis")
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    main()
