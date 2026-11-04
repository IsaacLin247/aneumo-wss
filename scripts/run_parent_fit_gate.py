"""Training-only fitting diagnostic and full-cloud device checks for a frozen cohort.

The fitting score evaluates the same training geometry used for optimization. It
is neither validation nor evidence of generalization. Its weights are diagnostic
artifacts and must not initialize the parent-exclusive benchmark.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_generalization import configuration, parser as training_parser
from src.benchmark import load_benchmark, sha256_file
from src.dataset import Normalizer, build_tensors, load_sample
from src.geometry_cache import GeometryFeatureCache
from src.models import build_model, forward_model
from src.train_gen import (_supervised_loss, _tensor_options, _write_json,
                           evaluate, prepare_training_batch, set_seed)

KIND = "aneumo_training_fit_gate"
CLAIM = "Training-only fitting diagnostic; no validation, final-test or generalization score"
SELECTION_POLICY = "Closest to median TRAIN wall-point count; ties numeric case ID then condition"


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", default=str(ROOT / "benchmarks/ancestry30_parent_exclusive_20261004.json"))
    ap.add_argument("--arm", choices=("control", "full_fixed", "abgatr"), required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--n-sensors", type=int, default=4096)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--config")
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--slices", type=int)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--max-relative-l2", type=float, default=0.25)
    ap.add_argument("--min-relative-reduction", type=float, default=0.5)
    return ap


def make_configuration(args):
    model = "abgatr" if args.arm == "abgatr" else "transolver"
    mode, center = ("full", "fixed") if args.arm == "full_fixed" else ("sampled", "sampled")
    options = ["--manifest", args.manifest, "--model", model, "--targets", "velocity",
               "--device", args.device, "--seed", str(args.seed), "--iters", str(args.iters),
               "--eval-every", str(args.eval_every), "--log-every", str(args.eval_every),
               "--n-sensors", str(args.n_sensors), "--input-context", mode,
               "--centroid-mode", center, "--cache-geometry", "--boundary-features"]
    for key in ("lr", "config", "hidden", "layers", "slices"):
        if getattr(args, key) is not None:
            options.extend(["--" + key, str(getattr(args, key))])
    if args.amp:
        options.append("--amp")
    return configuration(training_parser().parse_args(options))


def gate_result(initial, best, max_relative_l2=0.25, min_relative_reduction=0.5):
    values = [initial, best, max_relative_l2, min_relative_reduction]
    if not all(math.isfinite(float(value)) for value in values):
        raise FloatingPointError("Nonfinite fit gate metric or threshold")
    if initial <= 0 or best < 0 or max_relative_l2 <= 0 or not 0 <= min_relative_reduction <= 1:
        raise ValueError("Invalid fit gate metric or threshold")
    reduction = 1.0 - best / initial
    return {"passed": bool(best <= max_relative_l2 and reduction >= min_relative_reduction),
            "max_relative_l2": max_relative_l2, "min_relative_reduction": min_relative_reduction,
            "relative_reduction": reduction,
            "purpose": "Substantial single-training-geometry fitting check; not a clinical or generalization target"}


def select_training_case(manifest):
    """Select from training geometry sizes before loading any solution fields."""
    rows = [row for row in manifest["rows"] if row["partition"] == "train"]
    if not rows:
        raise ValueError("Fit gate requires a nonempty training partition")
    counted = []
    for row in rows:
        payload = Path(row["path"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != row["sha256"]:
            raise ValueError("Training geometry changed during selection")
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            count = len(archive["wall"])
        if count < 1:
            raise ValueError("Training wall must be nonempty")
        counted.append(dict(row, wall_points=count))
    median = float(np.median([row["wall_points"] for row in counted]))
    selected = min(counted, key=lambda row: (abs(row["wall_points"] - median),
                                            int(row["case_id"]), float(row["condition"])))
    snapshot = [{key: row[key] for key in ("case_id", "condition", "sha256", "wall_points")}
                for row in sorted(counted, key=lambda row: (int(row["case_id"]), float(row["condition"])))]
    selection = {key: selected[key] for key in ("case_id", "condition", "sha256", "parent_id", "wall_points")}
    selection.update(policy=SELECTION_POLICY, median_training_wall_points=median,
                     candidate_partition="train", training_geometry_counts=snapshot)
    selection["selection_sha256"] = hashlib.sha256(
        json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    # Loaded-sample provenance must remain the exact canonical manifest row.
    # Geometry-count diagnostics belong only in the separate selection snapshot.
    return {key: value for key, value in selected.items() if key != "wall_points"}, selection


def load_row(row, allowed_partitions=("train",)):
    if row["partition"] not in allowed_partitions or row["partition"] == "test":
        raise ValueError("Fit diagnostics cannot load this partition")
    sample = load_sample(row["path"], expected_sha256=row["sha256"])
    sample.update({key: row.get(key) for key in
                   ("partition", "parent_id", "group_id", "ancestry_status", "ancestry_evidence")})
    return sample


def _finite_parameters(model, gradients=False):
    checks = []
    for parameter in model.parameters():
        value = parameter.grad if gradients else parameter
        if value is not None:
            checks.append(torch.isfinite(value).all())
    # One host/device synchronization per check, not one per parameter tensor.
    if checks and not torch.stack(checks).all():
        raise FloatingPointError("Nonfinite " + ("gradient" if gradients else "parameter"))


def _valid_output(prediction, batch):
    if prediction.shape != (len(batch["feat"]), 5) or not torch.isfinite(prediction).all():
        raise FloatingPointError("Malformed or nonfinite model output")


def _model(cfg, sample, norm, device):
    # Keep model initialization independent of sampled queries and cache activity.
    batch = build_tensors(sample, norm, device="cpu", **_tensor_options(cfg))
    return build_model(cfg, batch["feat"].shape[1]).to(device)


def _step(model, batch, cfg, optimizer, device):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16,
                        enabled=cfg["train"].get("amp", False) and device.type == "cuda"):
        prediction = forward_model(model, batch)
    _valid_output(prediction, batch)
    loss = _supervised_loss(prediction.float(), batch, cfg["train"])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    _finite_parameters(model, gradients=True)
    if cfg["train"].get("grad_clip", 0):
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"], error_if_nonfinite=True)
    optimizer.step()
    _finite_parameters(model)
    return float(loss.detach())


def _save(path, model, norm, cfg, iteration, score):
    temporary = Path(str(path) + ".tmp")
    torch.save({"kind": KIND, "claim_scope": CLAIM, "model": model.state_dict(),
                "norm": norm.state(), "norm_dtypes": {key: str(value.dtype) for key, value in
                  vars(norm).items() if isinstance(value, np.ndarray)}, "cfg": cfg,
                "it": iteration, "selection_score": score,
                "selection_metric": "training_diagnostic_full_cloud_vel", "selection_partition": "train",
                "benchmark_initialization_allowed": False}, temporary)
    os.replace(temporary, path)


def fit_one(cfg, sample, run_dir, selection, arm, max_relative_l2=0.25, min_relative_reduction=0.5):
    if sample.get("partition") != "train":
        raise ValueError("Single-geometry fitting accepts only real training samples")
    run_dir = Path(run_dir)
    for filename in ("best.pt", "last.pt", "result.json", "progress.jsonl", ".fit.lock"):
        if (run_dir / filename).exists():
            raise FileExistsError("Refusing to overwrite fitting artifacts")
    with (run_dir / ".fit.lock").open("x") as lock:
        lock.write("Training-only diagnostic\n")
    start = time.time()
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    norm = Normalizer().fit([sample])
    model = _model(cfg, sample, norm, device)
    cache = GeometryFeatureCache()
    cache.get(sample)
    setup_seconds = time.time() - start
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"].get("weight_decay", 0.0))
    train_cfg = cfg["train"]
    iters, warmup = train_cfg["iters"], train_cfg.get("warmup", 0)
    minimum_ratio = train_cfg.get("lr_min", 1e-6) / train_cfg["lr"]

    def multiplier(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(iters - warmup, 1), 1.0)
        return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    rng = np.random.default_rng(cfg["seed"])
    order = np.arange(1)
    sampling = hashlib.sha256()
    best, initial, last, loss = None, None, None, None
    with (run_dir / "progress.jsonl").open("x") as progress_file:
        for iteration in range(iters + 1):
            if iteration:
                rng.shuffle(order)  # Match the benchmark's one-geometry sampling schedule.
                batch, indices = prepare_training_batch(sample, norm, cfg, rng, device, cache)
                identity = sample["name"].encode()
                sampling.update(np.asarray([len(identity), len(indices)], dtype="<u8").tobytes())
                sampling.update(identity)
                sampling.update(np.asarray(indices, dtype="<i8").tobytes())
                model.train()
                loss = _step(model, batch, cfg, optimizer, device)
                scheduler.step()
                del batch
            if iteration % train_cfg["eval_every"] == 0 or iteration == iters:
                metric = evaluate(model, [sample], norm, device, targets="velocity", **_tensor_options(cfg))
                score = float(metric["vel"])
                if not math.isfinite(score):
                    raise FloatingPointError("Nonfinite full-cloud training diagnostic")
                record = {"iteration": iteration, "vel": score, "loss": loss,
                          "lr": scheduler.get_last_lr()[0], "wall_s": time.time() - start,
                          "sampling_sha256": sampling.hexdigest(), "partition": "train"}
                last = record
                if initial is None:
                    initial = record
                _save(run_dir / "last.pt", model, norm, cfg, iteration, score)
                if best is None or score < best["vel"]:
                    best = record
                    _save(run_dir / "best.pt", model, norm, cfg, iteration, score)
                progress_file.write(json.dumps(record, allow_nan=False) + "\n")
                progress_file.flush()
                _write_json(run_dir / "heartbeat.json", record)
                print(f"fit {arm} {iteration}/{iters}: full training velocity error={score:.6f}", flush=True)
    gate = gate_result(initial["vel"], best["vel"], max_relative_l2, min_relative_reduction)
    result = {"kind": KIND, "arm": arm, "claim_scope": CLAIM, "passed": gate["passed"],
              "gate": gate, "initial": initial, "best": best, "last": last,
              "selection": selection, "normalization_fit_samples": [sample["name"]],
              "training_samples": [sample["name"]], "validation_evaluations": 0, "test_evaluations": 0,
              "benchmark_initialization_allowed": False,
              "metric": "Full-cloud point-weighted relative L2 velocity; not volume weighted",
              "sampling_sha256": sampling.hexdigest(), "sampling_updates": iters,
              "wall_s": time.time() - start, "normalization_model_cache_setup_s": setup_seconds,
              "parameters": sum(parameter.numel() for parameter in model.parameters()),
              "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
              "checkpoint_sha256": {name: sha256_file(run_dir / name) for name in ("best.pt", "last.pt")}}
    if callable(getattr(model, "provenance", None)):
        result["model_provenance"] = model.provenance()
    _write_json(run_dir / "result.json", result)
    return result


def preflight(cfg, manifest):
    """Check largest train/val full clouds and largest configured training backward."""
    start = time.time()
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    cohorts = {role: [load_row(row, ("train", "val")) for row in manifest["rows"]
                     if row["partition"] == role] for role in ("train", "val")}
    if not all(cohorts.values()):
        raise ValueError("Preflight requires actual train and validation cohorts")
    norm = Normalizer().fit(cohorts["train"])
    largest = {role: max(samples, key=lambda sample: len(sample["interior"]) + len(sample["wall"]))
               for role, samples in cohorts.items()}
    model = _model(cfg, largest["train"], norm, device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    checked = []
    model.eval()
    for role, sample in largest.items():
        batch = build_tensors(sample, norm, device=device, **_tensor_options(cfg))
        with torch.no_grad():
            prediction = forward_model(model, batch)
        _valid_output(prediction, batch)
        checked.append({"partition": role, "sample": sample["name"], "case_id": str(sample["case"]),
                        "nodes": len(batch["feat"]), "wall_nodes": len(sample["wall"])})
        del prediction, batch
    # Sampled context memory is determined by wall count, full context by total.
    input_context = cfg["train"]["input_context"]
    backward_sample = max(cohorts["train"], key=lambda sample: len(sample["wall"]) +
                          (len(sample["interior"]) if input_context == "full" else
                           min(cfg["augment"]["n_sensors"] or len(sample["interior"]), len(sample["interior"]))))
    batch, indices = prepare_training_batch(backward_sample, norm, cfg,
                                            np.random.default_rng(cfg["seed"]), device, GeometryFeatureCache())
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                  weight_decay=cfg["train"].get("weight_decay", 0.0))
    model.train()
    loss = _step(model, batch, cfg, optimizer, device)
    return {"kind": "aneumo_parent_cohort_preflight", "preflight_passed": True,
            "scope": "Largest train and validation full-cloud forwards; largest configured training backward and discarded AdamW update",
            "checked_forward": checked, "backward_sample": backward_sample["name"],
            "backward_nodes": len(batch["feat"]), "supervised_interior_nodes": len(indices),
            "input_context": input_context, "centroid_mode": cfg["train"]["centroid_mode"],
            "normalization_fit_partition": "train", "test_arrays_loaded": 0,
            "validation_evaluations": 0, "test_evaluations": 0,
            "optimizer_state_discarded": True, "loss": loss, "device": str(device),
            "peak_vram_gb": torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "wall_s": time.time() - start}


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = make_configuration(args)
    gate_result(1.0, 0.5, args.max_relative_l2, args.min_relative_reduction)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use a GPU host or --device cpu for tiny fixtures")
    run_dir = Path(args.run_dir).expanduser().resolve()
    if run_dir.exists():
        raise FileExistsError("Fit and preflight output directories must be new")
    manifest = load_benchmark(args.manifest)
    if run_dir.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Outputs must remain outside the frozen dataset")
    if manifest["mode"] != "parent_exclusive":
        raise ValueError("This gate requires authoritative parent-exclusive provenance")
    run_dir.mkdir(parents=True, exist_ok=False)
    sources = sorted((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve(), ROOT / "scripts/run_generalization.py"]
    provenance = {"manifest_sha256": sha256_file(args.manifest), "inventory_sha256": manifest["inventory_sha256"],
                  "command": sys.argv if argv is None else ["scripts/run_parent_fit_gate.py", *argv],
                  "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
                  "source_sha256": {str(path.relative_to(ROOT)): sha256_file(path) for path in sources},
                  "integrity_verification": "All files hashed and scalar case/m identities verified; heldout field arrays not loaded"}
    _write_json(run_dir / "source_provenance.json", provenance)
    _write_json(run_dir / "loaded_manifest.json", manifest)
    _write_json(run_dir / "config.json", cfg)
    try:
        if args.preflight:
            result = preflight(cfg, manifest)
        else:
            row, selection = select_training_case(manifest)
            _write_json(run_dir / "selection.json", selection)
            _write_json(run_dir / "loaded_samples.json", [row])
            result = fit_one(cfg, load_row(row), run_dir, selection, args.arm,
                             args.max_relative_l2, args.min_relative_reduction)
        result.update(manifest_sha256=provenance["manifest_sha256"],
                      inventory_sha256=provenance["inventory_sha256"],
                      source_sha256=provenance["source_sha256"],
                      config_sha256=sha256_file(run_dir / "config.json"), arm=args.arm)
        _write_json(run_dir / ("preflight.json" if args.preflight else "result.json"), result)
        _write_json(run_dir / "completion.json", {"status": "complete", "arm": args.arm,
                    "preflight": args.preflight, "passed": result.get("passed", result.get("preflight_passed")),
                    "result_sha256": sha256_file(run_dir / ("preflight.json" if args.preflight else "result.json"))})
    except Exception as exc:
        _write_json(run_dir / "failure.json", {"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        raise
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    return result


if __name__ == "__main__":
    main()
