#!/usr/bin/env python3
"""Bounded, disposable CPU training-capacity probe on fold 3 TRAIN data only.

This measures feasibility, not accuracy or a completed experiment. It selects
the largest training cloud by geometry counts, runs at most three fresh-model
steps with the existing sampler/loss, and saves no model or optimizer weights.
A separate supervisor limits elapsed time and observed RSS for the worker.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
JOB = "fold3_baseline"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def training_rows(plan):
    """Select by explicit frozen partition; never inspect validation/test files."""
    rows = plan["jobs"][JOB]["manifest"]["rows"]
    train = [row for row in rows if row["partition"] == "train"]
    reserved = set(plan["protocol"]["reserved_parent_ids"])
    require(len(train) == 54 and len({row["parent_id"] for row in train}) == 18,
            "Fixed fold 3 requires 54 training geometries from 18 parents")
    require(len({(row["case_id"], row["condition"]) for row in train}) == 54,
            "Duplicate training identity")
    require(all(row["parent_id"] not in reserved and row["condition"] == "0.001"
                for row in train), "Reserved parent or unexpected flow requested")
    return train


def largest_sample(samples, sampled=True):
    """Largest actual training input (or full cloud), with case-ID tie breaking."""
    require(bool(samples), "No training samples")
    return min(samples, key=lambda sample: (-((min(4096, len(sample["interior"])) if sampled
                                              else len(sample["interior"])) + len(sample["wall"])),
                                            int(sample["case"])))


def rss_bytes(pid):
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return 0
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def stop_worker(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def worker(args):
    import numpy as np
    import resource
    import torch
    from benchmarks.local_anchor_recovery_20261113.run_local_replay import verify_frozen
    from src.cpu_attention import cpu_attention_provenance
    from src.dataset import Normalizer, load_sample
    from src.geometry_cache import GeometryFeatureCache
    from src.models import build_model, forward_model
    from src.train_gen import _supervised_loss, prepare_training_batch, set_seed

    attempt = json.loads((args.output / "attempt.json").read_text())
    require(attempt["script_sha256"] == sha(__file__), "Probe source changed after launch")
    require(attempt["frozen_plan_sha256"] == sha(args.frozen_plan), "Frozen plan changed after launch")
    plan = verify_frozen(args.frozen_plan)
    cfg = copy.deepcopy(plan["jobs"][JOB]["config"])
    require(cfg["train"]["targets"] == "velocity" and cfg["physics"]["weight"] == 0,
            "Probe requires existing supervised velocity recipe")
    require(cfg["augment"]["n_sensors"] == 4096
            and cfg["train"]["input_context"] == "sampled",
            "Probe must retain the existing 4096-point sampled input recipe")
    require(cfg["train"].get("warmup", 0) == 0, "Probe expects the frozen zero-warmup recipe")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cfg["device"] = "cpu"
    cfg["model"]["eval_anchor_policy"] = plan["protocol"]["new_policy"]
    set_seed(cfg["seed"])
    started = time.perf_counter()
    rows = training_rows(plan)
    samples = []
    for row in rows:
        sample = load_sample(row["path"], expected_sha256=row["sha256"])
        require(str(sample["case"]) == row["case_id"], "Loaded case differs from frozen identity")
        sample["parent_id"] = row["parent_id"]
        samples.append(sample)
    norm = Normalizer().fit(samples)
    sample = largest_sample(samples)
    full_largest = largest_sample(samples, sampled=False)
    full_maximum = {"case_id": str(full_largest["case"]),
                    "points": len(full_largest["interior"]) + len(full_largest["wall"])}
    del full_largest
    selected = next(row for row in rows if row["case_id"] == str(sample["case"]))
    cache = GeometryFeatureCache() if cfg["train"]["geometry_cache"] else None
    cache_tick = time.perf_counter()
    if cache is not None:
        for training_sample in samples:
            cache.get(training_sample)
    cache_seconds = time.perf_counter() - cache_tick
    # Retain the full training cohort/cache, as the actual training loop does.
    write(args.output / "selection.json", {
        "job": JOB, "rule": "largest min(4096,interior)+wall input count; tie smallest case_id; no labels used",
        "case_id": selected["case_id"], "parent_id": selected["parent_id"],
        "source_sha256": selected["sha256"], "interior_points": len(sample["interior"]),
        "wall_points": len(sample["wall"]), "normalizer": norm.state(),
        "largest_full_cloud": full_maximum,
        "largest_training_input_points": min(4096, len(sample["interior"])) + len(sample["wall"]),
        "normalizer_train_case_ids": [row["case_id"] for row in rows],
        "normalizer_train_payload_hashes": {row["case_id"]: row["sha256"] for row in rows},
        "configuration": cfg, "cpu_attention": cpu_attention_provenance(),
        "effective_amp": False, "training_weights": "fresh seeded; discarded at worker exit",
        "geometry_cache_preparation_seconds": cache_seconds,
        "resident_training_cases": len(samples),
        "validation_payloads_opened": 0, "reserved_payloads_opened": 0,
        "data_and_normalizer_seconds": time.perf_counter() - started,
    })
    rng = np.random.default_rng(cfg["seed"])
    batch_tick = time.perf_counter()
    batch, indices = prepare_training_batch(sample, norm, cfg, rng, device="cpu", geometry_cache=cache)
    first_batch_seconds = time.perf_counter() - batch_tick
    model = build_model(cfg, batch["feat"].shape[1]).to("cpu").train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"].get("weight_decay", 0.))
    min_ratio = cfg["train"].get("lr_min", 1e-6) / cfg["train"]["lr"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda step:
        min_ratio + (1 - min_ratio) * .5 * (1 + np.cos(np.pi * min(step / cfg["train"]["iters"], 1.))))
    records = []
    print(json.dumps({"phase": "training_probe", "case_id": selected["case_id"],
                      "input_nodes": len(batch["feat"]), "steps": args.steps}), flush=True)
    for step in range(args.steps):
        batch_tick = time.perf_counter()
        if step:
            batch, indices = prepare_training_batch(sample, norm, cfg, rng, device="cpu", geometry_cache=cache)
        batch_seconds = time.perf_counter() - batch_tick if step else first_batch_seconds
        tick = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = forward_model(model, batch).float()
        loss = _supervised_loss(out, batch, cfg["train"])
        require(bool(torch.isfinite(loss)), "Nonfinite training loss")
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        require(bool(gradients) and all(bool(torch.isfinite(g).all()) for g in gradients),
                "Missing or nonfinite training gradients")
        clipping = cfg["train"].get("grad_clip", 0.)
        gradient_norm = (float(torch.nn.utils.clip_grad_norm_(model.parameters(), clipping,
                                                             error_if_nonfinite=True))
                         if clipping else None)
        opt.step()
        scheduler.step()
        require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "Nonfinite updated parameters")
        train_seconds = time.perf_counter() - tick
        record = {"step": step + 1, "seconds": train_seconds + batch_seconds,
                  "batch_seconds": batch_seconds, "forward_backward_update_seconds": train_seconds,
                  "loss": float(loss.detach()), "unclipped_gradient_norm": gradient_norm,
                  "finite_gradient_tensors": len(gradients), "input_nodes": len(batch["feat"]),
                  "supervised_interior_points": len(indices),
                  "sampling_indices_sha256": hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest(),
                  "rss_bytes": rss_bytes(os.getpid()),
                  "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                  "next_learning_rate": scheduler.get_last_lr()[0]}
        records.append(record)
        with (args.output / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record), flush=True)
        del out, loss, gradients
    result = {"status": "complete", "job": JOB, "case_id": selected["case_id"],
              "steps": records, "elapsed_worker_seconds": time.perf_counter() - started,
              "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "parameters": sum(p.numel() for p in model.parameters()),
              "weights_saved": False, "training_updates_retained": 0,
              "validation_payloads_opened": 0, "reserved_payloads_opened": 0,
              "claim_scope": "Disposable CPU feasibility measurement on largest sampled TRAIN input; does not certify full-cloud evaluation or a full-queue runtime estimate"}
    write(args.output / "worker_result.json", result)


def supervise(args):
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = json.loads(args.frozen_plan.read_text())
    write(args.output / "attempt.json", {
        "started_utc": datetime.now(timezone.utc).isoformat(), "kind": "bounded_disposable_cpu_training_probe",
        "script_sha256": sha(__file__), "frozen_plan_sha256": sha(args.frozen_plan),
        "protocol_sha256": hashlib.sha256(json.dumps(frozen["protocol"], sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
        "protocol": frozen["protocol"], "frozen_source_sha256": frozen["source_sha256"],
        "steps": args.steps, "threads": args.threads, "max_seconds": args.max_seconds,
        "max_rss_bytes": int(args.max_rss_gib * 1024**3), "job": JOB,
    })
    command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--frozen-plan",
               str(args.frozen_plan), "--output", str(args.output), "--steps", str(args.steps),
               "--threads", str(args.threads)]
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads))
    start, peak, reason = time.perf_counter(), 0, None
    with (args.output / "worker.log").open("x") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   env=env, cwd=ROOT, start_new_session=True)
        try:
            while process.poll() is None:
                elapsed = time.perf_counter() - start
                peak = max(peak, rss_bytes(process.pid))
                if elapsed > args.max_seconds:
                    reason = "wall_time_limit"
                elif peak > args.max_rss_gib * 1024**3:
                    reason = "rss_limit"
                if reason:
                    stop_worker(process)
                    break
                time.sleep(.25)
        finally:
            stop_worker(process)
    result = {"status": "complete" if process.returncode == 0 and reason is None else "stopped_or_failed",
              "exit_code": process.returncode, "stop_reason": reason,
              "elapsed_seconds": time.perf_counter() - start, "observed_peak_rss_bytes": peak,
              "script_sha256": sha(__file__), "weights_saved": False}
    write(args.output / "supervisor_result.json", result)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "complete" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-seconds", type=float, default=300.)
    parser.add_argument("--max-rss-gib", type=float, default=12.)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(1 <= args.steps <= 3 and 1 <= args.threads <= 4, "Allow 1-3 steps and 1-4 CPU threads")
    require(0 < args.max_seconds <= 1800 and 0 < args.max_rss_gib <= 16,
            "Require positive limits, at most 1800 seconds and 16 GiB RSS")
    args.output, args.frozen_plan = args.output.resolve(), args.frozen_plan.resolve()
    if args.worker:
        worker(args)
        return 0
    return supervise(args)


if __name__ == "__main__":
    raise SystemExit(main())
