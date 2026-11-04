"""Frozen, sequential context/centroid factorial with an AB-GATr reference.

All arms and seeds are scheduled before seeing results. A failed process or
inconsistent supervision sequence halts the queue. Launch in tmux; status.json
has a 15-second heartbeat even while a child prepares data or evaluates.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_cluster_pilot import build_pilot_manifest, parser as pilot_parser, _configuration
from src.train_gen import resolve_fluid

ARMS = [("sampled_sampled", "transolver", "sampled", "sampled"),
        ("sampled_fixed", "transolver", "sampled", "fixed"),
        ("full_sampled", "transolver", "full", "sampled"),
        ("full_fixed", "transolver", "full", "fixed"),
        ("abgatr_reference", "abgatr", "sampled", "sampled")]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validate_protocol(protocol):
    required = {"schema_version": 1, "frozen_before_training": True,
                "condition": "0.001", "seeds": [1234, 2345, 3456],
                "iters": 2000, "eval_every": 200, "supervised_interior_points": 4096,
                "arms": [arm[0] for arm in ARMS], "augmentation": False,
                "physics_weight": 0, "test_evaluations": 0}
    for key, expected in required.items():
        if key not in protocol or protocol[key] != expected:
            raise ValueError(f"Frozen protocol requires {key}={expected!r}")
        if isinstance(expected, bool) and not isinstance(protocol[key], bool):
            raise ValueError(f"Protocol {key} must be boolean")
        if isinstance(expected, int) and not isinstance(expected, bool) and isinstance(protocol[key], bool):
            raise ValueError(f"Protocol {key} must be numeric, not boolean")
    if protocol.get("targets") not in ("velocity", "velocity only"):
        raise ValueError("Frozen protocol requires velocity-only targets")
    if not isinstance(protocol.get("claim_scope"), str) or not protocol["claim_scope"].strip():
        raise ValueError("Protocol requires a claim_scope")


def _source_hashes(repo):
    paths = [*sorted((repo / "src").glob("*.py")),
             *sorted((repo / "scripts").glob("*.py")),
             *sorted((repo / "configs").glob("*.yaml"))]
    return {str(path.relative_to(repo)): sha(path) for path in paths}


def _resolved_config(command):
    cfg = _configuration(pilot_parser().parse_args(command[3:]))
    cfg["fluid"] = resolve_fluid(cfg["fluid"])
    m, t = cfg["model"], cfg["train"]
    if m["kind"] == "transolver":
        if (m["hidden"], m["layers"], m["slice_num"], t["lr"]) != (256, 5, 32, 0.001):
            raise ValueError("Transolver defaults differ from the frozen protocol")
    elif t["lr"] != 0.0001:
        raise ValueError("AB-GATr learning rate differs from the frozen protocol")
    return cfg


def _check_result(run, job, expected_config, manifest, frozen):
    """Accept only a complete, matched, validation-only child run."""
    def read(name):
        return json.loads((run / name).read_text())

    if read("pilot_manifest.json") != manifest:
        raise RuntimeError("Child pilot manifest differs from frozen queue manifest")
    cfg = read("config.json")
    pilot = cfg.pop("pilot", {})
    if cfg != expected_config:
        raise RuntimeError("Child resolved config differs from frozen job configuration")
    if (pilot.get("independent_test") is not False
            or pilot.get("ready_for_parent_exclusive") is not False
            or pilot.get("manifest_sha256") != sha(run / "pilot_manifest.json")):
        raise RuntimeError("Child pilot configuration has an invalid test policy or manifest hash")
    result, metadata = read("result.json"), read("run_metadata.json")
    if (metadata.get("status") != "complete" or metadata.get("test_evaluations") != 0
            or metadata.get("reload_verified") is not True
            or result.get("reload_verified") is not True
            or "test" in result or (run / "predictions" / "test").exists()):
        raise RuntimeError("Child is incomplete, unverified, or evaluated a test cohort")
    summary = read("pilot_summary.json")
    if summary.get("independent_test") is not False or summary.get("test_evaluations") != 0:
        raise RuntimeError("Child summary violates the validation-only protocol")
    source_provenance = read("source_provenance.json")
    recorded = source_provenance.get("source_sha256", {})
    expected_sources = {name: digest for name, digest in frozen.items()
                        if name.startswith("src/") or name in (
                            "scripts/run_cluster_pilot.py", "scripts/run_generalization.py",
                            "scripts/run_retrieval.py")}
    if (recorded != expected_sources
            or metadata.get("source_sha256") != {
                Path(name).name: digest for name, digest in frozen.items() if name.startswith("src/")}
            or source_provenance.get("inventory_sha256") != manifest["inventory_sha256"]
            or source_provenance.get("cluster_split_sha256") != manifest["source_split_sha256"]):
        raise RuntimeError("Child source or input provenance differs from the frozen queue")
    for name in ("best.pt", "last.pt"):
        if metadata.get("checkpoint_sha256", {}).get(name) != sha(run / name):
            raise RuntimeError(f"Child {name} checkpoint checksum mismatch")
    sampling = result.get("sampling", {})
    digest = sampling.get("sha256")
    if (sampling.get("available") is not True or sampling.get("updates") != 2000
            or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or metadata.get("sampling") != sampling):
        raise RuntimeError("Missing or inconsistent ordered supervision sampling digest")
    selected = result.get("iter")
    if (result.get("last_iter") != 2000 or metadata.get("last_iter") != 2000
            or result.get("last", {}).get("iter") != 2000
            or not isinstance(selected, int) or isinstance(selected, bool)
            or selected not in range(0, 2001, 200) or metadata.get("best_iter") != selected
            or result.get("targets") != "velocity"
            or result.get("selection_metric") != "vel"
            or result.get("selection_aggregation") != "group_macro"):
        raise RuntimeError("Child selection or update budget differs from the frozen protocol")
    for metrics in (result["train"], result["val"], result["last"]["train"], result["last"]["val"]):
        for value in (metrics["vel"], metrics["group_macro"]["vel"]):
            if not math.isfinite(value) or value < 0:
                raise RuntimeError("Child contains an invalid velocity metric")
    if not math.isclose(result["selection_score"], result["val"]["group_macro"]["vel"],
                        rel_tol=1e-6, abs_tol=1e-8):
        raise RuntimeError("Child selection score disagrees with saved validation metrics")
    if not math.isfinite(result["wall_s"]) or result["wall_s"] < 0:
        raise RuntimeError("Invalid child wall time")
    return result, digest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--cluster-split", required=True)
    ap.add_argument("--parent-map", required=True)
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--protocol", required=True)
    args = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    protocol_path = Path(args.protocol).resolve()
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    _validate_protocol(protocol)
    protocol_sha256 = hashlib.sha256(protocol_bytes).hexdigest()
    manifest = build_pilot_manifest(args.dataset_root, args.cluster_split, protocol["condition"], args.parent_map)
    root = Path(args.output_root).resolve()
    if root.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Queue output directory must be outside the frozen dataset inventory")
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    (root / "protocol.json").write_bytes(protocol_bytes)
    (root / "frozen_pilot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    frozen = _source_hashes(repo)
    (root / "frozen_sources.json").write_text(json.dumps(frozen, indent=2) + "\n")
    status = {"status": "running", "pid": os.getpid(), "started_at": now(),
              "claim_scope": protocol["claim_scope"], "independent_test": False,
              "protocol_sha256": protocol_sha256, "jobs": []}
    expected_configs = {}
    for seed in protocol["seeds"]:
        for arm, model, context, center in ARMS:
            name = f"seed{seed}_{arm}"
            command = [sys.executable, "-u", str(repo / "scripts/run_cluster_pilot.py"),
                       "--dataset-root", str(Path(args.dataset_root).resolve()),
                       "--cluster-split", str(Path(args.cluster_split).resolve()),
                       "--parent-map", str(Path(args.parent_map).resolve()),
                       "--model", model, "--condition", "0.001", "--device", "cuda",
                       "--iters", "2000", "--eval-every", "200", "--log-every", "50",
                       "--n-sensors", "4096", "--seed", str(seed),
                       "--input-context", context, "--centroid-mode", center,
                       "--cache-geometry", "--report-last", "--run-dir", str(root / name)]
            if model == "transolver":
                command.append("--boundary-features")
            expected_configs[name] = _resolved_config(command)
            status["jobs"].append({"name": name, "seed": seed, "arm": arm,
                                   "status": "queued", "command": command,
                                   "log": str(root / "logs" / f"{name}.log")})
    (root / "frozen_job_configs.json").write_text(json.dumps(expected_configs, indent=2) + "\n")

    def verify_freeze():
        if _source_hashes(repo) != frozen:
            raise RuntimeError("Source/config inventory changed after queue freeze")
        if sha(protocol_path) != protocol_sha256:
            raise RuntimeError("Protocol changed after queue freeze")
        current = build_pilot_manifest(args.dataset_root, args.cluster_split,
                                       protocol["condition"], args.parent_map)
        if current != manifest:
            raise RuntimeError("Dataset/split/parent mapping changed after queue freeze")

    def save():
        status["heartbeat_at"] = now()
        temporary = root / "status.json.tmp"
        temporary.write_text(json.dumps(status, indent=2) + "\n")
        temporary.replace(root / "status.json")

    save()
    digests = {}
    for job in status["jobs"]:
        try:
            verify_freeze()
            job.update(status="running", started_at=now())
            save()
            print(f"{now()} START {job['name']}", flush=True)
            with open(job["log"], "xb") as log:
                child = subprocess.Popen(job["command"], stdout=log, stderr=subprocess.STDOUT)
                job["pid"] = child.pid
                save()
                while True:
                    try:
                        code = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        save()
            job["exit_code"] = code
            if code != 0:
                raise RuntimeError(f"Child exited {code}; see saved log")
            verify_freeze()
            result, sampling = _check_result(root / job["name"], job,
                                              expected_configs[job["name"]], manifest, frozen)
            if job["seed"] in digests and sampling != digests[job["seed"]]:
                raise RuntimeError("Supervised point sequence differs between arms with the same seed")
            digests[job["seed"]] = sampling
            job.update(status="complete", sampling_sha256=sampling,
                       selected_val=result["val"], selected_iteration=result["iter"],
                       last=result["last"], wall_s=result["wall_s"])
        except Exception as exc:
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            status.update(status="halted", finished_at=now())
        job["finished_at"] = now()
        save()
        print(f"{now()} {job['status'].upper()} {job['name']}", flush=True)
        if status["status"] == "halted":
            for remaining in status["jobs"]:
                if remaining["status"] == "queued":
                    remaining["status"] = "not_run_after_failure"
            save()
            return 1
    status.update(status="complete", finished_at=now())
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
