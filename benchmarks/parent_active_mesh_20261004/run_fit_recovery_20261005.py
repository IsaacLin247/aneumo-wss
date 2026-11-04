"""Wait for the single authorized external fit; run the unchanged queue if it passes.

This launcher never trains a fitting model, retries a fit, edits prior artifacts,
or changes the main protocol. The external fitting run must match the amendment.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run_parent_queue import ARMS, _source_hashes, _validate_gates, sha


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def validate_recovery_fit(directory, amendment):
    completion, result = read(directory / "completion.json"), read(directory / "result.json")
    if result.get("passed") is not True or completion.get("passed") is not True:
        raise RuntimeError("Authorized alternate-rate fit failed; no main queue will start")
    if (completion.get("status") != "complete" or completion.get("preflight") is not False
            or completion.get("arm") != "abgatr" or completion.get("result_sha256") != sha(directory / "result.json")):
        raise ValueError("Recovery completion is not bound to a completed AB-GATr fit")
    cfg = read(directory / "config.json")
    selection = read(directory / "selection.json")
    if (cfg["seed"] != amendment["seed"] or cfg["train"]["iters"] != amendment["iters"]
            or cfg["train"]["lr"] != amendment["recovery_lr"]
            or selection["case_id"] != amendment["case_id"] or selection["sha256"] != amendment["case_sha256"]
            or result.get("manifest_sha256") != amendment["manifest_sha256"]
            or result.get("sampling_updates") != amendment["iters"]
            or result.get("benchmark_initialization_allowed") is not False
            or result.get("validation_evaluations") != 0 or result.get("test_evaluations") != 0
            or result["gate"]["max_relative_l2"] != amendment["max_relative_l2"]
            or result["gate"]["min_relative_reduction"] != amendment["min_relative_reduction"]):
        raise ValueError("External fit differs from the single authorized training-only amendment")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--fit-dir", required=True, type=Path)
    parser.add_argument("--amendment", required=True, type=Path)
    args = parser.parse_args(argv)
    output, fit, amendment_path = [path.expanduser().resolve() for path in (args.run_root, args.fit_dir, args.amendment)]
    amendment = read(amendment_path)
    required = {"schema_version": 1, "frozen_before_recovery_training": True, "arm": "abgatr",
                "recovery_lr": 0.0003, "iters": 1000, "seed": 1234, "case_id": "4698",
                "max_relative_l2": 0.25, "min_relative_reduction": 0.5,
                "validation_evaluations": 0, "test_evaluations": 0,
                "unchanged_main_budget_and_selection": True, "weights_reused_for_main_training": False}
    if any(amendment.get(key) != value for key, value in required.items()):
        raise ValueError("Unexpected recovery amendment; no further adaptation is allowed")
    old = Path(amendment["original_experiment"])
    metadata = ROOT / "benchmarks/parent_active_mesh_20261004"
    manifest, protocol, diversity, audit = [metadata / name for name in
        ("main_manifest.json", "protocol.json", "diversity_plan.json", "data_audit.json")]
    if sha(manifest) != amendment["manifest_sha256"] or sha(protocol) != amendment["original_protocol_sha256"]:
        raise ValueError("Main manifest/protocol differs from amendment")
    failed_path = old / "fit_gates/abgatr/result.json"
    if sha(failed_path) != amendment["failed_original_fit_result_sha256"]:
        raise ValueError("Original failed fit checksum differs from amendment")
    failed = read(failed_path)
    if failed.get("passed") is not False:
        raise ValueError("The referenced original fit was not a failed diagnostic")
    sources_path = old / "stage_frozen_sources.json"
    sources = read(sources_path)
    frozen = {str(path): sha(path) for path in
              (amendment_path, manifest, protocol, diversity, audit, failed_path, sources_path, Path(__file__))}
    if _source_hashes(ROOT) != sources:
        raise RuntimeError("Model, training, or configuration sources changed since original gates")
    if output.exists() or output == fit or output.is_relative_to(fit) or fit.is_relative_to(output):
        raise FileExistsError("Recovery output must be new and separate from the external fit")
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    write(output / "frozen_inputs.json", frozen)
    write(output / "amendment_snapshot.json", amendment)
    status = {"status": "waiting_for_external_fit", "started_at": now(), "fit_dir": str(fit),
              "amendment_sha256": sha(amendment_path), "fit_launches": 0, "jobs": [], "test_evaluations": 0}
    started = time.monotonic()
    child = None

    def save():
        status.update(heartbeat_at=now(), elapsed_seconds=time.monotonic() - started)
        write(output / "recovery_status.json", status)

    def verify():
        if _source_hashes(ROOT) != sources or any(sha(path) != value for path, value in frozen.items()):
            raise RuntimeError("Frozen original sources/amendment/protocol/gate artifacts changed")

    save()
    try:
        deadline = time.monotonic() + 30 * 60
        while not (fit / "completion.json").is_file():
            verify()
            if (fit / "failure.json").exists():
                raise RuntimeError("External fit failed technically; inspect its failure.json")
            if time.monotonic() >= deadline:
                raise TimeoutError("External fit did not complete within the bounded 30-minute wait")
            if (fit / "heartbeat.json").exists():
                status["external_fit_progress"] = read(fit / "heartbeat.json")
            save()
            time.sleep(15)
        verify()
        result = validate_recovery_fit(fit, amendment)
        bundle = {"schema_version": 1, "manifest_sha256": sha(manifest), "data_audit": str(audit),
                  "preflights": {arm: str(old / "preflights" / arm) for arm in ARMS},
                  "fit_gates": {arm: str(fit if arm == "abgatr" else old / "fit_gates" / arm) for arm in ARMS}}
        write(output / "gates.json", bundle)
        frozen.update(_validate_gates(output / "gates.json", manifest, sources))
        write(output / "frozen_inputs.json", frozen)
        write(output / "recovery_cost.json", {"original_failed_fit_wall_s": failed["wall_s"],
              "alternate_fit_wall_s": result["wall_s"], "total_abgatr_fit_diagnostic_wall_s": failed["wall_s"] + result["wall_s"],
              "original_failed_result_sha256": sha(failed_path), "alternate_result_sha256": sha(fit / "result.json"),
              "accounting": "Additional fitting diagnostics reported separately; unchanged queue analysis accounts for main screening/confirmation/diversity runs"})
        status["status"] = "running"
        save()
        for name, command in (("parent_queue", [sys.executable, "-u", str(ROOT / "scripts/run_parent_queue.py"),
                "--manifest", str(manifest), "--protocol", str(protocol), "--gates", str(output / "gates.json"),
                "--diversity-plan", str(diversity), "--output-root", str(output / "queue")]),
                ("analysis", [sys.executable, "-u", str(ROOT / "scripts/analyze_parent_queue.py"),
                 "--queue-root", str(output / "queue"), "--output-dir", str(output / "analysis")])):
            verify()
            job = {"name": name, "command": command, "status": "running", "started_at": now()}
            status["jobs"].append(job)
            save()
            with (output / "logs" / f"{name}.log").open("xb") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                job["pid"] = child.pid
                save()
                while True:
                    try:
                        job["exit_code"] = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        save()
            if job["exit_code"]:
                raise RuntimeError(f"{name} exited {job['exit_code']}; no retry")
            verify()
            job.update(status="complete", finished_at=now())
            save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}", finished_at=now())
        if status["jobs"] and status["jobs"][-1]["status"] == "running":
            status["jobs"][-1].update(status="failed", finished_at=now())
        save()
        print(status["error"], file=sys.stderr, flush=True)
        return 1
    status.update(status="complete", finished_at=now())
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
