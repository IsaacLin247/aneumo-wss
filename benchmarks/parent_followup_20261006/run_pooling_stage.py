"""Persist cohort preflight, TRAIN fitting gate, then the frozen pooling comparison.

Each child owns a new process group. TERM/HUP stop the active child, record a
halt, and never retry. Gate weights are not passed to the comparison runner.
The standard preflight opens train/validation arrays for memory checks; only the
single-case fit uses TRAIN fields exclusively. Final-test fields stay reserved.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import run_parent_queue as queue
from benchmarks.parent_followup_20261006 import run_pooling_comparison as comparison


def write(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _terminate_process_group(child, grace_seconds=30):
    """Allow the comparison runner's own bounded child cleanup before escalation."""
    if child is None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    deadline = time.monotonic() + grace_seconds
    while True:
        child.poll()
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            child.wait()
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.1, remaining))
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


def _raise_termination(signum, _frame):
    raise InterruptedError(f"Received {signal.Signals(signum).name}")


def _commands(args):
    fit_script = ROOT / "scripts/run_parent_fit_gate.py"
    commands = []
    for name, is_preflight in (("preflight", True), ("fit", False)):
        directory = args.output_root / name
        command = [sys.executable, "-u", str(fit_script), "--manifest", str(args.manifest),
                   "--config", str(args.config), "--arm", "abgatr", "--device", "cuda",
                   "--seed", "1234", "--iters", "1000", "--eval-every", "100",
                   "--n-sensors", "4096", "--lr", "0.0003", "--max-relative-l2", "0.25",
                   "--min-relative-reduction", "0.5", "--run-dir", str(directory)]
        if is_preflight:
            command.append("--preflight")
        commands.append((name, command))
    commands.append(("comparison", [sys.executable, "-u", str(ROOT /
        "benchmarks/parent_followup_20261006/run_pooling_comparison.py"),
        "--protocol", str(args.protocol), "--manifest", str(args.manifest),
        "--config", str(args.config), "--output-root", str(args.output_root / "queue"),
        "--diagnostic-proof", str(args.diagnostic_proof),
        "--reference-queue", str(args.reference_queue),
        "--preflight", str(args.output_root / "preflight/preflight.json"),
        "--fit-proof", str(args.output_root / "fit/result.json")]))
    return commands


def _comparison_completion(directory):
    status_path, summary_path = directory / "status.json", directory / "summary.json"
    status, summary = queue.read(status_path), queue.read(summary_path)
    jobs = status.get("jobs", [])
    if (status.get("status") != "complete" or status.get("test_evaluations") != 0
            or len(jobs) != 5 or any(job.get("status") != "complete" or job.get("exit_code") != 0
                                    for job in jobs)
            or summary.get("analysis_status") != "complete" or summary.get("test_evaluations") != 0
            or status.get("summary_sha256") != queue.sha(summary_path)):
        raise RuntimeError("Comparison did not produce a bound complete five-run analysis")
    return {str(path): queue.sha(path) for path in (status_path, summary_path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "manifest", "config", "output-root", "diagnostic-proof", "reference-queue"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    for name, path in vars(args).items():
        setattr(args, name, path.expanduser().resolve())
    output = args.output_root
    if (output.exists() or output.is_relative_to(args.reference_queue)
            or args.reference_queue.is_relative_to(output)):
        raise ValueError("Stage output must be new and separate from the reference queue")
    protocol = queue.read(args.protocol)
    comparison._validate_protocol(protocol)
    manifest = queue.load_benchmark(args.manifest)
    queue._validate_manifest(manifest)
    if output.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Stage output must remain outside the frozen dataset")
    frozen_sources = queue._source_hashes(ROOT)
    reference = comparison._reference(args.reference_queue, manifest)
    source_changes = comparison._source_changes(reference["source_sha256"], frozen_sources)
    frozen_inputs = {str(path): queue.sha(path) for key, path in vars(args).items()
                     if key not in ("output_root", "reference_queue")}
    frozen_inputs.update(reference["artifact_sha256"])
    for path in (Path(__file__).resolve(), Path(comparison.__file__).resolve()):
        frozen_inputs[str(path)] = queue.sha(path)
    frozen_inputs.update(comparison._diagnostic_proof(
        args.diagnostic_proof, manifest, reference["source_sha256"], frozen_sources,
        reference_run=args.reference_queue / "confirm_seed2345_abgatr", manifest_path=args.manifest))
    job = comparison._jobs(args.manifest)[0]
    production = queue._resolved_config(comparison._command(
        output / "queue", job, comparison.RATES[0], args.config), manifest)
    original = queue.read(args.reference_queue / "screen_abgatr_lr0.0001/config.json")
    comparison._same_science(production, original)
    commands = _commands(args)
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    freeze_path = output / "supervisor_frozen_inputs.json"
    write(freeze_path, {"source_sha256": frozen_sources, "input_sha256": frozen_inputs,
                        "source_changes": source_changes,
                        "commands": commands, "production_config": production})
    freeze_hash = queue.sha(freeze_path)
    accepted = {}
    status = {"status": "starting", "started_at": queue.now(), "test_evaluations": 0,
              "reference_queue": str(args.reference_queue), "jobs": [],
              "supervisor_frozen_inputs_sha256": freeze_hash}
    started, child = time.monotonic(), None

    def save():
        status.update(heartbeat_at=queue.now(), elapsed_seconds=time.monotonic() - started)
        write(output / "stage_status.json", status)

    def verify():
        if queue._source_hashes(ROOT) != frozen_sources or queue.sha(freeze_path) != freeze_hash:
            raise RuntimeError("Frozen source or supervisor plan changed")
        if any(queue.sha(path) != expected for path, expected in {**frozen_inputs, **accepted}.items()):
            raise RuntimeError("Frozen stage input or accepted gate artifact changed")

    save()
    handlers = {signum: signal.getsignal(signum)
                for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, _raise_termination)
    try:
        for name, command in commands:
            verify()
            job = {"name": name, "command": command, "status": "running", "started_at": queue.now()}
            status["jobs"].append(job)
            status.update(status="running", stage=name)
            save()
            print(f"{queue.now()} START {name}", flush=True)
            with (output / "logs" / f"{name}.log").open("xb") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                job["pid"] = child.pid
                save()
                while True:
                    try:
                        job["exit_code"] = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        save()
            if job["exit_code"] != 0:
                raise RuntimeError(f"{name} exited {job['exit_code']}; no automatic retry")
            verify()
            if name in ("preflight", "fit"):
                result_path = output / name / ("preflight.json" if name == "preflight" else "result.json")
                newly_accepted = comparison._gate_proof(
                    result_path, args.manifest, manifest, frozen_sources, production,
                    preflight=name == "preflight")
            else:
                newly_accepted = _comparison_completion(output / "queue")
            accepted.update(newly_accepted)
            job.update(status="complete", finished_at=queue.now(), artifact_sha256=newly_accepted)
            save()
            print(f"{queue.now()} COMPLETE {name}", flush=True)
        verify()
    except BaseException as exc:
        for signum in handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            _terminate_process_group(child)
        except Exception as cleanup:
            status["cleanup_error"] = f"{type(cleanup).__name__}: {cleanup}"
        if status["jobs"] and status["jobs"][-1]["status"] == "running":
            status["jobs"][-1].update(status="failed", finished_at=queue.now())
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}", finished_at=queue.now())
        save()
        print(status["error"], file=sys.stderr, flush=True)
        return 1
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)
    status.update(status="complete", stage="complete", finished_at=queue.now())
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
