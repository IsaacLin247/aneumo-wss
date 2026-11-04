"""Persist the declared queue continuation and run analysis only after completion."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.run_parent_queue import _source_hashes, read, sha


def _terminate_process_group(child, grace_seconds=10):
    """Stop descendants even when their session leader has already exited."""
    if child is None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    deadline = time.monotonic() + grace_seconds
    while True:
        # Reap our direct child, but use group existence to track descendants.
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--amendment", required=True, type=Path)
    args = parser.parse_args(argv)
    output, amendment_path = args.output_root.resolve(), args.amendment.resolve()
    amendment = read(amendment_path)
    old = Path(amendment["source_queue"])
    metadata = ROOT / "benchmarks/parent_active_mesh_20261004"
    manifest, protocol, diversity = [metadata / name for name in
        ("main_manifest.json", "protocol.json", "diversity_plan.json")]
    gates = old.parent / "gates.json"
    if output.exists() or output.is_relative_to(old) or old.is_relative_to(output):
        raise ValueError("Supervisor output must be new and separate from original evidence")
    frozen_sources = _source_hashes(ROOT)
    frozen_inputs = {str(path): sha(path) for path in
        (amendment_path, manifest, protocol, diversity, gates, Path(__file__))}
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    status = {"status": "starting", "started_at": datetime.now(timezone.utc).isoformat(),
              "test_evaluations": 0, "amendment_sha256": sha(amendment_path),
              "source_queue": str(old), "jobs": []}
    started = time.monotonic()
    child = None

    def save():
        status.update(heartbeat_at=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.monotonic() - started)
        path = output / "continuation_status.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)

    def verify():
        if _source_hashes(ROOT) != frozen_sources:
            raise RuntimeError("Frozen sources changed during continuation")
        if any(sha(path) != digest for path, digest in frozen_inputs.items()):
            raise RuntimeError("Frozen continuation input changed")

    (output / "supervisor_frozen_inputs.json").write_text(json.dumps(
        {"source_sha256": frozen_sources, "input_sha256": frozen_inputs}, indent=2) + "\n")
    commands = [
        ("queue", [sys.executable, "-u", str(ROOT / "scripts/run_parent_queue.py"),
            "--manifest", str(manifest), "--protocol", str(protocol), "--gates", str(gates),
            "--diversity-plan", str(diversity), "--output-root", str(output / "queue"),
            "--continue-from", str(old), "--continuation-amendment", str(amendment_path)]),
        ("analysis", [sys.executable, "-u", str(ROOT / "scripts/analyze_parent_queue.py"),
            "--queue-root", str(output / "queue"), "--output-dir", str(output / "analysis")]),
    ]
    save()
    previous_handlers = {signum: signal.getsignal(signum)
                         for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, _raise_termination)
    try:
        for name, command in commands:
            verify()
            job = {"name": name, "command": command, "status": "running",
                   "started_at": datetime.now(timezone.utc).isoformat()}
            status.update(status="running")
            status["jobs"].append(job)
            save()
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
            completion = read(output / ("queue/status.json" if name == "queue" else "analysis/summary.json"))
            if completion.get("status" if name == "queue" else "analysis_status") != "complete":
                raise RuntimeError(f"{name} exited without validated completion")
            job.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
            save()
    except BaseException as exc:
        # Repeated termination requests must not interrupt process cleanup or
        # the final atomic status write. Restore the caller's handlers below.
        for signum in previous_handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            _terminate_process_group(child)
        except Exception as cleanup_exc:
            status["cleanup_error"] = f"{type(cleanup_exc).__name__}: {cleanup_exc}"
        if status["jobs"] and status["jobs"][-1]["status"] == "running":
            status["jobs"][-1]["status"] = "failed"
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}",
                      finished_at=datetime.now(timezone.utc).isoformat())
        save()
        print(status["error"], file=sys.stderr, flush=True)
        return 1
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    status.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
