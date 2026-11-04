"""Run disposable GPU/fit gates, then the frozen parent-development queue.

Every output directory is new. A failed technical gate stops the stage, even
when the fitting subprocess exits cleanly. No test evaluation or retry occurs.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_parent_queue import ARMS, _source_hashes, _validate_protocol, sha
from src.benchmark import load_benchmark


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "protocol", "data-audit", "diversity-plan", "output-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    manifest_path, protocol, audit, diversity, root = [p.resolve() for p in
        (args.manifest, args.protocol, args.data_audit, args.diversity_plan, args.output_root)]
    manifest = load_benchmark(manifest_path)
    _validate_protocol(read(protocol))
    report = read(audit)
    if (report.get("passed") is not True
            or report.get("physical_volume_domain_validated") is not True
            or report.get("manifest_sha256") != sha(manifest_path)
            or report.get("inventory_sha256") != manifest["inventory_sha256"]
            or report.get("partitions_opened") != ["train"]):
        raise ValueError("A passing active-volume training-data audit is required")
    if root.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Stage output must be outside the dataset")
    sources = _source_hashes(ROOT)
    inputs = {str(p): sha(p) for p in (manifest_path, protocol, audit, diversity)}
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    write(root / "stage_frozen_sources.json", sources)
    write(root / "stage_frozen_inputs.json", inputs)
    status = {"status": "running", "started_at": now(), "test_evaluations": 0,
              "manifest_sha256": sha(manifest_path), "jobs": []}
    bundle = {"schema_version": 1, "manifest_sha256": sha(manifest_path),
              "data_audit": str(audit), "preflights": {}, "fit_gates": {}}

    def verify():
        if _source_hashes(ROOT) != sources:
            raise RuntimeError("Source/configuration changed during stage")
        if any(sha(path) != digest for path, digest in inputs.items()):
            raise RuntimeError("Frozen stage input changed")
        if load_benchmark(manifest_path) != manifest:
            raise RuntimeError("Main dataset changed during stage")

    def save():
        status["heartbeat_at"] = now()
        write(root / "stage_status.json", status)

    def run(name, command, gate=None):
        verify()
        job = {"name": name, "command": command, "status": "running", "started_at": now()}
        status["jobs"].append(job)
        save()
        print(f"{now()} START {name}", flush=True)
        try:
            with (root / "logs" / f"{name}.log").open("xb") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                job["pid"] = child.pid
                save()
                while True:
                    try:
                        job["exit_code"] = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        save()
            if job["exit_code"]:
                raise RuntimeError(f"{name} exited {job['exit_code']}; see stage log")
            verify()
            if gate is not None:
                completion = read(gate / "completion.json")
                if completion.get("status") != "complete" or completion.get("passed") is not True:
                    raise RuntimeError(f"{name} did not pass its frozen gate; main training was not started")
            job["status"] = "complete"
        except Exception as exc:
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            job["finished_at"] = now()
            save()
        print(f"{now()} COMPLETE {name}", flush=True)

    save()
    try:
        for category, preflight in (("preflights", True), ("fit_gates", False)):
            for arm in ARMS:
                directory = root / category / arm
                command = [sys.executable, "-u", str(ROOT / "scripts/run_parent_fit_gate.py"),
                           "--manifest", str(manifest_path), "--arm", arm,
                           "--run-dir", str(directory)]
                if preflight:
                    command.append("--preflight")
                run(f"{category}_{arm}", command, directory)
                bundle[category][arm] = str(directory.relative_to(root))
        write(root / "gates.json", bundle)
        run("parent_queue", [sys.executable, "-u", str(ROOT / "scripts/run_parent_queue.py"),
            "--manifest", str(manifest_path), "--protocol", str(protocol),
            "--gates", str(root / "gates.json"), "--diversity-plan", str(diversity),
            "--output-root", str(root / "queue")])
        run("analysis", [sys.executable, "-u", str(ROOT / "scripts/analyze_parent_queue.py"),
            "--queue-root", str(root / "queue"), "--output-dir", str(root / "analysis")])
    except Exception as exc:
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}", finished_at=now())
        save()
        print(status["error"], file=sys.stderr, flush=True)
        return 1
    status.update(status="complete", finished_at=now())
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
