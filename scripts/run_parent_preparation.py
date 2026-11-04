"""Acquire the frozen public cohort, repair its domain, audit, and train once.

Run inside the isolated checkout under a durable terminal session. Every stage
stops on failure. Existing dataset outputs are refused; only the frozen source
plans and cumulative native-volume network budget may already exist.
"""
import argparse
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def frozen_sources(repo):
    paths = [*sorted((repo / "src").rglob("*.py")), *sorted((repo / "scripts").rglob("*.py")),
             *sorted((repo / "configs").glob("*.yaml")),
             repo / "benchmarks/ancestry_recovery_20261004/fetch_selected_npy.py"]
    return {str(path.relative_to(repo)): sha(path) for path in paths}


def pipeline(repo, preprocessing_python, training_python, output):
    """Return paths, frozen metadata inputs and ordered explicit subprocess argv."""
    ancestry = repo / "benchmarks/ancestry_recovery_20261004"
    old = repo / "benchmarks/parent_stage_20261004"
    active = repo / "benchmarks/parent_active_mesh_20261004"
    data = repo / "data/ancestry30_20261004"
    raw, native, working = data / "raw", data / "native_volume", data / "working_set_active_mesh"
    context = data / "acquisition_context"
    diversity = repo / "data/parent_diversity_active_mesh_20261004"
    paths = {"ancestry": ancestry, "old": old, "active": active, "data": data, "raw": raw,
             "native": native, "working": working, "context": context, "diversity": diversity}
    inputs = [ancestry / name for name in ("provisional_acquisition_plan.json", "wall_vtp_acquisition_plan.json",
               "inlet_vtp_acquisition_plan.json", "parents_selected_90.csv", "parent_split_18_6_6.json")]
    inputs += sorted(ancestry.glob("archive_*_directory.json"))
    inputs += [old / "main_manifest.json", old / "diversity_plan.json", old / "data_audit_volume_acquisition_plan.json",
               active / "protocol.json"]
    commands = []
    for kind, budget, report in (("npy", 600, "raw"), ("wall-vtp", 128, "wall"), ("inlet-vtp", 64, "inlet")):
        commands.append(("acquire_" + report, [preprocessing_python, "-u", str(ancestry / "fetch_selected_npy.py"),
                         "--output-root", str(raw), "--kind", kind, "--max-network-bytes", str(budget * 1024**2)],
                         data / (report + "_acquisition_manifest.json")))
    commands.append(("acquire_native_volume", [preprocessing_python, "-u", str(repo / "scripts/audit_parent_training_data.py"),
        "--manifest", str(old / "main_manifest.json"), "--working-set", str(context), "--raw-root", str(raw),
        "--output-dir", str(old), "--fetch-volume-cohort-only", "--native-volume-root", str(native)],
        old / "data_audit_volume_acquisition.json"))
    commands.append(("prepare_active_volume", [preprocessing_python, "-u", str(repo / "scripts/prepare_active_volume_dataset.py"),
        "--raw-root", str(raw), "--native-volume-root", str(native), "--output-root", str(working),
        "--selection-plan", str(ancestry / "provisional_acquisition_plan.json"),
        "--parent-map", str(ancestry / "parents_selected_90.csv"),
        "--volume-plan", str(old / "data_audit_volume_acquisition_plan.json"),
        "--volume-acquisition", str(old / "data_audit_volume_acquisition.json")], working / "preprocessing_manifest.json"))
    commands.append(("bind_unchanged_parent_roles", [preprocessing_python, "-u", str(repo / "scripts/prepare_parent_stage.py"),
        "--working-set", str(working), "--metadata-dir", str(active), "--diversity-data", str(diversity),
        "--original-manifest", str(old / "main_manifest.json"), "--parent-map", str(ancestry / "parents_selected_90.csv"),
        "--split-json", str(ancestry / "parent_split_18_6_6.json"), "--original-diversity-plan", str(old / "diversity_plan.json")],
        active / "main_manifest.json"))
    commands.append(("audit_active_training_data", [preprocessing_python, "-u", str(repo / "scripts/audit_parent_training_data.py"),
        "--manifest", str(active / "main_manifest.json"), "--working-set", str(working), "--raw-root", str(raw),
        "--output-dir", str(active), "--native-volume-root", str(native)], active / "data_audit.json"))
    commands.append(("gates_and_training", [training_python, "-u", str(repo / "scripts/run_parent_stage.py"),
        "--manifest", str(active / "main_manifest.json"), "--protocol", str(active / "protocol.json"),
        "--data-audit", str(active / "data_audit.json"), "--diversity-plan", str(active / "diversity_plan.json"),
        "--output-root", str(output / "experiment")], output / "experiment/stage_status.json"))
    return paths, inputs, commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessing-python", required=True)
    parser.add_argument("--training-python", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    args = parser.parse_args(argv)
    # Keep the venv's executable path: resolving its symlink bypasses the venv.
    executables = [os.path.abspath(os.path.expanduser(value)) for value in
                   (args.preprocessing_python, args.training_python)]
    if any(not Path(path).is_file() or not os.access(path, os.X_OK) for path in executables):
        raise ValueError("Both Python executable paths must exist and be executable")
    output = args.output_root.expanduser().resolve()
    paths, input_paths, commands = pipeline(ROOT, *executables, output)
    if output.exists() or output.is_relative_to(paths["data"]):
        raise FileExistsError("Preparation output must be a new directory outside the dataset")
    for name in ("raw", "native", "working", "context", "diversity"):
        if paths[name].exists():
            raise FileExistsError(f"Fresh isolated checkout requires absent {name} output: {paths[name]}")
    forbidden = [paths["active"] / name for name in ("main_manifest.json", "diversity_plan.json", "data_audit.json")]
    forbidden += [paths["data"] / (name + "_acquisition_manifest.json") for name in ("raw", "wall", "inlet")]
    forbidden.append(paths["old"] / "data_audit_volume_acquisition.json")
    if any(path.exists() for path in forbidden):
        raise FileExistsError("Preparation would overwrite an existing acquisition, audit, or manifest")
    sources = frozen_sources(ROOT)
    inputs = {str(path.relative_to(ROOT)): sha(path) for path in input_paths}
    if not any(name.startswith("benchmarks/ancestry_recovery_20261004/archive_") for name in inputs):
        raise ValueError("Frozen archive directory metadata is missing")
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    write(output / "frozen_sources.json", sources)
    write(output / "frozen_inputs.json", inputs)
    write(output / "phase_plan.json", [{"phase": name, "command": command, "artifact": str(artifact)}
                                        for name, command, artifact in commands])
    budget = paths["old"] / "data_audit_volume_network_budget.json"
    if budget.exists():
        write(output / "initial_native_network_budget.json", read(budget))
    status = {"status": "running", "started_at": now(), "phases": [], "test_evaluations": 0,
              "preprocessing_python": executables[0], "training_python": executables[1]}
    start = time.monotonic()

    def save():
        status.update(heartbeat_at=now(), elapsed_seconds=time.monotonic() - start)
        write(output / "preparation_status.json", status)

    def verify():
        if frozen_sources(ROOT) != sources:
            raise RuntimeError("Frozen source/configuration changed during preparation")
        if any(sha(ROOT / path) != digest for path, digest in inputs.items()):
            raise RuntimeError("Frozen plan/protocol/ancestry metadata changed during preparation")

    save()
    child = None
    try:
        (paths["context"] / "sources").mkdir(parents=True, exist_ok=False)
        with (paths["context"] / "sources/provisional_acquisition_plan.json").open("xb") as stream:
            stream.write((paths["ancestry"] / "provisional_acquisition_plan.json").read_bytes())
        for name, command, artifact in commands:
            verify()
            phase = {"phase": name, "status": "running", "started_at": now(), "command": command,
                     "artifact": str(artifact), "log": str(output / "logs" / f"{name}.log")}
            status["phases"].append(phase)
            status["current_phase"] = name
            save()
            phase_start = time.monotonic()
            print(f"{now()} START {name}", flush=True)
            with Path(phase["log"]).open("xb") as log:
                child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
                phase["pid"] = child.pid
                save()
                while True:
                    try:
                        phase["exit_code"] = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        phase["elapsed_seconds"] = time.monotonic() - phase_start
                        save()
            phase.update(finished_at=now(), elapsed_seconds=time.monotonic() - phase_start)
            if phase["exit_code"]:
                raise RuntimeError(f"{name} exited {phase['exit_code']}; inspect {phase['log']}")
            verify()
            result = read(artifact)
            if name.startswith("acquire_") or name == "prepare_active_volume":
                if result.get("complete") is not True or result.get("failures"):
                    raise RuntimeError(f"{name} returned an incomplete source/preprocessing report")
            if name == "audit_active_training_data" and (result.get("passed") is not True
                    or result.get("physical_volume_domain_validated") is not True):
                raise RuntimeError("Active training-data audit failed; GPU gates and training will not start")
            if name == "gates_and_training" and result.get("status") != "complete":
                raise RuntimeError("GPU gates/training stage did not complete")
            phase.update(status="complete", artifact_sha256=sha(artifact))
            save()
            print(f"{now()} COMPLETE {name}", flush=True)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        if status["phases"] and status["phases"][-1]["status"] == "running":
            status["phases"][-1].update(status="failed", finished_at=now())
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}", finished_at=now())
        save()
        print(status["error"], file=sys.stderr, flush=True)
        return 1
    status.update(status="complete", finished_at=now())
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
