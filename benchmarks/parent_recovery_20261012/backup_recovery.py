"""Read-only recovery backups with explicit halt, transfer and deadline states.

Run locally, with a new output directory or the same directory used previously
for this exact remote root. Completed directories are immutable once copied and
must match the queue's complete file inventory, including best.pt and last.pt.
Failed-run copies are preserved separately and never count as verified results.
No checkpoints are deserialized and no SSH command changes remote files.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
import uuid


POLL_SECONDS = 300
MAX_HOURS = 36
JOB_NAMES = {f"fold{fold}_{suffix}" for fold in range(4)
             for suffix in ["baseline", *[f"rep{rep}_{arm}" for rep in range(1, 4)
                                         for arm in ("wide", "narrow")]]}
REQUIRED_RUN_FILES = {"best.pt", "last.pt", "config.json", "result.json", "run_metadata.json"}
METADATA_FILTERS = ("--include=/*.json", "--include=/*.md", "--include=/configs/",
                    "--include=/configs/***", "--include=/logs/", "--include=/logs/***", "--exclude=*")


class WatchInterrupted(BaseException):
    """A service stop must leave an explicit terminal watcher state."""


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def relative_path(value):
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("Invalid artifact path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in value.split("/")):
        raise ValueError("Artifact path must be canonical and relative")
    return path


def validate_inventory(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("Missing or empty completed-artifact inventory")
    for name, checksum in value.items():
        relative_path(name)
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Invalid completed-artifact checksum")
    return value


def tree_inventory(directory):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Artifact directory is missing or a symlink")
    entries = sorted(directory.rglob("*"))
    # Check everything before reading any file, including links to outside data.
    if any(path.is_symlink() or not (path.is_dir() or path.is_file()) for path in entries):
        raise ValueError("Symlinks and special files are prohibited in backups")
    return {path.relative_to(directory).as_posix(): digest(path)
            for path in entries if path.is_file()}


def atomic_json(path, value):
    if path.is_symlink():
        raise ValueError("Refusing a symlink output")
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def validate_status(status):
    if not isinstance(status, dict) or status.get("status") not in {"starting", "running", "halted", "complete"}:
        raise ValueError("Unknown remote queue state")
    jobs = status.get("jobs")
    if (not isinstance(jobs, list) or len(jobs) != 28
            or any(not isinstance(job, dict) for job in jobs)
            or {job.get("name") for job in jobs} != JOB_NAMES):
        raise ValueError("Expected exactly the frozen 28 unique jobs")
    allowed = {"queued", "running", "complete", "failed", "not_run_after_failure"}
    if any(job.get("status") not in allowed for job in jobs):
        raise ValueError("Unknown job state")
    if status.get("active_job") is not None and status["active_job"] not in JOB_NAMES:
        raise ValueError("Unexpected active-job path")
    complete = sum(job["status"] == "complete" for job in jobs)
    if status.get("completed_jobs") != complete:
        raise ValueError("Remote completion count disagrees with jobs")
    if status["status"] == "complete" and complete != 28:
        raise ValueError("Remote queue claims completion with unfinished jobs")
    return status


class BackupWatcher:
    def __init__(self, *, host, port, identity, remote_root, output, max_hours=MAX_HOURS,
                 runner=subprocess.run, sleep=time.sleep, clock=time.monotonic):
        if not re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9_.-]*", host):
            raise ValueError("Invalid SSH host")
        if not isinstance(port, int) or not 1 <= port <= 65535:
            raise ValueError("Invalid SSH port")
        if (not isinstance(remote_root, str) or not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote_root)
                or ".." in remote_root.split("/") or "." in remote_root.split("/")
                or str(PurePosixPath(remote_root)) != remote_root.rstrip("/")):
            raise ValueError("Remote root must be a canonical absolute path without shell syntax")
        if not math.isfinite(max_hours) or not 0 < max_hours <= MAX_HOURS:
            raise ValueError("max-hours must be greater than zero and at most 36")
        if Path(output).is_symlink():
            raise ValueError("Backup output cannot be a symlink")
        self.host, self.port, self.remote_root = host, port, remote_root.rstrip("/")
        self.output = Path(output).expanduser().resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.runner, self.sleep, self.clock = runner, sleep, clock
        self.deadline = clock() + max_hours * 3600
        self.ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
                    "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
                    "-p", str(port), "-i", str(Path(identity).expanduser().resolve())]
        self.verified, self.remote_status = {}, None
        self._local(".staging").mkdir(exist_ok=True)
        binding = {"host": host, "port": port, "remote_root": self.remote_root}
        path = self._local("backup_source.json")
        if path.exists():
            if json.loads(path.read_text()) != binding:
                raise ValueError("Output belongs to a different remote queue; use a new directory")
        else:
            atomic_json(path, binding)

    def _local(self, relative):
        path = self.output.joinpath(*relative_path(relative).parts)
        for current in [path, *path.parents]:
            if current == self.output:
                break
            if current.is_symlink():
                raise ValueError("Symlink in backup destination")
        if not path.resolve().is_relative_to(self.output):
            raise ValueError("Backup destination escapes output root")
        return path

    def event(self, kind, **values):
        with self._local("backup_events.jsonl").open("a") as stream:
            stream.write(json.dumps({"time_unix": time.time(), "kind": kind, **values}, sort_keys=True) + "\n")

    def sync(self, relative, destination, filters=()):
        if relative:
            relative_path(relative)
        destination.mkdir(parents=True, exist_ok=True)
        source = f"{self.host}:{self.remote_root}/" + (relative + "/" if relative else "")
        command = ["rsync", "-az", "--protect-args", "--timeout=120", "-e", shlex.join(self.ssh),
                   *filters, "--", source, str(destination) + "/"]
        for attempt in range(1, 4):
            remaining = self.deadline - self.clock()
            if remaining <= 0:
                raise TimeoutError("Backup deadline reached during transfer")
            try:
                self.runner(command, check=True, capture_output=True, text=True, timeout=min(600, remaining))
                return
            except (subprocess.SubprocessError, OSError) as exc:
                detail = getattr(exc, "stderr", None) or str(exc)
                if isinstance(detail, bytes):
                    detail = detail.decode(errors="replace")
                self.event("transfer_error", relative=relative, attempt=attempt,
                           error_type=type(exc).__name__, error=detail[-4000:])
                if attempt == 3:
                    raise
                self.sleep(min(2 ** attempt, max(0, self.deadline - self.clock())))

    def _metadata(self):
        staging = Path(tempfile.mkdtemp(prefix="metadata_", dir=self._local(".staging")))
        self.sync("", staging, METADATA_FILTERS)
        tree_inventory(staging)
        status = validate_status(json.loads((staging / "status.json").read_text()))
        target = self._local("remote_metadata")
        old = None
        if target.exists():
            old = self._local(".staging") / ("previous_metadata_" + uuid.uuid4().hex)
            target.rename(old)
        staging.rename(target)
        if old is not None:
            shutil.rmtree(old)
        self.remote_status = status
        # Persist the observed halt before checking completion inventories, so a
        # malformed index cannot hide the halt or prevent failed-weight rescue.
        inventory_file = target / "completed_artifact_hashes.json"
        inventories = json.loads(inventory_file.read_text()) if inventory_file.exists() else {}
        if not isinstance(inventories, dict):
            raise ValueError("Invalid completed inventory index")
        allowed = {relative for name in JOB_NAMES for relative in (name, "preflights/" + name, "diagnostics/" + name)}
        for relative, inventory in inventories.items():
            if relative not in allowed:
                raise ValueError("Unexpected completed-artifact directory")
            validate_inventory(inventory)
        return status, inventories

    def _completed(self, name, inventories):
        for relative in (name, "preflights/" + name, "diagnostics/" + name):
            expected = validate_inventory(inventories.get(relative))
            if relative == name and not REQUIRED_RUN_FILES <= expected.keys():
                raise ValueError("Completed inventory must include both weights, config, result and run metadata")
            target = self._local(relative)
            if target.exists():
                if tree_inventory(target) != expected:
                    raise ValueError("Existing backup differs from completion inventory; preserved without overwrite: " + relative)
            else:
                staging = Path(tempfile.mkdtemp(prefix=name + "_", dir=self._local(".staging")))
                self.sync(relative, staging)
                if tree_inventory(staging) != expected:
                    raise ValueError("Copied backup checksum mismatch; unverified staging preserved: " + relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                staging.rename(target)
        self.verified[name] = {"verified_at_unix": time.time(),
            "best.pt": digest(self._local(name + "/best.pt")),
            "last.pt": digest(self._local(name + "/last.pt")),
            "artifact_directories_verified": [name, "preflights/" + name, "diagnostics/" + name]}

    def _failed(self, status):
        target = self._local("failed_attempts") / (time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8])
        target.mkdir(parents=True)
        shutil.copytree(self._local("remote_metadata"), target / "remote_metadata")
        names = {job["name"] for job in status["jobs"] if job["status"] in {"failed", "running"}}
        if status.get("active_job"):
            names.add(status["active_job"])
        report = {"classification": "failed_or_incomplete_unverified", "remote_status": "halted",
                  "remote_error": status.get("error"), "counts_as_completed": False,
                  "claim": "Local checksums establish copied bytes only; no completed-run, final-iteration or optimizer-update claim",
                  "artifacts": {}, "missing_or_transfer_failed": []}
        for name in sorted(names):
            for relative in (name, "preflights/" + name, "diagnostics/" + name):
                destination = target / relative
                try:
                    self.sync(relative, destination)
                    report["artifacts"][relative] = {"classification": "unverified_failed_attempt",
                        "local_sha256": tree_inventory(destination), "completion_inventory_verified": False}
                except Exception as exc:
                    report["missing_or_transfer_failed"].append({"path": relative, "error": f"{type(exc).__name__}: {exc}",
                        "partial_copy_may_exist": destination.exists()})
                    self.event("failed_artifact_unavailable", relative=relative, error=str(exc))
        atomic_json(target / "failed_artifact_verification.json", report)
        self.event("halt_evidence_saved", directory=str(target), missing=len(report["missing_or_transfer_failed"]))
        return {"directory": str(target), **report}

    def report(self, state, *, error=None, failure_evidence=None, once=False):
        status = self.remote_status
        report = {"status": state, "remote_status": status["status"] if status else None,
            "remote_error": status.get("error") if status else None,
            "active_job": status.get("active_job") if status else None,
            "verified_completed_runs": self.verified, "verified_completed_count": len(self.verified),
            "expected_completed_runs": 28, "checked_at_unix": time.time(), "once": once,
            "backup_error": error, "failure_evidence": failure_evidence,
            "remote_metadata_directory": str(self._local("remote_metadata")),
            "event_log": str(self._local("backup_events.jsonl")),
            "test_evaluations_performed_by_backup": 0,
            "next_action": {"halted": "Queue halted. Inspect remote_error, saved logs and failed-attempt evidence; training was not restarted.",
                "backup_error": "Backup failed. Inspect event log, SSH reachability, inventories and disk space; completed copies were not overwritten.",
                "timed_out": "Backup deadline reached. Inspect queue and arrange a new bounded watcher if needed.",
                "interrupted": "Backup watcher stopped. Inspect remote queue and restart this watcher if still needed.",
                "snapshot": "One synchronization finished; this process will not continue watching.",
                "watching": "Next synchronization in 300 seconds.",
                "complete": "All 28 completed runs, including best.pt and last.pt, are backed up and hash verified."}[state]}
        atomic_json(self._local("backup_verification.json"), report)
        print(json.dumps({"status": state, "remote": report["remote_status"], "verified": len(self.verified),
                          "error": error, "next_action": report["next_action"]}), flush=True)
        return report

    def once(self, *, single=False):
        status, inventories = self._metadata()
        errors = []
        for job in status["jobs"]:
            if job["status"] == "complete":
                try:
                    self._completed(job["name"], inventories)
                except Exception as exc:
                    self.verified.pop(job["name"], None)
                    errors.append(f"{job['name']}: {type(exc).__name__}: {exc}")
                    self.event("completed_backup_error", job=job["name"], error=errors[-1])
        evidence = self._failed(status) if status["status"] == "halted" else None
        if status["status"] == "halted":
            state = "halted"
        elif errors:
            state = "backup_error"
        elif status["status"] == "complete" and len(self.verified) == 28:
            state = "complete"
        else:
            state = "snapshot" if single else "watching"
        return self.report(state, error="; ".join(errors) or None, failure_evidence=evidence, once=single)

    def run(self, *, once=False):
        self.event("watcher_started", once=once, remote_root=self.remote_root)
        try:
            while self.clock() < self.deadline:
                try:
                    report = self.once(single=once)
                except Exception as exc:
                    self.event("poll_error", error_type=type(exc).__name__, error=str(exc))
                    state = "halted" if self.remote_status and self.remote_status["status"] == "halted" else "backup_error"
                    evidence, error = None, f"{type(exc).__name__}: {exc}"
                    if state == "halted":
                        try:
                            evidence = self._failed(self.remote_status)
                        except Exception as failure:
                            error += f"; failed-attempt rescue: {type(failure).__name__}: {failure}"
                            self.event("failed_attempt_rescue_error", error=str(failure))
                    report = self.report(state, error=error, failure_evidence=evidence, once=once)
                if report["status"] in {"complete", "halted"} or once:
                    return report
                self.sleep(min(POLL_SECONDS, max(0, self.deadline - self.clock())))
            return self.report("timed_out")
        except (KeyboardInterrupt, WatchInterrupted):
            self.event("watcher_interrupted")
            return self.report("interrupted")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "identity", "remote-root", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--max-hours", type=float, default=MAX_HOURS)
    parser.add_argument("--once", action="store_true", help="Synchronize once without a five-minute polling wait")
    args = vars(parser.parse_args(argv))
    single = args.pop("once")
    watcher = BackupWatcher(**args)
    def stop(signum, frame):
        raise WatchInterrupted(f"Received signal {signum}")
    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        report = watcher.run(once=single)
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    return {"complete": 0, "snapshot": 0, "halted": 2, "backup_error": 1, "timed_out": 3, "interrupted": 130}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
