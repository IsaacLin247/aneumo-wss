"""Bounded local backup of completed replication jobs, including actual weights.

Run on the workstation. No remote changes; never copy an active run as completed.
Saved artifact hashes must match the remote queue's completion inventory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True, type=int)
    p.add_argument("--identity", required=True)
    p.add_argument("--remote-root", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--max-hours", type=float, default=36)
    args = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_.@-]+", args.host):
        raise ValueError("Invalid SSH host")
    remote = args.remote_root.rstrip("/")
    local = args.output.resolve()
    local.mkdir(parents=True, exist_ok=True)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-p", str(args.port), "-i", args.identity]
    copied, start = {}, time.monotonic()
    def sync(path, dest, filters=()):
        dest.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-az", "--timeout=120", "-e", shlex.join(ssh), *filters,
                        f"{args.host}:{remote}/{path}", str(dest)+"/"], check=True, timeout=600)
    while time.monotonic()-start < args.max_hours*3600:
        try:
            sync("", local, ("--include=/*.json", "--include=/*.md", "--include=/configs/",
                              "--include=/configs/***", "--include=/logs/", "--include=/logs/***", "--exclude=*"))
            status = json.loads((local/"status.json").read_text())
            inventory_path = local/"completed_artifact_hashes.json"
            inventories = json.loads(inventory_path.read_text()) if inventory_path.exists() else {}
            for job in status["jobs"]:
                name = job["name"]
                if job["status"] != "complete" or name in copied:
                    continue
                if not re.fullmatch(r"fold[0-3]_(baseline|rep[1-3]_(wide|narrow))", name):
                    raise ValueError("Unexpected job path")
                for relative in (name, "preflights/"+name, "diagnostics/"+name):
                    expected = inventories[relative]
                    target = local/relative
                    sync(relative+"/", target)
                    observed = {str(f.relative_to(target)): digest(f) for f in target.rglob("*") if f.is_file()}
                    if observed != expected:
                        raise ValueError("Backup checksum mismatch: "+relative)
                copied[name] = {"verified_at_unix": time.time(), "best.pt": digest(local/name/"best.pt"),
                                "last.pt": digest(local/name/"last.pt")}
            report = {"status": "complete" if status["status"] == "complete" and len(copied)==28 else "watching",
                      "remote_status": status["status"], "verified_completed_runs": copied,
                      "checked_at_unix": time.time(), "test_evaluations": 0}
            (local/"backup_verification.json").write_text(json.dumps(report,indent=2)+"\n")
            print(json.dumps({"remote":status["status"],"backed_up":len(copied),"time":time.time()}),flush=True)
            if report["status"] == "complete" or status["status"] == "halted":
                return
        except Exception as exc:
            print(f"Backup pending: {type(exc).__name__}: {exc}",flush=True)
        time.sleep(300)
    raise SystemExit("Backup time limit reached; inspect remote status")


if __name__ == "__main__":
    main()
