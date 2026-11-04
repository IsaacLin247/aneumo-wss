"""Run a bounded diagnostic comparison sequentially on one GPU.

Launch inside tmux or another persistent process supervisor. Status and each
child's output are saved under a new output root. No final test is evaluated.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--cluster-split", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--condition", default="0.001")
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--n-sensors", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--arms", nargs="+", choices=["retrieval", "plain", "boundary", "abgatr"],
                        default=["retrieval", "plain", "boundary", "abgatr"])
    args = parser.parse_args()
    if len(args.arms) != len(set(args.arms)):
        parser.error("Duplicate comparison arms are not allowed")
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    logs = root / "logs"
    logs.mkdir()
    status = {"scope": "two_cluster_validation_pilot", "ancestry": "unverified",
              "independent_test_set": False, "status": "running", "pid": os.getpid(),
              "started_at": now(), "python": sys.executable,
              "output_root": str(root), "jobs": []}

    def save():
        temp = root / "status.json.tmp"
        temp.write_text(json.dumps(status, indent=2) + "\n")
        temp.replace(root / "status.json")

    runner = Path(__file__).resolve().with_name("run_cluster_pilot.py")
    for arm in args.arms:
        command = [sys.executable, "-u", str(runner),
                   "--dataset-root", str(Path(args.dataset_root).resolve()),
                   "--cluster-split", str(Path(args.cluster_split).resolve()),
                   "--condition", args.condition, "--device", args.device,
                   "--model", "transolver" if arm in ("plain", "boundary") else arm,
                   "--iters", str(args.iters), "--eval-every", str(args.eval_every),
                   "--n-sensors", str(args.n_sensors), "--seed", str(args.seed),
                   "--run-dir", str(root / arm)]
        if arm == "boundary":
            command.append("--boundary-features")
        status["jobs"].append({"arm": arm, "status": "queued", "command": command,
                               "log": str(logs / f"{arm}.log")})
    save()
    for job in status["jobs"]:
        job.update(status="running", started_at=now())
        save()
        print(f"{now()} START {job['arm']}", flush=True)
        try:
            with open(job["log"], "xb") as log:
                child = subprocess.Popen(job["command"], stdout=log, stderr=subprocess.STDOUT)
                job["pid"] = child.pid
                save()
                code = child.wait()
            job.update(status="complete" if code == 0 else "failed", exit_code=code)
        except Exception as exc:
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        job["finished_at"] = now()
        save()
        print(f"{now()} {job['status'].upper()} {job['arm']}", flush=True)
    status.update(status="complete" if all(j["status"] == "complete" for j in status["jobs"])
                  else "completed_with_failures", finished_at=now())
    save()
    return 0 if status["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
