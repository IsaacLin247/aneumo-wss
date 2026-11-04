"""One bounded allocator-only continuation of the halted October 10 replication.

The two complete jobs are imported and independently revalidated. All remaining
jobs start from their original seeds, never from failed/disposable checkpoints.
Scientific sources, configs, data, endpoints and successful-run budgets stay fixed.
"""
import argparse
import copy
import csv
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.parent_replication_20261010 import run_replication as stage
from scripts import run_parent_queue as queue
from scripts import analyze_parent_queue as analysis

ALLOCATOR = "expandable_segments:True"
IMPORTED = ("fold0_baseline", "fold1_baseline")


def helper_sources():
    return {str(p.relative_to(ROOT)): queue.sha(p)
            for p in sorted(Path(__file__).parent.glob("*.py"))}


def require_hashes(values):
    for path, expected in values.items():
        if queue.sha(path) != expected:
            raise RuntimeError(f"Frozen file changed: {path}")


def validate_command(old, new, directory):
    expected = queue._command_at_directory(old, directory)
    if new != expected or "--evaluate-test" in new:
        raise ValueError("Only the training output directory may change")


def validate_output(output, original, probes, manifests):
    """Keep the new output separate from both preserved evidence trees."""
    output, original, probes = [Path(p).resolve() for p in (output, original, probes)]
    roots = (output, original, probes)
    overlapping = any(a.is_relative_to(b) or b.is_relative_to(a)
                      for index, a in enumerate(roots) for b in roots[index + 1:])
    datasets = [Path(m["dataset_root"]).resolve() for m in manifests.values()]
    if (output.exists() or overlapping
            or any(root.is_relative_to(dataset) or dataset.is_relative_to(root)
                   for root in roots for dataset in datasets)):
        raise ValueError("Recovery output must be new; evidence/output roots must not overlap each other or datasets")


def validate_prior_status(status, jobs):
    if (status.get("status") != "halted" or status.get("completed_jobs") != 2
            or status.get("test_evaluations") != 0):
        raise ValueError("Expected the verified two-complete halted queue")
    old = status["jobs"]
    if len(old) != len(jobs) or [j["name"] for j in old] != [j["name"] for j in jobs]:
        raise ValueError("Original job identities differ")
    mutable = {"status", "started_at", "finished_at", "final_parent_macro"}
    for prior, job in zip(old, jobs):
        if {k: v for k, v in prior.items() if k not in mutable} != {
                k: v for k, v in job.items() if k not in mutable}:
            raise ValueError("Original scientific job specification differs")
        expected = "complete" if job["name"] in IMPORTED else (
            "failed" if job["name"] == "fold2_baseline" else "not_run_after_failure")
        if prior["status"] != expected:
            raise ValueError("Unexpected prior job state")
    if sum(j["iters"] for j in jobs if j["name"] not in IMPORTED) != 67500:
        raise ValueError("Recovery budget must equal 67,500 new training updates")


def validate_original_failure(original, status):
    """Admit only the observed early backward OOM, not a later-stage failure."""
    if (status.get("active_job") != "fold2_baseline" or status.get("phase") != "training"
            or status.get("error") != "RuntimeError: training fold2_baseline exited 1; no automatic retry"):
        raise ValueError("Original failure must be the declared fold2 training exit")
    original = Path(original)
    failed = original / "fold2_baseline"
    cfg = queue.read(failed / "config.json")
    if (cfg != queue.read(original / "configs/fold2_baseline.json")
            or cfg.get("train", {}).get("log_every") != 100):
        raise ValueError("Failed-run config or 100-update progress interval changed")
    if (failed / "progress.jsonl").read_text().strip():
        raise ValueError("Original failure has progress records; cannot claim fewer than100 updates")
    with (failed / "log.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1 or rows[0].get("iter") != "0":
        raise ValueError("Original failed run must have only the iteration0 evaluation")
    trace = (original / "logs/training_fold2_baseline.log").read_text()
    tail = trace.rsplit("Traceback (most recent call last):", 1)
    lines = tail[-1].strip().splitlines()
    if (len(tail) != 2 or "src/train_gen.py" not in tail[-1]
            or "loss.backward()" not in tail[-1] or not lines
            or not lines[-1].startswith(("torch.OutOfMemoryError: CUDA out of memory",
                                         "torch.cuda.OutOfMemoryError: CUDA out of memory"))):
        raise ValueError("Original failure is not the recorded CUDA OOM during backward")
    return {"phase": "training_backward", "evaluations": [0],
            "completed_optimizer_updates": {"known": False, "minimum": 0, "maximum": 99}}


def validate_preflight(proof, manifest):
    expected = {r["case_id"] for r in manifest["rows"] if r["partition"] in ("train", "val")}
    if (proof.get("preflight_passed") is not True or proof.get("test_arrays_loaded") != 0
            or proof.get("optimizer_state_discarded") is not True
            or {r["case_id"] for r in proof["selector_coverage"]} != expected):
        raise RuntimeError("Incomplete or invalid cohort preflight")


def record_for(output, job, cfg, manifest, frozen, environment, provenance):
    name = job["name"]
    run = output / name
    cfg_path = output / "configs" / f"{name}.json"
    result, digest = queue._check_result(run, job, cfg, manifest, frozen)
    metadata = queue.read(run / "run_metadata.json")
    if metadata["versions"] != environment["versions"] or metadata["model_provenance"] != provenance:
        raise RuntimeError("Child runtime/model provenance changed")
    selected = analysis._case_metrics(run, manifest, result["val"])
    last = analysis._case_metrics(run, manifest, result["last"]["val"], last=True)
    analysis._curve(run, job, result)
    for kind in ("preflights", "diagnostics"):
        stage.check_worker(output / kind / name, cfg_path, Path(job["manifest"]), frozen)
    proof = queue.read(output / "preflights" / name / "result.json")
    validate_preflight(proof, manifest)
    diagnostic = queue.read(output / "diagnostics" / name / "result.json")
    if (diagnostic["normalizer"] != proof["normalizer"] or diagnostic["test_evaluations"] != 0
            or diagnostic["checkpoint_sha256"] != queue.sha(run / "last.pt")):
        raise RuntimeError("Diagnostic checkpoint/normalizer/test binding failed")
    return {"name": name, "fold": job["fold"], "stage": job["stage"],
        "subset_kind": job.get("subset_kind"), "subset_replicate": job.get("subset_replicate"),
        "selected_parent_errors": selected, "final_parent_errors": last,
        "selected_parent_macro": result["val"]["group_macro"]["vel"],
        "final_parent_macro": result["last"]["val"]["group_macro"]["vel"],
        "final_train_parent_macro": result["last"]["train"]["group_macro"]["vel"],
        "selected_iteration": result["iter"], "sampling_sha256": digest,
        "normalizer": diagnostic["normalizer"], "physical_pooling_radius_m": diagnostic["physical_pooling_radius_m"],
        "final_spatial_parent_macro": diagnostic["final_spatial"]["parent_macro"],
        "wall_s": result["wall_s"], "optimizer_updates": job["iters"]}


def validate_probe_gate(probes, original, frozen):
    # This validation is implemented against the disposable probe's explicit schema.
    from benchmarks.parent_recovery_20261012.probe_gate import validate_recovery_gate
    return validate_recovery_gate(probes, original, frozen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "plan", "probes", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    args.original, args.plan, args.probes, args.output = [p.resolve() for p in
        (args.original, args.plan, args.probes, args.output)]
    if (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") != ALLOCATOR
            or os.environ.get("PYTORCH_ALLOC_CONF")):
        raise ValueError("Launch a fresh process with the approved allocator environment")
    old, output = args.original, args.output
    prior_status = queue.read(old / "status.json")
    stage.validate_protocol(queue.read(old / "protocol.json"))
    jobs, manifests = stage.plan_jobs(args.plan)
    validate_prior_status(prior_status, jobs)
    validate_original_failure(old, prior_status)
    frozen = queue.read(old / "frozen_sources.json")
    environment = queue.read(old / "environment.json")
    provenance = queue.read(old / "model_provenance.json")
    helpers = helper_sources()
    if stage.sources() != frozen or stage.runtime() != environment:
        raise RuntimeError("Original scientific source or dependency environment changed")
    require_hashes(prior_status["core_sha256"])
    old_inputs = queue.read(old / "frozen_input_hashes.json")
    require_hashes(old_inputs)
    if queue.read(old / "frozen_manifests.json") != manifests:
        raise RuntimeError("Original cohorts differ from prepared plan")
    originals = queue.read(old / "frozen_candidates.json")
    old_completed = queue.read(old / "completed_artifact_hashes.json")
    expected_imports = {p for name in IMPORTED for p in (name, f"preflights/{name}", f"diagnostics/{name}")}
    if set(old_completed) != expected_imports:
        raise RuntimeError("Original completed artifact set differs")
    for name, inventory in old_completed.items():
        if queue._artifact_inventory(old / name) != inventory:
            raise RuntimeError("Original completed artifacts changed")
    prior_records = queue.read(old / "completed_records.json")
    rechecked = [record_for(old, j, originals[j["name"]]["config"], manifests[j["manifest"]],
                            frozen, environment, provenance) for j in jobs if j["name"] in IMPORTED]
    if prior_records != rechecked:
        raise RuntimeError("Imported records failed independent recomputation")
    gate = validate_probe_gate(args.probes, old, frozen)
    validate_output(output, old, args.probes, manifests)
    candidates = {}
    for job in jobs:
        cmd = stage.command(output, job)
        validate_command(originals[job["name"]]["command"], cmd, output / job["name"])
        cfg = queue._resolved_config(cmd, manifests[job["manifest"]])
        stage.validate_config(cfg, job)
        if cfg != originals[job["name"]]["config"]:
            raise RuntimeError("Resolved scientific config changed")
        candidates[job["name"]] = {"command": cmd, "config": cfg}
    probe_inventory = queue._artifact_inventory(args.probes)
    old_failure = queue._artifact_inventory(old / "fold2_baseline")
    evidence = {str(old / name): queue.sha(old / name) for name in (
        "status.json", "completed_records.json", "completed_artifact_hashes.json",
        "logs/training_fold2_baseline.log", "preflights/fold2_baseline/result.json")}
    inputs = {**old_inputs, **prior_status["core_sha256"], **evidence, str(args.plan): queue.sha(args.plan)}
    amendment = {"schema_version": 1, "kind": "allocator_only_recovery", "created_at": queue.now(),
        "original": str(old), "original_status_sha256": evidence[str(old / "status.json")],
        "allocator_environment": {"PYTORCH_CUDA_ALLOC_CONF": ALLOCATOR},
        "imported_jobs": list(IMPORTED), "fresh_jobs": [j["name"] for j in jobs if j["name"] not in IMPORTED],
        "original_completed_inventory": old_completed, "original_failed_inventory": old_failure,
        "probe_directory": str(args.probes), "probe_inventory": probe_inventory, "probe_gate": gate,
        "scientific_training_updates": 81000, "imported_training_updates": 13500,
        "new_training_updates": 67500, "original_discarded_preflight_updates": 3,
        "new_discarded_preflight_updates_planned": 26,
        "original_failed_training_updates": {"known": False, "minimum": 0, "maximum": 99},
        "failed_and_probe_weights_used": False, "automatic_retry": False, "test_evaluations": 0,
        "scope": stage.PROTOCOL["claim_scope"],
        "limitation": "Bounded memory and numerical checks do not prove bitwise equality of all future trajectories or guarantee every later allocation fits."}
    if args.check_only:
        print("Recovery checks passed: two verified imports; 26 fresh runs; 67,500 new updates; test evaluations0.")
        return
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "configs", "preflights", "diagnostics"):
        (output / name).mkdir()
    payloads = {"protocol.json": stage.PROTOCOL, "frozen_sources.json": frozen,
        "frozen_recovery_sources.json": helpers, "frozen_manifests.json": manifests,
        "frozen_input_hashes.json": inputs, "frozen_candidates.json": candidates,
        "environment.json": environment, "model_provenance.json": provenance, "amendment.json": amendment}
    for name, value in payloads.items():
        queue.write(output / name, value)
    for job in jobs:
        # Byte preservation also lets original worker completion bindings validate copies.
        shutil.copy2(old / "configs" / f"{job['name']}.json", output / "configs" / f"{job['name']}.json")
    for name in old_completed:
        shutil.copytree(old / name, output / name)
    shutil.copytree(old / "fold2_baseline", output / "prior_failure" / "fold2_baseline")
    shutil.copy2(old / "logs/training_fold2_baseline.log", output / "prior_failure/training_fold2_baseline.log")
    queue.write(output / "prior_failure/README.json", {"status": "failed_unverified_attempt",
        "used_for_initialization": False, "original_training_updates": amendment["original_failed_training_updates"]})
    completed, records = copy.deepcopy(old_completed), copy.deepcopy(rechecked)
    core = {str(p): queue.sha(p) for p in [*(output / "configs").glob("*.json"), *[output/n for n in payloads]]}
    for j in jobs:
        if j["name"] in IMPORTED:
            prior = next(r for r in prior_status["jobs"] if r["name"] == j["name"])
            j.update(prior, recovery_origin="verified_import")
        else:
            j["recovery_origin"] = "fresh_seeded"
    status = {"status": "starting", "started_at": queue.now(), "jobs": jobs, "core_sha256": core,
        "test_evaluations": 0, "training_updates_planned": 81000, "new_training_updates_planned": 67500,
        "completed_jobs": 2, "imported_completed_jobs": 2, "fresh_completed_jobs": 0,
        "discarded_preflight_updates_planned": 26, "discarded_preflight_updates_completed": 0,
        "allocator_environment": amendment["allocator_environment"]}
    child, started = None, time.monotonic()

    def save():
        status.update(heartbeat_at=queue.now(), elapsed_seconds=time.monotonic()-started)
        temp = output / "status.json.tmp"
        queue.write(temp, status)
        temp.replace(output / "status.json")

    def verify():
        if stage.sources() != frozen or helper_sources() != helpers or stage.runtime() != environment:
            raise RuntimeError("Frozen scientific/recovery source or runtime changed")
        require_hashes({**inputs, **core})
        if queue._artifact_inventory(args.probes) != probe_inventory:
            raise RuntimeError("Disposable probe evidence changed")
        if queue._artifact_inventory(old / "fold2_baseline") != old_failure:
            raise RuntimeError("Original failed attempt changed")
        for path, manifest in manifests.items():
            if queue.load_benchmark(path) != manifest:
                raise RuntimeError("Frozen data/cohort changed")
        for name, inventory in old_completed.items():
            if queue._artifact_inventory(old / name) != inventory:
                raise RuntimeError("Original imported artifact changed")
        for name, inventory in completed.items():
            if queue._artifact_inventory(output / name) != inventory:
                raise RuntimeError("Recovery completed artifact changed")

    def launch(label, cmd, job):
        nonlocal child
        if "--evaluate-test" in cmd:
            raise ValueError("Final-test evaluation prohibited")
        status.update(status="running", active_job=job["name"], phase=label)
        save()
        with (output / "logs" / f"{label}_{job['name']}.log").open("xb") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, env=os.environ.copy())
            status["child_pid"] = child.pid
            save()
            while True:
                try:
                    code = child.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    save()
        if code:
            raise RuntimeError(f"{label} {job['name']} exited {code}; no automatic retry")

    def stop(signum, frame):
        raise InterruptedError(f"Received signal {signum}")

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    queue.write(output / "completed_artifact_hashes.json", completed)
    queue.write(output / "completed_records.json", records)
    save()
    try:
        verify()
        for job in jobs:
            if job["name"] in IMPORTED:
                continue
            verify()
            name, manifest = job["name"], manifests[job["manifest"]]
            cfg_path, cfg = output / "configs" / f"{name}.json", candidates[name]["config"]
            job.update(status="running", started_at=queue.now())
            base = [sys.executable, "-u", str(ROOT / "benchmarks/parent_replication_20261010/run_replication.py"),
                    "--config", str(cfg_path), "--manifest", job["manifest"]]
            launch("preflight", base + ["--worker", "preflight", "--output", str(output / "preflights" / name)], job)
            stage.check_worker(output / "preflights" / name, cfg_path, Path(job["manifest"]), frozen)
            validate_preflight(queue.read(output / "preflights" / name / "result.json"), manifest)
            status["discarded_preflight_updates_completed"] += 1
            completed[f"preflights/{name}"] = queue._artifact_inventory(output / "preflights" / name)
            verify()
            launch("training", candidates[name]["command"], job)
            queue._check_result(output / name, job, cfg, manifest, frozen)
            completed[name] = queue._artifact_inventory(output / name)
            verify()
            launch("diagnostics", base + ["--worker", "diagnostics", "--run", str(output / name),
                   "--output", str(output / "diagnostics" / name)], job)
            records.append(record_for(output, job, cfg, manifest, frozen, environment, provenance))
            completed[f"diagnostics/{name}"] = queue._artifact_inventory(output / "diagnostics" / name)
            verify()
            job.update(status="complete", finished_at=queue.now(), final_parent_macro=records[-1]["final_parent_macro"])
            status["completed_jobs"] += 1
            status["fresh_completed_jobs"] += 1
            queue.write(output / "completed_artifact_hashes.json", completed)
            queue.write(output / "completed_records.json", records)
            save()
        summary = stage.summarize(records)
        summary["recovery"] = amendment
        summary["cost"] = {"successful_training_updates": sum(r["optimizer_updates"] for r in records),
            "successful_training_wall_s_all": sum(r["wall_s"] for r in records),
            "successful_training_wall_s_fresh": sum(r["wall_s"] for r in records if r["name"] not in IMPORTED),
            "recovery_elapsed_s_including_checks": time.monotonic()-started,
            "recovery_discarded_preflight_updates": status["discarded_preflight_updates_completed"]}
        queue.write(output / "summary.json", summary)
        (output / "summary.md").write_text("Completed28-run development replication; two verified imports and26 fresh runs. Final-test evaluations:0.\n\n" +
            "\n".join(f"- {n}: {100*summary['primary'][n]:.2f}%" for n in ("baseline_final", "wide_final", "narrow_final")) +
            f"\n\nPrespecified development gate: {summary['coverage_gate']['promising']}.\n\n" + "\n".join(summary["limitations"]) + "\n")
        status.update(status="complete", phase="complete", active_job=None, finished_at=queue.now())
        save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
        for job in jobs:
            if job["status"] == "running":
                job["status"] = "failed"
            elif job["status"] == "queued":
                job["status"] = "not_run_after_failure"
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}", finished_at=queue.now())
        save()
        raise


if __name__ == "__main__":
    main()
