"""Frozen three-seed geometry-anchor baseline, then matched inlet normalization.

Both phases start fresh. The second phase starts only after a complete verified
global baseline summary, regardless of its accuracy. Learning rate, training
queries, architecture, ancestry split and budgets remain fixed across phases.
"""
import argparse
import copy
import inspect
import json
import math
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import run_parent_queue as queue
from scripts import analyze_parent_queue as analysis
from benchmarks.parent_followup_20261007 import run_matched_lr as historical

SEEDS = [2345, 3456, 4567]
LR = .0003
PHASES = ["global", "persample"]
GATE = {"relative_reduction": .1, "minimum_validation_parents_improved": 4,
        "confirmation_seeds_favorable": 3}
REQUIRED = {"schema_version": 1, "kind": "abgatr_geometry_anchor_then_normalization",
    "frozen_before_training": True, "condition": "0.001", "confirmation_seeds": SEEDS,
    "learning_rate": LR, "iters": 6750, "eval_every": 450, "log_every": 100,
    "supervised_interior_points": 4096, "targets": "velocity", "input_context": "sampled",
    "centroid_mode": "sampled", "geometry_cache": True, "augmentation": False, "physics_weight": 0,
    "pooling_neighbors": "nearest32_radius", "eval_anchor_policy": "geometry_fps", "stages": PHASES,
    "initialization": "fresh_seeded", "auto_persample_after_verified_global_summary": True,
    "learning_rate_screen": False, "fitting_gate_updates": 0, "retry": False,
    "test_evaluations": 0, "normalization_gate": GATE}


def _validate_protocol(protocol):
    for key, expected in REQUIRED.items():
        if (protocol.get(key) != expected or type(expected) in (int, bool)
                and type(protocol.get(key)) is not type(expected)):
            raise ValueError(f"Frozen geometry/normalization protocol requires {key}={expected!r}")
    if not isinstance(protocol.get("claim_scope"), str) or not protocol["claim_scope"].strip():
        raise ValueError("A nonempty claim scope is required")


def _jobs(manifest):
    return [{"name": f"{phase}_seed{seed}_geometry_fps", "stage": "confirmation", "phase": phase,
             "arm": "abgatr", "seed": seed, "lr": LR, "iters": 6750, "manifest": str(manifest),
             "status": "queued"} for phase in PHASES for seed in SEEDS]


def _command(output, job, config):
    command = queue._command(ROOT, output, job, LR) + ["--config", str(config)]
    command[command.index("--field-norm") + 1] = job["phase"]
    return command


def _same_science(candidate, original, phase):
    a, b = copy.deepcopy(candidate), copy.deepcopy(original)
    if (phase not in PHASES or a["model"].pop("eval_anchor_policy", None) != "geometry_fps"
            or b["model"].pop("eval_anchor_policy", "eval_indices") != "eval_indices"
            or a["train"].get("field_norm") != phase or b["train"].get("field_norm") != "global"
            or a["train"].get("lr") != LR or b["train"].get("lr") != LR):
        raise ValueError("Only evaluation-anchor policy and the declared target scale may change")
    a["train"]["field_norm"] = "global"
    for cfg in (a, b):
        cfg["benchmark"].pop("manifest_path")
    if a != b:
        raise ValueError("Scientific configuration differs beyond evaluation anchors and declared target normalization")


def _source_changes(old, new, config):
    relative = str(config.relative_to(ROOT))
    if config.parent != ROOT / "configs":
        raise ValueError("Use the new checkout's explicitly frozen geometry config")
    allowed = {"src/abgatr_adapter.py", "src/models.py", "src/abgatr_anchors.py", relative}
    changed = {key: {"before": old.get(key), "after": new.get(key)} for key in sorted(set(old) | set(new))
               if old.get(key) != new.get(key)}
    if set(old) - set(new) or not set(changed) <= allowed or "src/abgatr_anchors.py" not in new:
        raise ValueError("Scientific source changes exceed the geometry-anchor intervention")
    return changed


def _environment(run):
    from src.abgatr_anchors import geometry_fps_provenance
    environment = historical._environment(run, nearest=True)
    provenance = environment["model_provenance"]
    if (provenance.pop("eval_anchor_policy", None) != "geometry_fps"
            or provenance.pop("evaluation_anchor_policy", None) != geometry_fps_provenance()
            or provenance.get("evaluation_anchors") != "deterministic geometry-only farthest-point sampling"):
        raise ValueError("Child lacks the declared geometry-only evaluation-anchor provenance")
    provenance["evaluation_anchors"] = "deterministic evenly spaced point indices"
    return environment


def _bound_artifacts(proof_path, proof):
    paths = proof.get("artifact_sha256", {})
    if not isinstance(paths, dict) or not paths:
        raise ValueError("Prerequisite lacks nonempty artifact fingerprints")
    result = {str(proof_path): queue.sha(proof_path)}
    for name, digest in paths.items():
        if queue.sha(name) != digest:
            raise ValueError(f"Prerequisite artifact changed: {name}")
        result[name] = digest
    for relative, digest in proof.get("output_artifact_sha256", {}).items():
        path = (proof_path.parent / relative).resolve()
        if not path.is_relative_to(proof_path.parent) or queue.sha(path) != digest:
            raise ValueError("Prerequisite output changed or escaped its directory")
        result[str(path)] = digest
    return result


def _coverage_proof(path, manifest_path, manifest, frozen, *, reference_run, model_cfg):
    from src.abgatr_anchors import geometry_fps_provenance
    proof = queue.read(path)
    checkpoint_path = reference_run / "best.pt"
    checkpoint_sha = queue.sha(checkpoint_path)
    if (proof.get("schema_version") != 1 or proof.get("kind") != "abgatr_geometry_anchor_coverage"
            or proof.get("status") != "complete" or proof.get("passed") is not True
            or proof.get("source_sha256") != frozen or proof.get("manifest_sha256") != queue.sha(manifest_path)
            or proof.get("checkpoint_sha256") != checkpoint_sha or proof.get("selector") != geometry_fps_provenance()
            or any(type(proof.get(key)) is not int or proof[key] != 0 for key in
                   ("test_evaluations", "test_fields_loaded", "model_forwards", "optimizer_updates"))
            or proof.get("artifact_sha256", {}).get(str(checkpoint_path)) != checkpoint_sha
            or proof.get("artifact_sha256", {}).get(str(manifest_path)) != queue.sha(manifest_path)):
        raise ValueError("Geometry coverage/inlet-speed proof is incomplete or from different sources/data")
    expected = {row["case_id"]: row for row in manifest["rows"] if row["partition"] in ("train", "val")}
    records = proof.get("case_records", [])
    if len(records) != len(expected) or {record.get("case_id") for record in records} != set(expected):
        raise ValueError("Coverage must include each training and validation case exactly once")
    for record in records:
        row = expected[record["case_id"]]
        speed = record.get("inlet_speed_mps", math.nan)
        if (any(record.get(key) != row[key] for key in ("case_id", "partition", "parent_id"))
                or record.get("source_sha256") != row["sha256"] or record.get("passed") is not True
                or not isinstance(speed, (int, float)) or not math.isfinite(speed) or speed <= 0):
            raise ValueError("A geometry selector or finite positive inlet-speed coverage check failed")
        regions = record.get("regions", {})
        if set(regions) != {"surface", "volume"}:
            raise ValueError("Coverage must record both surface and volume selectors")
        for region, values in regions.items():
            count = model_cfg.get(f"{region}_anchors")
            points = values.get("points")
            if (type(count) is not int or count <= 0 or type(points) is not int or points <= 0
                    or type(values.get("anchors")) is not int or values["anchors"] != min(points, count)
                    or re.fullmatch(r"[0-9a-f]{64}", str(values.get("ordered_indices_sha256", ""))) is None):
                raise ValueError("Coverage selector count or ordered-index fingerprint is invalid")
    return _bound_artifacts(path, proof)


def _diagnostic_proof(path, manifest_path, manifest, frozen, reference):
    # The geometry replay implementation owns its substantive gate recomputation.
    from benchmarks.parent_followup_20261008 import geometry_anchor_replay as replay
    return replay.validate_result_for_training(path, expected_sources=frozen, manifest_path=manifest_path,
        manifest=manifest, reference_run=Path(reference["root"]) / "confirm_seed2345_nearest")


def _preflight_main(argv):
    parser = argparse.ArgumentParser(description="Discarded-update cohort preflight using a frozen resolved configuration")
    parser.add_argument("--preflight-config", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    args.preflight_config, args.manifest, args.output_dir = (path.resolve() for path in
        (args.preflight_config, args.manifest, args.output_dir))
    if args.output_dir.exists():
        raise FileExistsError("Preflight output already exists")
    cfg = queue.read(args.preflight_config)
    if (cfg["train"].get("field_norm") not in PHASES or cfg["model"].get("eval_anchor_policy") != "geometry_fps"
            or cfg["train"].get("targets") != "velocity" or cfg.get("device") != "cuda"):
        raise ValueError("Invalid declared resolved preflight configuration")
    manifest = queue.load_benchmark(args.manifest)
    queue._validate_manifest(manifest)
    frozen = queue._source_hashes(ROOT)
    inputs = {str(path): queue.sha(path) for path in (args.preflight_config, args.manifest, Path(__file__).resolve())}
    from scripts.run_parent_fit_gate import preflight
    args.output_dir.mkdir(parents=True, exist_ok=False)
    queue.write(args.output_dir / "config.json", cfg)
    result = preflight(cfg, manifest)
    if queue._source_hashes(ROOT) != frozen or any(queue.sha(path) != digest for path, digest in inputs.items()):
        raise RuntimeError("Preflight source or configuration changed during execution")
    result.update(schema_version=1, field_norm=cfg["train"]["field_norm"], source_sha256=frozen,
                  manifest_sha256=queue.sha(args.manifest), config_sha256=queue.sha(args.preflight_config),
                  artifact_sha256=inputs)
    queue.write(args.output_dir / "result.json", result)
    queue.write(args.output_dir / "completion.json", {"status": "complete", "passed": True,
                "result_sha256": queue.sha(args.output_dir / "result.json")})
    return 0


def _check_preflight(directory, phase, cfg_path, manifest_path, frozen):
    result, completion = queue.read(directory / "result.json"), queue.read(directory / "completion.json")
    cfg = queue.read(cfg_path)
    if (completion != {"status": "complete", "passed": True, "result_sha256": queue.sha(directory / "result.json")}
            or result.get("kind") != "aneumo_parent_cohort_preflight" or result.get("preflight_passed") is not True
            or result.get("field_norm") != phase or cfg["train"]["field_norm"] != phase
            or queue.read(directory / "config.json") != cfg or result.get("config_sha256") != queue.sha(cfg_path)
            or result.get("manifest_sha256") != queue.sha(manifest_path) or result.get("source_sha256") != frozen
            or result.get("test_arrays_loaded") != 0 or result.get("validation_evaluations") != 0
            or result.get("test_evaluations") != 0 or result.get("optimizer_state_discarded") is not True
            or not str(result.get("device", "")).startswith("cuda")
            or result.get("supervised_interior_nodes") != 4096
            or {row.get("partition") for row in result.get("checked_forward", [])} != {"train", "val"}
            or not math.isfinite(result.get("loss", math.nan))):
        raise ValueError("Phase-specific CUDA preflight did not produce an intact passing proof")
    expected_inputs = {str(path): queue.sha(path) for path in (cfg_path, manifest_path, Path(__file__).resolve())}
    if result.get("artifact_sha256") != expected_inputs:
        raise ValueError("Preflight did not bind the exact resolved config, manifest and wrapper")
    return {str(directory / name): digest for name, digest in queue._artifact_inventory(directory).items()}


def _normalization_gate(candidate, baseline):
    if sorted(record["seed"] for record in candidate) != SEEDS or sorted(record["seed"] for record in baseline) != SEEDS:
        raise ValueError("Normalization comparison requires exactly all three paired seeds")
    pairs = analysis._paired(candidate + baseline, "persample", "global", "seed")
    before = statistics.mean(record["selected_parent_macro"] for record in baseline)
    after = statistics.mean(record["selected_parent_macro"] for record in candidate)
    if before <= 0:
        raise ValueError("Normalization relative improvement needs a positive baseline error")
    parent_ids = sorted(baseline[0]["selected_parent_errors"])
    deltas = {parent: statistics.mean(record["selected_parent_errors"][parent] for record in candidate)
              - statistics.mean(record["selected_parent_errors"][parent] for record in baseline) for parent in parent_ids}
    favorable = sum(pair["selected"]["parent_macro_delta"] < 0 for pair in pairs["pairs"])
    improved = sum(delta < 0 for delta in deltas.values())
    reduction = 1 - after / before
    return {"thresholds": GATE, "relative_reduction": reduction, "favorable_confirmation_seeds": favorable,
            "improved_validation_parents": improved, "per_parent_mean_error_change": deltas,
            "development_gate_passed": reduction >= .1 and favorable == 3 and improved >= 4,
            "selected_initialization_count": sum(record["selected_initialization"] for record in candidate),
            "paired": pairs, "scope": "Development selection on six reused validation parents; not significance, final-test, WSS or novelty evidence"}


def _summary(output, phase, jobs, manifest, reference, global_summary=None):
    selected = [job for job in jobs if job["phase"] == phase]
    if len(selected) != 3 or any(job["status"] != "complete" for job in selected):
        raise ValueError("Scientific phase summary requires three complete runs")
    records = [historical._record(output / job["name"], job, queue.read(output / job["name"] / "result.json"),
                                   manifest, phase) for job in selected]
    if phase == "global":
        controls = [historical._record(Path(reference["root"]) / reference["jobs"][str(seed)]["name"],
                       reference["jobs"][str(seed)], reference["results"][str(seed)], manifest, "nearest_eval_indices")
                    for seed in SEEDS]
        contrast = analysis._paired(records + controls, "global", "nearest_eval_indices", "seed")
        gate = None
    else:
        if global_summary is None or global_summary.get("analysis_status") != "complete":
            raise ValueError("Normalization analysis requires a complete verified new global baseline")
        controls = global_summary["records"]
        contrast = analysis._paired(records + controls, "persample", "global", "seed")
        gate = _normalization_gate(records, controls)
    return {"analysis_status": "complete", "phase": phase, "test_evaluations": 0,
            "records": records, "reference_records": controls, "confirmation": analysis._aggregate(records),
            "reference_confirmation": analysis._aggregate(controls), "paired": contrast, "normalization_gate": gate,
            "new_optimizer_updates": 20250, "new_child_wall_s": sum(record["wall_s"] for record in records),
            "claim_scope": "Geometry evaluation-anchor baseline" if phase == "global" else "Only global versus inlet-speed target scaling differs; fixed learning rate and geometry-anchor policy",
            "limitations": ["Six repeatedly used validation parents; final-test parents untouched.",
                "Three seeds quantify optimization variability, not independent anatomical sample size.",
                "Evaluation-anchor correctness does not establish accuracy improvement or novelty.",
                "The global phase changes evaluation only; its final-checkpoint contrast isolates the evaluation sampler. Fresh retraining recovers validation-best checkpoint selection because the earlier run retained only best/last weights, not every evaluated checkpoint.",
                "The random training anchor policy and ordered query schedule remain unchanged; the geometry evaluation policy is not a new learning algorithm or increased learned capacity.",
                "Global baseline completion, regardless of its score, triggers the separately declared normalization phase.",
                "Velocity only; no WSS, clinical, final-test or SOTA inference."]}


def _markdown(summary):
    a, b = summary["confirmation"], summary["reference_confirmation"]
    rows = [f"# {summary['phase']} phase", "", summary["claim_scope"], "",
            "| Condition | Selected validation | Final validation | Final training |",
            "| --- | ---: | ---: | ---: |"]
    for label, values in ((summary["phase"], a), ("paired reference", b)):
        rows.append(f"| {label} | " + " | ".join(f"{100 * values[key]['mean']:.2f}%" for key in
                    ("selected_parent_macro", "last_parent_macro", "last_train_parent_macro")) + " |")
    if summary["normalization_gate"] is not None:
        rows.extend(["", f"Declared normalization development gate passed: {summary['normalization_gate']['development_gate_passed']}."])
    rows.extend(["", *[f"- {item}" for item in summary["limitations"]], ""])
    return "\n".join(rows)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--preflight-config" in argv:
        return _preflight_main(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "manifest", "config", "reference-queue", "diagnostic-proof", "coverage-proof", "output-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args(argv)
    for name, path in vars(args).items():
        setattr(args, name, path.expanduser().resolve())
    output = args.output_root
    if output.exists() or output.is_relative_to(args.reference_queue) or args.reference_queue.is_relative_to(output):
        raise ValueError("Pipeline output must be new and separate from the immutable reference")
    protocol = queue.read(args.protocol)
    _validate_protocol(protocol)
    manifest = queue.load_benchmark(args.manifest)
    queue._validate_manifest(manifest)
    if output.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Pipeline output must remain outside the dataset")
    reference = historical._reference(args.reference_queue, manifest, nearest=True)
    environments = list(reference["environments"].values())
    if any(value != environments[0] for value in environments):
        raise ValueError("Historical nearest confirmations used different environments")
    historical._verify_runtime(environments[0])
    frozen = queue._source_hashes(ROOT)
    changes = _source_changes(reference["source_sha256"], frozen, args.config)
    for module, relative in ((queue, "scripts/run_parent_queue.py"), (analysis, "scripts/analyze_parent_queue.py")):
        if queue.sha(inspect.getfile(module)) != frozen[relative]:
            raise ValueError("Imported scientific helper differs from frozen source")
    jobs, candidates = _jobs(args.manifest), {}
    for job in jobs:
        command = _command(output, job, args.config)
        cfg = queue._resolved_config(command, manifest)
        _same_science(cfg, reference["configs"][str(job["seed"])], job["phase"])
        candidates[job["name"]] = {"command": command, "config": cfg}
    inputs = {str(path): queue.sha(path) for path in
        (args.protocol, args.manifest, args.config, Path(__file__).resolve(), Path(historical.__file__).resolve())}
    inputs.update(reference["artifact_sha256"])
    inputs.update(_diagnostic_proof(args.diagnostic_proof, args.manifest, manifest, frozen, reference))
    inputs.update(_coverage_proof(args.coverage_proof, args.manifest, manifest, frozen,
        reference_run=Path(reference["root"]) / "confirm_seed2345_nearest",
        model_cfg=candidates["global_seed2345_geometry_fps"]["config"]["model"]))
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    (output / "preflight_configs").mkdir()
    preflight_configs = {}
    for phase in PHASES:
        cfg = copy.deepcopy(candidates[f"{phase}_seed2345_geometry_fps"]["config"])
        cfg["seed"] = 1234
        path = output / "preflight_configs" / f"{phase}.json"
        queue.write(path, cfg)
        preflight_configs[phase] = path
        inputs[str(path)] = queue.sha(path)
    payloads = {"protocol.json": protocol, "frozen_sources.json": frozen, "frozen_input_hashes.json": inputs,
                "frozen_manifests.json": {str(args.manifest): manifest}, "frozen_job_candidates.json": candidates,
                "reference.json": reference, "source_changes.json": changes}
    for name, payload in payloads.items():
        queue.write(output / name, payload)
    core = {name: queue.sha(output / name) for name in payloads}
    status = {"status": "starting", "started_at": queue.now(), "test_evaluations": 0, "jobs": jobs,
              "phase": "starting", "preflights": [], "phase_summaries": {}, "core_sha256": core,
              "learning_rate": LR, "new_optimizer_updates_planned": 40500}
    child, started, completed, accepted = None, time.monotonic(), {}, {}

    def save():
        status.update(heartbeat_at=queue.now(), elapsed_seconds=time.monotonic() - started)
        path = output / "status.json.tmp"
        queue.write(path, status)
        path.replace(output / "status.json")

    def verify():
        if queue._source_hashes(ROOT) != frozen or queue._source_hashes(Path(reference["repo_root"])) != reference["source_sha256"]:
            raise RuntimeError("Current or historical frozen scientific source changed")
        if any(queue.sha(path) != digest for path, digest in {**inputs, **accepted}.items()):
            raise RuntimeError("Frozen input, prerequisite or completed phase summary changed")
        if any(queue.sha(output / name) != digest for name, digest in core.items()):
            raise RuntimeError("Frozen pipeline core changed")
        if any(queue._artifact_inventory(output / name) != inventory for name, inventory in completed.items()):
            raise RuntimeError("Previously completed run changed")
        if queue.load_benchmark(args.manifest) != manifest:
            raise RuntimeError("Frozen cohort or data bytes changed")

    def launch(name, command, record):
        nonlocal child
        if "--evaluate-test" in command:
            raise RuntimeError("Final-test evaluation is prohibited")
        record.update(status="running", command=command, started_at=queue.now())
        save()
        with (output / "logs" / f"{name}.log").open("xb") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record["pid"] = child.pid
            save()
            while True:
                try:
                    record["exit_code"] = child.wait(timeout=15)
                    break
                except subprocess.TimeoutExpired:
                    save()
        if record["exit_code"] != 0:
            raise RuntimeError(f"{name} exited {record['exit_code']}; no automatic retry")
        record["finished_at"] = queue.now()

    def stop(signum, _frame):
        raise InterruptedError(f"Received {signal.Signals(signum).name}")

    save()
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    for sig in handlers:
        signal.signal(sig, stop)
    global_summary = None
    try:
        for phase in PHASES:
            verify()
            if phase == "persample":
                binding = status["phase_summaries"].get("global")
                if (binding is None or global_summary is None or global_summary.get("analysis_status") != "complete"
                        or binding["sha256"] != queue.sha(output / binding["path"])):
                    raise RuntimeError("Normalization cannot start before the verified complete global summary")
            status.update(status="running", phase=phase)
            preflight = {"phase": phase, "status": "queued"}
            status["preflights"].append(preflight)
            directory = output / f"preflight_{phase}"
            launch(f"preflight_{phase}", [sys.executable, "-u", str(Path(__file__).resolve()),
                   "--preflight-config", str(preflight_configs[phase]), "--manifest", str(args.manifest),
                   "--output-dir", str(directory)], preflight)
            verify()
            accepted.update(_check_preflight(directory, phase, preflight_configs[phase], args.manifest, frozen))
            preflight["status"] = "complete"
            save()
            for job in [item for item in jobs if item["phase"] == phase]:
                verify()
                candidate = candidates[job["name"]]
                command = _command(output, job, args.config)
                if candidate != {"command": command, "config": queue._resolved_config(command, manifest)}:
                    raise RuntimeError("Executed candidate differs from the frozen configuration")
                launch(job["name"], command, job)
                verify()
                result, digest = queue._check_result(output / job["name"], job, candidate["config"], manifest, frozen)
                if digest != reference["sampling_by_seed"][str(job["seed"])]:
                    raise RuntimeError("Ordered supervised query digest differs from the paired historical baseline")
                if _environment(output / job["name"]) != reference["environments"][str(job["seed"])]:
                    raise RuntimeError("Model/runtime provenance differs beyond declared geometry evaluation policy")
                job.update(status="complete", sampling_sha256=digest, selection_score=result["selection_score"],
                           selected_iteration=result["iter"])
                completed[job["name"]] = queue._artifact_inventory(output / job["name"])
                queue.write(output / "completed_artifact_hashes.json", completed)
                save()
            verify()
            for job in [item for item in jobs if item["phase"] == phase]:
                queue._check_result(output / job["name"], job, candidates[job["name"]]["config"], manifest, frozen)
            summary = _summary(output, phase, jobs, manifest, reference, global_summary)
            verify()
            summary_path = output / f"summary_{phase}.json"
            queue.write(summary_path, summary)
            (output / f"summary_{phase}.md").write_text(_markdown(summary))
            accepted[str(summary_path)] = queue.sha(summary_path)
            status["phase_summaries"][phase] = {"path": summary_path.name, "sha256": accepted[str(summary_path)]}
            if phase == "global":
                global_summary = summary
            save()
        verify()
        status.update(status="complete", phase="complete", finished_at=queue.now())
        save()
        return 0
    except BaseException as exc:
        for sig in handlers:
            signal.signal(sig, signal.SIG_IGN)
        try:
            historical._terminate(child)
        except Exception as cleanup:
            status["cleanup_error"] = f"{type(cleanup).__name__}: {cleanup}"
        for record in status["preflights"] + jobs:
            if record["status"] == "running":
                record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            elif record["status"] == "queued":
                record["status"] = "not_run_after_failure"
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}", finished_at=queue.now())
        save()
        print(status["error"], file=sys.stderr, flush=True)
        return 1
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    sys.exit(main())
