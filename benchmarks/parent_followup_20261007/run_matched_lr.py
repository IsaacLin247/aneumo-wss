"""Three fresh upstream AB-GATr confirmations at the nearest arm's fixed LR.

Children run the immutable original scientific checkout. This attribution run
changes only LR relative to the corresponding original confirmation, never
continues an old run, and never imports diagnostic or trained initial weights.
Mesh-order findings are recorded separately and cannot gate this comparison.
"""
import argparse
import copy
import inspect
from importlib import metadata as package_metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import analyze_parent_queue as analysis
from scripts import run_parent_queue as queue

SEEDS = [2345, 3456, 4567]
LR = 0.0003
ORIGINAL = "upstream_lr0.0001"
MATCHED = "upstream_lr0.0003"
NEAREST = "nearest_lr0.0003"
REQUIRED_PROTOCOL = {
    "schema_version": 1, "kind": "abgatr_matched_lr_attribution", "frozen_before_training": True,
    "condition": "0.001", "confirmation_seeds": SEEDS, "learning_rate": LR,
    "original_reference_learning_rate": 0.0001, "nearest_reference_learning_rate": LR,
    "iters": 6750, "eval_every": 450, "log_every": 100, "supervised_interior_points": 4096,
    "targets": "velocity", "field_norm": "global", "input_context": "sampled",
    "centroid_mode": "sampled", "geometry_cache": True, "augmentation": False,
    "physics_weight": 0, "pooling_neighbors": "upstream", "test_evaluations": 0,
    "initialization": "fresh_seeded", "retry": False, "mesh_diagnostic_is_training_gate": False,
}
NEAREST_CORE = {"protocol.json", "frozen_sources.json", "frozen_input_hashes.json",
                "frozen_manifests.json", "frozen_job_candidates.json", "reference.json", "source_changes.json"}


def _validate_protocol(protocol):
    for key, expected in REQUIRED_PROTOCOL.items():
        if (protocol.get(key) != expected
                or type(expected) in (int, bool) and type(protocol.get(key)) is not type(expected)):
            raise ValueError(f"Matched-LR protocol requires {key}={expected!r}")
    if not isinstance(protocol.get("claim_scope"), str) or not protocol["claim_scope"].strip():
        raise ValueError("A nonempty claim_scope is required")


def _jobs(manifest):
    return [{"name": f"confirm_seed{seed}_upstream_lr0.0003", "stage": "confirmation",
             "arm": "abgatr", "seed": seed, "lr": LR, "iters": 6750,
             "manifest": str(manifest), "status": "queued"} for seed in SEEDS]


def _command(repo, output, job):
    # Explicit config is essential when this wrapper is inspected from another
    # checkout: defaults must still resolve to the original scientific files.
    return queue._command(repo, output, job, LR) + ["--config", str(repo / "configs/abgatr.yaml")]


def _same_science(candidate, reference, *, nearest=False):
    proposed, original = copy.deepcopy(candidate), copy.deepcopy(reference)
    if proposed["train"].get("lr") != LR or proposed["model"].get("pooling_neighbors", "upstream") != "upstream":
        raise ValueError("Matched arm requires upstream pooling and LR 0.0003")
    if original["train"].get("lr") != (LR if nearest else 0.0001):
        raise ValueError("Unexpected reference learning rate")
    expected_policy = "nearest32_radius" if nearest else "upstream"
    if original["model"].get("pooling_neighbors", "upstream") != expected_policy:
        raise ValueError("Unexpected reference support policy")
    for cfg in (proposed, original):
        cfg["model"].pop("pooling_neighbors", None)
        cfg["train"].pop("lr")
        cfg["benchmark"].pop("manifest_path")
    if proposed != original:
        raise ValueError("Paired configurations differ beyond declared LR/support and manifest path")


def _source_changes(original, nearest):
    changed = {name: {"before": original.get(name), "after": nearest.get(name)}
               for name in sorted(set(original) | set(nearest)) if original.get(name) != nearest.get(name)}
    allowed = {"src/abgatr_adapter.py", "src/models.py", "src/abgatr_pooling.py", "configs/abgatr_nearest32.yaml"}
    if set(original) - set(nearest) or not set(changed) <= allowed:
        raise ValueError("Reference source differences extend beyond the declared pooling implementation")
    return changed


def _environment(run, *, nearest=False):
    metadata = queue.read(run / "run_metadata.json")
    versions = metadata.get("versions")
    provenance = copy.deepcopy(metadata.get("model_provenance"))
    if (not isinstance(versions, dict) or set(versions) != {"python", "torch", "numpy"}
            or any(not isinstance(value, str) or not value for value in versions.values())
            or not isinstance(provenance, dict) or not provenance.get("dependency_versions")):
        raise ValueError("Missing required runtime versions or upstream model provenance")
    if nearest:
        if provenance.pop("pooling_neighbors", None) != "nearest32_radius":
            raise ValueError("Nearest reference provenance lacks its declared pooling policy")
        policy = provenance.pop("pooling_neighbor_policy", None)
        expected = {"policy": "nearest_radius_with_exact_cutoff_ties", "radius": 1.0,
                    "max_neighbors_before_ties": 32, "cutoff_ties": "include_all_exact_squared_distance_ties",
                    "radius_boundary": "strictly_inside", "distance_dtype": "float64",
                    "chunk_size": 512, "gradient_through_geometry": False}
        if policy != expected:
            raise ValueError("Nearest reference provenance has a different support policy")
    elif "pooling_neighbor_policy" in provenance or provenance.get("pooling_neighbors", "upstream") != "upstream":
        raise ValueError("Upstream reference provenance contains a changed support policy")
    return {"versions": versions, "model_provenance": provenance}


def _verify_runtime(environment):
    current = {"python": platform.python_version(), "torch": package_metadata.version("torch"),
               "numpy": package_metadata.version("numpy")}
    if current != environment["versions"]:
        raise ValueError("Current interpreter/runtime differs from the historical confirmations")
    dependencies = environment["model_provenance"]["dependency_versions"]
    if any(package_metadata.version(name) != expected for name, expected in dependencies.items()):
        raise ValueError("Current optional dependency versions differ from historical confirmations")


def _reference(root, manifest, *, nearest):
    """Validate the three paired confirmations against their immutable queue."""
    status = queue.read(root / "status.json")
    expected_count = 5 if nearest else 22
    if (status.get("status") != "complete" or status.get("test_evaluations") != 0
            or len(status.get("jobs", [])) != expected_count
            or any(job.get("status") != "complete" or job.get("exit_code") != 0
                   for job in status["jobs"])):
        raise ValueError("Reference queue must be complete with zero final-test evaluations")
    frozen = queue.read(root / "frozen_sources.json")
    candidates = queue.read(root / "frozen_job_candidates.json")
    manifests = queue.read(root / "frozen_manifests.json")
    inputs = queue.read(root / "frozen_input_hashes.json")
    if any(queue.sha(path) != digest for path, digest in inputs.items()):
        raise ValueError("A frozen reference prerequisite changed")
    core = status.get("core_sha256", {})
    if nearest and (not isinstance(core, dict) or set(core) != NEAREST_CORE):
        raise ValueError("Nearest reference lacks the exact nonempty frozen core inventory")
    if any(queue.sha(root / name) != digest for name, digest in core.items()):
        raise ValueError("Reference core artifact hash changed")
    if nearest:
        summary = queue.read(root / "summary.json")
        if (summary.get("analysis_status") != "complete" or summary.get("test_evaluations") != 0
                or status.get("summary_sha256") != queue.sha(root / "summary.json")):
            raise ValueError("Nearest reference has no complete bound analysis")
    else:
        if status.get("protocol_sha256") != queue.sha(root / "protocol.json"):
            raise ValueError("Original reference protocol hash changed")
        continuation = status.get("continuation")
        if continuation is not None:
            if (continuation.get("record") != "continuation.json"
                    or continuation.get("sha256") != queue.sha(root / "continuation.json")):
                raise ValueError("Original continuation binding changed")
            queue._verify_imports(root, queue.read(root / "continuation.json"))
    expected_lr = LR if nearest else 0.0001
    selected = status.get("selected_learning_rate") if nearest else status.get("selected_learning_rates", {}).get("abgatr")
    if not isinstance(selected, dict) or selected.get("lr") != expected_lr:
        raise ValueError("Reference selection does not match the declared historical LR")
    paths = {str(path): queue.sha(path) for path in root.iterdir() if path.is_file()}
    paths.update(inputs)
    jobs, configs, results, digests, environments = {}, {}, {}, {}, {}
    repo = None
    for seed in SEEDS:
        name = f"confirm_seed{seed}_{'nearest' if nearest else 'abgatr'}"
        matching = [item for item in status["jobs"] if item.get("name") == name]
        if len(matching) != 1:
            raise ValueError("Missing or duplicate reference confirmation")
        job = matching[0]
        if (job.get("seed") != seed or job.get("stage") != "confirmation" or job.get("arm") != "abgatr"
                or job.get("lr") != expected_lr or job.get("iters") != 6750
                or job.get("execution") == "imported" or manifests.get(job.get("manifest")) != manifest):
            raise ValueError("Reference confirmation identity or dataset differs")
        candidate = candidates[name][str(expected_lr)]
        cfg, command = candidate["config"], candidate["command"]
        if (job.get("command") != command or "--evaluate-test" in command
                or command.count("--run-dir") != 1
                or Path(command[command.index("--run-dir") + 1]).resolve() != root / name):
            raise ValueError("Reference command differs from its frozen candidate")
        child_repo = Path(command[2]).resolve().parents[1]
        if repo is not None and child_repo != repo:
            raise ValueError("Reference confirmations used different scientific checkouts")
        repo = child_repo
        if queue._source_hashes(repo) != frozen:
            raise ValueError("Reference scientific source or config changed")
        result, digest = queue._check_result(root / name, job, cfg, manifest, frozen)
        if (job.get("sampling_sha256") != digest or job.get("selection_score") != result["selection_score"]
                or job.get("selected_iteration") != result["iter"]):
            raise ValueError("Reference status disagrees with child artifacts")
        for relative, value in queue._artifact_inventory(root / name).items():
            paths[str(root / name / relative)] = value
        jobs[str(seed)], configs[str(seed)], results[str(seed)], digests[str(seed)] = job, cfg, result, digest
        environments[str(seed)] = _environment(root / name, nearest=nearest)
    paths.update({str(repo / name): value for name, value in frozen.items()})
    return {"root": str(root), "repo_root": str(repo), "source_sha256": frozen,
            "jobs": jobs, "configs": configs, "results": results,
            "sampling_by_seed": digests, "environments": environments, "artifact_sha256": paths}


def _record(run, job, result, manifest, arm):
    selected = analysis._case_metrics(run, manifest, result["val"])
    last = analysis._case_metrics(run, manifest, result["last"]["val"], last=True)
    initial = analysis._curve(run, job, result)
    return {"name": job["name"], "arm": arm, "seed": job["seed"], "lr": job["lr"],
            "selected_iteration": result["iter"], "selected_initialization": result["iter"] == 0,
            "selected_parent_macro": result["val"]["group_macro"]["vel"],
            "selected_geometry_mean": result["val"]["vel"], "selected_parent_errors": selected,
            "last_parent_macro": result["last"]["val"]["group_macro"]["vel"],
            "last_geometry_mean": result["last"]["val"]["vel"], "last_parent_errors": last,
            "selected_train_parent_macro": result["train"]["group_macro"]["vel"],
            "last_train_parent_macro": result["last"]["train"]["group_macro"]["vel"],
            "last_train_geometry_mean": result["last"]["train"]["vel"], "initial_parent_macro": initial,
            "final_improved_over_initialization": result["last"]["val"]["group_macro"]["vel"] < initial,
            "last_below_zero_baseline": result["last"]["val"]["group_macro"]["vel"] < 1,
            "wall_s": result["wall_s"], "geometry_cache_preparation_s": result["geometry_cache_preparation_s"],
            "spatial": analysis._spatial(run, manifest, selected)}


def _attribution(records):
    labels = (ORIGINAL, MATCHED, NEAREST)
    groups = {label: {row["seed"]: row for row in records if row["arm"] == label} for label in labels}
    if len(records) != 9 or any(sorted(group) != SEEDS for group in groups.values()):
        raise ValueError("Attribution needs all three paired seeds in all three conditions")
    rows = []
    for seed in SEEDS:
        a, b, c = (groups[label][seed] for label in labels)
        row = {"seed": seed}
        for metric in ("selected_parent_macro", "last_parent_macro"):
            old_gain, lr_gain, support_gain = a[metric] - c[metric], a[metric] - b[metric], b[metric] - c[metric]
            if not all(math.isfinite(x) for x in (old_gain, lr_gain, support_gain)):
                raise ValueError("Nonfinite attribution score")
            row[metric] = {"previous_recipe_gain": old_gain, "upstream_lr_gain": lr_gain,
                           "support_gain_at_lr0.0003": support_gain,
                           "additive_residual": old_gain - lr_gain - support_gain}
        rows.append(row)
    return {"positive_gain_means": "Lower velocity error for the changed condition",
            "per_seed": rows,
            "means": {metric: {key: statistics.mean(row[metric][key] for row in rows)
                                for key in rows[0][metric]}
                      for metric in ("selected_parent_macro", "last_parent_macro")},
            "interpretation": "The matched-LR comparison isolates support selection at LR 0.0003. It does not estimate a full LR-by-support interaction, establish novelty, or prove mesh-order robustness."}


def _make_summary(output, status, manifest, references, mesh_context):
    if len(status["jobs"]) != 3 or any(job["status"] != "complete" for job in status["jobs"]):
        raise ValueError("Attribution is unavailable until all three jobs finish")
    records = []
    for label, reference in references.items():
        for seed in SEEDS:
            job = reference["jobs"][str(seed)]
            records.append(_record(Path(reference["root"]) / job["name"], job,
                                   reference["results"][str(seed)], manifest, label))
    for job in status["jobs"]:
        records.append(_record(output / job["name"], job,
                               queue.read(output / job["name"] / "result.json"), manifest, MATCHED))
    return {"analysis_status": "complete", "test_evaluations": 0, "records": records,
            "confirmation": {label: analysis._aggregate([r for r in records if r["arm"] == label])
                             for label in (ORIGINAL, MATCHED, NEAREST)},
            "paired": {"previous_recipe": analysis._paired(records, NEAREST, ORIGINAL, "seed"),
                       "upstream_lr": analysis._paired(records, MATCHED, ORIGINAL, "seed"),
                       "support_at_matched_lr": analysis._paired(records, NEAREST, MATCHED, "seed")},
            "attribution": _attribution(records), "mesh_order_context": mesh_context,
            "new_optimizer_updates": 20250,
            "new_child_wall_s": sum(r["wall_s"] for r in records if r["arm"] == MATCHED),
            "historical_reference_wall_s": sum(r["wall_s"] for r in records if r["arm"] != MATCHED),
            "limitations": ["Development velocity results on the same six validation parents; final-test parents remain reserved.",
                            "Selected-checkpoint errors share validation selection; final-checkpoint comparisons are also reported.",
                            "Fast-speed and direction diagnostics here use selected checkpoints.",
                            "Fresh training seeds are paired with the exact ordered loss-query digests in all three conditions.",
                            "Mesh-order instability, if reported separately, is not repaired or waived by an attribution improvement.",
                            "This is a post-baseline attribution study, not a WSS, clinical, SOTA, novelty, or full factorial interaction claim."]}


def _markdown(summary):
    lines = ["# Matched-learning-rate attribution", "",
             "| Condition | Selected validation | Final validation | Final training |",
             "| --- | ---: | ---: | ---: |"]
    for label, values in summary["confirmation"].items():
        scores = [f"{100 * values[key]['mean']:.2f}%" for key in
                  ("selected_parent_macro", "last_parent_macro", "last_train_parent_macro")]
        lines.append(f"| {label} | " + " | ".join(scores) + " |")
    lines += ["", "Gains below are percentage points of relative-L2 error; positive means lower error.", ""]
    for metric, values in summary["attribution"]["means"].items():
        lines.append(f"- {metric}: previous recipe {100 * values['previous_recipe_gain']:.2f}; "
                     f"upstream LR {100 * values['upstream_lr_gain']:.2f}; "
                     f"support at LR 0.0003 {100 * values['support_gain_at_lr0.0003']:.2f}.")
    context = summary["mesh_order_context"]
    reported = context.get("reported_result", {})
    compact = {key: context[key] for key in ("status", "path", "sha256", "training_gate") if key in context}
    if isinstance(reported, dict):
        compact["status"] = reported.get("status", "unknown")
        gate = reported.get("gate", {})
        if isinstance(gate, dict):
            compact["gate"] = {key: gate[key] for key in ("status", "normalization_experiment_may_proceed") if key in gate}
            compact["gate"].update({f"{key}_count": len(value) for key, value in gate.items() if isinstance(value, list)})
        trials = [trial for case in reported.get("cases", []) for trial in case.get("trials", [])]
        for condition in ("natural", "remapped_control"):
            values = [trial.get(condition, {}).get("relative_prediction_disagreement") for trial in trials]
            values = [value for value in values if isinstance(value, (int, float)) and math.isfinite(value)]
            if values:
                compact[f"maximum_{condition}_relative_prediction_disagreement"] = max(values)
    lines += ["", "Mesh-order context (independent of the training launch decision; full details in the JSON):", "",
              "```json", json.dumps(compact, indent=2), "```", "",
              *[f"- {item}" for item in summary["limitations"]], ""]
    return "\n".join(lines)


def _terminate(child):
    if child is None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        child.wait()
        return
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        child.poll()
        try:
            os.killpg(child.pid, 0)
        except ProcessLookupError:
            child.wait()
            return
        time.sleep(0.1)
    try:
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "manifest", "scientific-repo", "reference-queue", "nearest-queue", "output-root"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mesh-diagnostic", type=Path)
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    output = args.output_root
    if output.exists() or any(output.is_relative_to(ref) or ref.is_relative_to(output)
                              for ref in (args.reference_queue, args.nearest_queue)):
        raise ValueError("Output must be new and separate from both immutable reference queues")
    protocol = queue.read(args.protocol)
    _validate_protocol(protocol)
    manifest = queue.load_benchmark(args.manifest)
    queue._validate_manifest(manifest)
    if output.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Output must remain outside the dataset")
    original = _reference(args.reference_queue, manifest, nearest=False)
    nearest = _reference(args.nearest_queue, manifest, nearest=True)
    references = {ORIGINAL: original, NEAREST: nearest}
    source_changes = _source_changes(original["source_sha256"], nearest["source_sha256"])
    frozen = queue._source_hashes(args.scientific_repo)
    if (str(args.scientific_repo) != original["repo_root"] or frozen != original["source_sha256"]
            or original["sampling_by_seed"] != nearest["sampling_by_seed"]):
        raise ValueError("Scientific checkout or paired reference supervision differs")
    environments = list(original["environments"].values()) + list(nearest["environments"].values())
    if any(item != environments[0] for item in environments):
        raise ValueError("Reference runtime versions or upstream model provenance differ")
    _verify_runtime(environments[0])
    # Ensure the analysis/config-resolution helpers themselves are the frozen
    # scientific versions even when invoked from a different wrapper checkout.
    for module, relative in ((queue, "scripts/run_parent_queue.py"),
                             (analysis, "scripts/analyze_parent_queue.py")):
        if queue.sha(inspect.getfile(module)) != frozen[relative]:
            raise ValueError("Wrapper imported a changed scientific helper")
    jobs, candidates = _jobs(args.manifest), {}
    for job in jobs:
        command = _command(args.scientific_repo, output, job)
        cfg = queue._resolved_config(command, manifest)
        for label, reference in references.items():
            _same_science(cfg, reference["configs"][str(job["seed"])], nearest=label == NEAREST)
        candidates[job["name"]] = {str(LR): {"command": command, "config": cfg}}
    inputs = {str(path): queue.sha(path) for path in (args.protocol, args.manifest, Path(__file__).resolve())}
    for reference in references.values():
        inputs.update(reference["artifact_sha256"])
    mesh_context = {"status": "not_supplied_to_this_run", "training_gate": False,
                    "interpretation": "This attribution run does not establish mesh-order robustness; assess the separate diagnostic."}
    if args.mesh_diagnostic is not None:
        inputs[str(args.mesh_diagnostic)] = queue.sha(args.mesh_diagnostic)
        mesh_context = {"path": str(args.mesh_diagnostic), "sha256": inputs[str(args.mesh_diagnostic)],
                        "training_gate": False, "reported_result": queue.read(args.mesh_diagnostic)}
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    payloads = {"protocol.json": protocol, "frozen_sources.json": frozen,
                "frozen_input_hashes.json": inputs, "frozen_manifests.json": {str(args.manifest): manifest},
                "frozen_job_candidates.json": candidates, "references.json": references,
                "source_changes.json": source_changes, "mesh_context.json": mesh_context}
    for name, payload in payloads.items():
        queue.write(output / name, payload)
    core = {name: queue.sha(output / name) for name in payloads}
    status = {"status": "starting", "started_at": queue.now(), "test_evaluations": 0, "jobs": jobs,
              "learning_rate": LR, "core_sha256": core, "scientific_repo": str(args.scientific_repo)}
    completed, child, started = {}, None, time.monotonic()

    def save():
        status.update(heartbeat_at=queue.now(), elapsed_seconds=time.monotonic() - started)
        path = output / "status.json.tmp"
        queue.write(path, status)
        path.replace(output / "status.json")

    def verify():
        if queue._source_hashes(args.scientific_repo) != frozen:
            raise RuntimeError("Immutable original scientific checkout changed")
        if any(queue._source_hashes(Path(ref["repo_root"])) != ref["source_sha256"] for ref in references.values()):
            raise RuntimeError("A reference scientific checkout changed")
        if any(queue.sha(path) != digest for path, digest in inputs.items()):
            raise RuntimeError("Frozen input or reference artifact changed")
        if any(queue.sha(output / name) != digest for name, digest in core.items()):
            raise RuntimeError("Frozen attribution record changed")
        if queue.load_benchmark(args.manifest) != manifest:
            raise RuntimeError("Dataset manifest or bytes changed")
        if any(queue._artifact_inventory(output / name) != hashes for name, hashes in completed.items()):
            raise RuntimeError("Previously completed attribution result changed")

    def stop(signum, _frame):
        raise InterruptedError(f"Received {signal.Signals(signum).name}")

    save()
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    for signum in handlers:
        signal.signal(signum, stop)
    try:
        for job in jobs:
            verify()
            candidate = candidates[job["name"]][str(LR)]
            command = _command(args.scientific_repo, output, job)
            if candidate != {"command": command, "config": queue._resolved_config(command, manifest)}:
                raise RuntimeError("Command or resolved candidate changed")
            job.update(status="running", command=command, started_at=queue.now())
            status["status"] = "running"
            save()
            with (output / "logs" / f"{job['name']}.log").open("xb") as log:
                child = subprocess.Popen(command, cwd=args.scientific_repo, stdout=log,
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
                raise RuntimeError(f"Child exited {job['exit_code']}; no retry")
            verify()
            result, digest = queue._check_result(output / job["name"], job, candidate["config"], manifest, frozen)
            if _environment(output / job["name"]) != original["environments"][str(job["seed"])]:
                raise RuntimeError("New child runtime versions or upstream model provenance changed")
            if any(digest != ref["sampling_by_seed"][str(job["seed"])] for ref in references.values()):
                raise RuntimeError("Ordered loss-query digest differs among the three paired conditions")
            job.update(status="complete", finished_at=queue.now(), sampling_sha256=digest,
                       selection_score=result["selection_score"], selected_iteration=result["iter"])
            completed[job["name"]] = queue._artifact_inventory(output / job["name"])
            queue.write(output / "completed_artifact_hashes.json", completed)
            save()
        verify()
        for job in jobs:
            queue._check_result(output / job["name"], job, candidates[job["name"]][str(LR)]["config"], manifest, frozen)
        summary = _make_summary(output, status, manifest, references, mesh_context)
        verify()
        queue.write(output / "summary.json", summary)
        (output / "summary.md").write_text(_markdown(summary))
        status.update(status="complete", finished_at=queue.now(), summary_sha256=queue.sha(output / "summary.json"))
        save()
        return 0
    except BaseException as exc:
        for signum in handlers:
            signal.signal(signum, signal.SIG_IGN)
        try:
            _terminate(child)
        except Exception as cleanup:
            status["cleanup_error"] = f"{type(cleanup).__name__}: {cleanup}"
        for job in jobs:
            if job["status"] == "running":
                job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            elif job["status"] == "queued":
                job["status"] = "not_run_after_failure"
        status.update(status="halted", error=f"{type(exc).__name__}: {exc}", finished_at=queue.now())
        save()
        print(status["error"], file=sys.stderr, flush=True)
        return 1
    finally:
        for signum, handler in handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    sys.exit(main())
