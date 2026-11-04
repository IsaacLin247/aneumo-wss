"""Frozen, five-run AB-GATr graph-support comparison with global field scaling.

This changes radius-neighbor selection only. It is not an inlet-normalization
experiment. The completed original global-scale AB-GATr runs remain immutable
historical controls; final-test fields are never opened by this runner.
"""
import argparse
import ast
import copy
import json
import math
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import analyze_parent_queue as analysis
from scripts import run_parent_queue as queue

RATES = [0.0001, 0.0003]
SEEDS = [2345, 3456, 4567]
POLICY = "nearest32_radius"
GATE = {"relative_reduction": 0.1, "minimum_validation_parents_improved": 4,
        "confirmation_seeds_favorable": 3}
FIT_GATE = {"seed": 1234, "lr": 0.0003, "iters": 1000, "eval_every": 100,
            "max_relative_l2": 0.25, "min_relative_reduction": 0.5,
            "case_selection": "Closest to median TRAIN wall-point count; ties numeric case ID then condition",
            "retry": False}


def _validate_protocol(protocol):
    required = {"schema_version": 1, "kind": "abgatr_nearest32_pooling_comparison",
                "frozen_before_training": True, "condition": "0.001", "screen_seed": 1234,
                "confirmation_seeds": SEEDS, "learning_rates": RATES, "iters": 6750,
                "eval_every": 450, "log_every": 100, "supervised_interior_points": 4096,
                "targets": "velocity", "field_norm": "global", "input_context": "sampled",
                "centroid_mode": "sampled", "geometry_cache": True, "augmentation": False,
                "physics_weight": 0, "pooling_neighbors": POLICY, "test_evaluations": 0,
                "future_method_gate": GATE, "fit_gate": FIT_GATE}
    for name, expected in required.items():
        actual = protocol.get(name)
        if actual != expected or (type(expected) in (int, bool) and type(actual) is not type(expected)):
            raise ValueError(f"Frozen pooling protocol requires {name}={expected!r}")
    if not isinstance(protocol.get("claim_scope"), str) or not protocol["claim_scope"].strip():
        raise ValueError("A nonempty scientific claim scope is required")


def _jobs(manifest):
    common = {"arm": "abgatr", "iters": 6750, "manifest": str(manifest), "status": "queued"}
    return [dict(common, name=f"screen_nearest_lr{lr}", stage="screen", seed=1234, lr=lr)
            for lr in RATES] + [dict(common, name=f"confirm_seed{seed}_nearest",
                                    stage="confirmation", seed=seed, lr=None) for seed in SEEDS]


def _command(output, job, lr, config):
    return queue._command(ROOT, output, job, lr) + ["--config", str(config)]


def _rates(jobs):
    screens = [job for job in jobs if job["stage"] == "screen"]
    if (len(screens) != 2 or {job["lr"] for job in screens} != set(RATES)
            or any(job.get("status") != "complete" for job in screens)):
        raise ValueError("Both declared learning-rate screens must finish before selection")
    winner = min(screens, key=lambda job: (job["selection_score"], job["lr"]))
    return {"lr": winner["lr"], "selected_from": winner["name"],
            "selection_score": winner["selection_score"],
            "selected_iteration": winner["selected_iteration"],
            "learned_checkpoint": winner["selected_iteration"] > 0}


def _reference(root, manifest):
    """Validate controls against their OWN recorded source/configuration inventory."""
    status = queue.read(root / "status.json")
    if (status.get("status") != "complete" or status.get("test_evaluations") != 0
            or len(status.get("jobs", [])) != 22
            or any(job.get("status") != "complete" or job.get("exit_code") != 0
                   for job in status["jobs"])):
        raise ValueError("Reference queue must be the complete validation-only original comparison")
    frozen = queue.read(root / "frozen_sources.json")
    candidates = queue.read(root / "frozen_job_candidates.json")
    manifests = queue.read(root / "frozen_manifests.json")
    names = [f"screen_abgatr_lr{lr}" for lr in RATES] + [f"confirm_seed{s}_abgatr" for s in SEEDS]
    jobs, results, paths, digests = {}, {}, {}, {}
    old_repo = None
    for filename in (*queue.CONTINUATION_CORE, "selected_learning_rates.json"):
        paths[str(root / filename)] = queue.sha(root / filename)
    if (root / "continuation.json").exists():
        paths[str(root / "continuation.json")] = queue.sha(root / "continuation.json")
    for name in names:
        matching = [job for job in status["jobs"] if job.get("name") == name]
        if len(matching) != 1:
            raise ValueError("Missing or duplicate paired reference run")
        job = matching[0]
        stage = "screen" if name.startswith("screen_") else "confirmation"
        expected_seed = 1234 if stage == "screen" else int(name.split("seed")[1].split("_")[0])
        if (job.get("stage") != stage or job.get("arm") != "abgatr"
                or job.get("seed") != expected_seed or job.get("iters") != 6750
                or job.get("lr") not in RATES or job.get("manifest") not in manifests
                or manifests[job["manifest"]] != manifest or job.get("execution") == "imported"):
            raise ValueError("Reference run identity differs from the declared pairing")
        candidate = candidates[name][str(job["lr"])]
        cfg, command = candidate["config"], candidate["command"]
        if (job.get("command") != command or "--evaluate-test" in command
                or command.count("--run-dir") != 1
                or Path(command[command.index("--run-dir") + 1]).resolve() != root / name):
            raise ValueError("Reference command differs from its frozen candidate")
        command_repo = Path(command[2]).resolve().parents[1]
        if old_repo is not None and command_repo != old_repo:
            raise ValueError("Reference commands use different repositories")
        old_repo = command_repo
        if queue._source_hashes(old_repo) != frozen:
            raise ValueError("Original reference source/configuration inventory changed")
        result, digest = queue._check_result(root / name, job, cfg, manifest, frozen)
        if (cfg["model"].get("kind") != "abgatr"
                or cfg["model"].get("pooling_neighbors", "upstream") != "upstream"
                or cfg["train"].get("field_norm") != "global"):
            raise ValueError("Reference must retain the original pooling and global scale")
        for field, expected in (("selection_score", result["selection_score"]),
                                ("selected_iteration", result["iter"]), ("sampling_sha256", digest)):
            if job.get(field) != expected:
                raise ValueError("Reference status does not match validated child artifacts")
        if digests.setdefault(job["seed"], digest) != digest:
            raise ValueError("Reference screening sampling sequences disagree")
        paths.update({str(root / name / relative): value
                      for relative, value in queue._artifact_inventory(root / name).items()})
        jobs[name], results[name] = copy.deepcopy(job), result
    old_screens = [jobs[f"screen_abgatr_lr{lr}"] for lr in RATES]
    selected = _rates(old_screens)
    if (status.get("selected_learning_rates", {}).get("abgatr") != selected
            or queue.read(root / "selected_learning_rates.json").get("abgatr") != selected):
        raise ValueError("Reference learning-rate selection does not match both screen results")
    if any(job["lr"] != selected["lr"] for job in jobs.values() if job["stage"] == "confirmation"):
        raise ValueError("Reference confirmation used an undeclared learning rate")
    paths.update({str(old_repo / name): digest for name, digest in frozen.items()})
    return {"root": str(root), "repo_root": str(old_repo), "source_sha256": frozen, "jobs": jobs, "results": results,
            "sampling_by_seed": {str(seed): digest for seed, digest in digests.items()},
            "artifact_sha256": paths, "selected_learning_rate": selected}


def _same_science(candidate, original):
    """Only support selection and each independently screened LR may change."""
    proposed, reference = copy.deepcopy(candidate), copy.deepcopy(original)
    if proposed["model"].pop("pooling_neighbors", None) != POLICY:
        raise ValueError("Candidate must explicitly request nearest32_radius pooling")
    reference["model"].pop("pooling_neighbors", None)
    for cfg in (proposed, reference):
        cfg["train"].pop("lr")
        cfg.pop("seed")
        # Paths may point to the same frozen manifest from a separate checkout.
        cfg["benchmark"].pop("manifest_path")
    if proposed != reference:
        raise ValueError("Candidate changed scientific settings beyond graph support and screened LR")


def _source_changes(original, current):
    changed = {name: {"before": original.get(name), "after": current.get(name)}
               for name in sorted(set(original) | set(current)) if original.get(name) != current.get(name)}
    allowed = {"src/abgatr_adapter.py", "src/models.py", "src/abgatr_pooling.py",
               "configs/abgatr_nearest32.yaml"}
    if set(original) - set(current) or not set(changed) <= allowed:
        raise ValueError("Scientific source changes extend beyond the declared pooling implementation")
    return changed


def _gate_proof(path, manifest_path, manifest, frozen, production, *, preflight):
    directory = path.parent
    payload = queue.read(path)
    completion = queue.read(directory / "completion.json")
    cfg = queue.read(directory / "config.json")
    provenance = queue.read(directory / "source_provenance.json")
    expected_sources = {key: digest for key, digest in frozen.items()
                        if key.startswith("src/") or key in
                        ("scripts/run_generalization.py", "scripts/run_parent_fit_gate.py")}
    if (completion != {"status": "complete", "arm": "abgatr", "preflight": preflight,
                       "passed": True, "result_sha256": queue.sha(path)}
            or payload.get("arm") != "abgatr" or payload.get("test_evaluations") != 0
            or payload.get("validation_evaluations") != 0
            or payload.get("source_sha256") != expected_sources
            or provenance.get("source_sha256") != expected_sources
            or payload.get("manifest_sha256") != queue.sha(manifest_path)
            or provenance.get("manifest_sha256") != queue.sha(manifest_path)
            or queue.read(directory / "loaded_manifest.json") != manifest
            or payload.get("config_sha256") != queue.sha(directory / "config.json")):
        raise ValueError("Prerequisite completion, source, manifest or configuration binding failed")
    reference_cfg = copy.deepcopy(production)
    reference_cfg.pop("benchmark")
    reference_cfg["train"].pop("selection_metric")
    reference_cfg["train"].pop("report_last")
    # Standard fitting/preflight scripts use 1,000 updates and evaluation/log 100.
    reference_cfg["train"].update(iters=1000, eval_every=100, log_every=100)
    reference_cfg["train"]["lr"] = cfg["train"].get("lr")
    reference_cfg["seed"] = 1234
    # Main trainer resolves derived fluid metadata; gate uses the CLI constants.
    reference_cfg["fluid"] = {key: reference_cfg["fluid"][key] for key in ("rho", "mu", "provenance")}
    if cfg != reference_cfg or cfg["train"]["lr"] != 0.0003:
        raise ValueError("Prerequisite did not use the exact candidate model and fixed diagnostic settings")
    if preflight:
        if (payload.get("kind") != "aneumo_parent_cohort_preflight"
                or payload.get("preflight_passed") is not True
                or payload.get("test_arrays_loaded") != 0
                or payload.get("optimizer_state_discarded") is not True
                or not str(payload.get("device", "")).startswith("cuda")
                or payload.get("supervised_interior_nodes") != 4096
                or {item.get("partition") for item in payload.get("checked_forward", [])} != {"train", "val"}
                or not math.isfinite(payload.get("loss", math.nan))):
            raise ValueError("Candidate CUDA forward/backward preflight did not pass")
    else:
        gate = payload.get("gate", {})
        initial, best = payload.get("initial", {}).get("vel"), payload.get("best", {}).get("vel")
        loaded = queue.read(directory / "loaded_samples.json")
        if (payload.get("kind") != "aneumo_training_fit_gate" or payload.get("passed") is not True
                or payload.get("benchmark_initialization_allowed") is not False
                or gate.get("passed") is not True or gate.get("max_relative_l2") != 0.25
                or gate.get("min_relative_reduction") != 0.5
                or not isinstance(initial, (int, float)) or not isinstance(best, (int, float))
                or not math.isfinite(initial) or not math.isfinite(best)
                or initial <= 0 or not 0 <= best <= 0.25 or 1 - best / initial < 0.5
                or payload.get("sampling_updates") != 1000
                or payload.get("last", {}).get("iteration") != 1000
                or len(loaded) != 1 or loaded[0].get("partition") != "train"
                or loaded[0] not in manifest["rows"]):
            raise ValueError("Candidate fixed-training-geometry fitting gate did not pass")
        checkpoints = payload.get("checkpoint_sha256", {})
        if (set(checkpoints) != {"best.pt", "last.pt"}
                or any(queue.sha(directory / name) != digest for name, digest in checkpoints.items())):
            raise ValueError("Fitting checkpoint hash binding failed")
    return {str(directory / relative): digest
            for relative, digest in queue._artifact_inventory(directory).items()}


def _executable_ast(path):
    module = ast.parse(Path(path).read_text())
    if (module.body and isinstance(module.body[0], ast.Expr)
            and isinstance(module.body[0].value, ast.Constant)
            and isinstance(module.body[0].value.value, str)):
        module.body.pop(0)
    return ast.dump(module, include_attributes=False)


def _diagnostic_proof(path, manifest, original_sources, current_sources=None, *, reference_run, manifest_path):
    """Recompute fixed-case graph/numerical gates and bind the production helper."""
    proof = queue.read(path)
    if (proof.get("schema_version") != 1 or proof.get("kind") != "abgatr_nearest_pooling_replay"
            or proof.get("status") != "complete" or proof.get("optimizer_updates") != 0
            or proof.get("source_sha256") != original_sources
            or not str(proof.get("device", "")).startswith("cuda")
            or proof.get("thresholds") != {"relative_prediction_disagreement": 1e-5, "baseline_jitter": 1e-6}):
        raise ValueError("Nearest-pooling replay source, device, scope or thresholds are invalid")
    paths = proof.get("artifact_sha256", {})
    if not isinstance(paths, dict) or not paths:
        raise ValueError("Nearest-pooling replay lacks frozen evidence artifacts")
    paths = dict(paths)
    if any(queue.sha(filename) != digest for filename, digest in paths.items()):
        raise ValueError("Nearest-pooling replay evidence changed")
    protocol_paths = [filename for filename, digest in paths.items() if digest == proof.get("protocol_sha256")]
    original_paths = [filename for filename, digest in paths.items()
                      if digest == proof.get("diagnostic_results_sha256")]
    helpers = [filename for filename in paths if Path(filename).name == "nearest_radius_pooling.py"]
    if len(protocol_paths) != 1 or len(original_paths) != 1 or len(helpers) != 1:
        raise ValueError("Replay protocol, original diagnostic or candidate helper binding is ambiguous")
    protocol, original = queue.read(protocol_paths[0]), queue.read(original_paths[0])
    if (protocol.get("kind") != proof["kind"] or protocol.get("thresholds") != proof["thresholds"]
            or protocol.get("reference_run") != str(Path(reference_run).resolve())
            or protocol.get("checkpoint_sha256") != queue.sha(Path(reference_run) / "best.pt")
            or protocol.get("manifest_sha256") != queue.sha(manifest_path)
            or protocol.get("diagnostic_results_sha256") != proof.get("diagnostic_results_sha256")
            or protocol.get("nearest_pooling_sha256") != paths[helpers[0]]
            or protocol.get("pooling") != {"radius": 1.0, "max_neighbors": 32, "chunk_size": 512}
            or original.get("gate", {}).get("status") != "material_sensitivity"
            or original.get("source_sha256") != original_sources
            or proof.get("weights_before_after_sha256") != original.get("weights_before_after_sha256")
            or proof.get("normalizer_before_after_sha256") != original.get("normalizer_before_after_sha256")):
        raise ValueError("Replay does not bind the declared intervention and original diagnostic")
    case_ids = protocol.get("case_ids", [])
    allowed = {row["case_id"]: row for row in manifest["rows"] if row["partition"] == "train"}
    if (len(case_ids) != 3 or len(set(case_ids)) != 3 or not set(case_ids) <= set(allowed)
            or proof.get("field_loads") != {"train_case_ids": case_ids, "val": 0, "test": 0}
            or [case.get("case_id") for case in proof.get("cases", [])] != case_ids
            or original.get("field_loads") != proof["field_loads"]):
        raise ValueError("Replay must use exactly the three original training cases")
    permutations = protocol.get("permutations", [])
    if ([item.get("name") for item in permutations]
            != ["identity_repeat", "reverse", "shuffle_1", "shuffle_2", "shuffle_3"]):
        raise ValueError("Replay permutation inventory differs from the diagnostic plan")
    for case in proof["cases"]:
        source = allowed[case["case_id"]]
        checks = case.get("baseline_checks", {})
        variants = case.get("permutations", [])
        if (case.get("source_sha256") != source["sha256"] or case.get("parent_id") != source["parent_id"]
                or set(checks) != {"original_replay_vs_original_diagnostic", "nearest_capture_vs_plain", "nearest_identity_repeat"}
                or any(not math.isfinite(value) or not 0 <= value <= 1e-6 for value in checks.values())
                or len(variants) != len(permutations)):
            raise ValueError("Replay identity, baseline repeat or permutation count failed")
        for variant, expected in zip(variants, permutations):
            graph = variant.get("graph_vs_nearest_baseline", {})
            disagreement = variant.get("relative_prediction_disagreement", math.nan)
            if (any(variant.get(key) != expected.get(key) for key in ("name", "kind", "seed"))
                    or not math.isfinite(disagreement) or not 0 <= disagreement <= 1e-5
                    or graph.get("physical_edges_changed") is not False
                    or graph.get("edge_jaccard") != 1.0 or graph.get("fraction_baseline_edges_lost") != 0.0):
                raise ValueError("Replay physical-edge or numerical invariance gate failed")
    gate = proof.get("gate", {})
    if (gate.get("status") != "passed" or gate.get("physical_edge_invariance") is not True
            or gate.get("new_baseline_training_may_proceed") is not True
            or gate.get("graph_failures") != [] or gate.get("numerical_failures") != []):
        raise ValueError("Replay gate summary disagrees with substantive checks")
    expected_pooling = {"policy": "nearest_radius_with_exact_cutoff_ties", "radius": 1.0,
                        "max_neighbors_before_ties": 32, "cutoff_ties": "include_all_exact_squared_distance_ties",
                        "radius_boundary": "strictly_inside", "distance_dtype": "float64",
                        "chunk_size": 512, "gradient_through_geometry": False}
    production = ROOT / "src/abgatr_pooling.py"
    if (proof.get("pooling_provenance") != expected_pooling
            or _executable_ast(production) != _executable_ast(helpers[0])
            or (current_sources is not None and current_sources.get("src/abgatr_pooling.py") != queue.sha(production))):
        raise ValueError("Production pooling code differs from the successfully replayed helper")
    outputs = proof.get("output_artifact_sha256", {})
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError("Replay lacks its saved graph/prediction evidence")
    for relative, digest in outputs.items():
        output = (path.parent / relative).resolve()
        if not output.is_relative_to(path.parent) or queue.sha(output) != digest:
            raise ValueError("Replay output artifact changed or escaped its directory")
        paths[str(output)] = digest
    return {str(path): queue.sha(path), **paths}


def _record(run, job, result, manifest, arm):
    selected = analysis._case_metrics(run, manifest, result["val"])
    last = analysis._case_metrics(run, manifest, result["last"]["val"], last=True)
    initial = analysis._curve(run, job, result)
    return {"name": job["name"], "arm": arm, "stage": job["stage"], "seed": job["seed"],
            "lr": job["lr"], "iters": job["iters"], "selected_iteration": result["iter"],
            "selected_initialization": result["iter"] == 0,
            "selected_parent_macro": result["val"]["group_macro"]["vel"],
            "selected_geometry_mean": result["val"]["vel"], "selected_parent_errors": selected,
            "last_parent_macro": result["last"]["val"]["group_macro"]["vel"],
            "last_geometry_mean": result["last"]["val"]["vel"], "last_parent_errors": last,
            "selected_train_parent_macro": result["train"]["group_macro"]["vel"],
            "last_train_parent_macro": result["last"]["train"]["group_macro"]["vel"],
            "last_train_geometry_mean": result["last"]["train"]["vel"],
            "initial_parent_macro": initial,
            "final_improved_over_initialization": result["last"]["val"]["group_macro"]["vel"] < initial,
            "last_below_zero_baseline": result["last"]["val"]["group_macro"]["vel"] < 1,
            "geometry_cache_preparation_s": result["geometry_cache_preparation_s"],
            "wall_s": result["wall_s"], "spatial": analysis._spatial(run, manifest, selected)}


def _decision(candidate, reference):
    pairs = analysis._paired(candidate + reference, "nearest32_radius", "upstream", "seed")
    mean_candidate = statistics.mean(row["selected_parent_macro"] for row in candidate)
    mean_reference = statistics.mean(row["selected_parent_macro"] for row in reference)
    if mean_reference <= 0:
        raise ValueError("Relative improvement requires a positive reference error")
    relative_reduction = 1 - mean_candidate / mean_reference
    parents = sorted(candidate[0]["selected_parent_errors"])
    parent_changes = {parent: statistics.mean(row["selected_parent_errors"][parent] for row in candidate)
                      - statistics.mean(row["selected_parent_errors"][parent] for row in reference)
                      for parent in parents}
    favorable = sum(row["selected"]["parent_macro_delta"] < 0 for row in pairs["pairs"])
    improved = sum(change < 0 for change in parent_changes.values())
    passed = relative_reduction >= GATE["relative_reduction"] and favorable == 3 and improved >= 4
    return {"thresholds": GATE, "relative_reduction": relative_reduction,
            "favorable_confirmation_seeds": favorable, "improved_validation_parents": improved,
            "per_parent_mean_error_change": parent_changes, "development_gate_passed": passed,
            "selected_initialization_count": sum(row["selected_initialization"] for row in candidate),
            "scope": "Development threshold on reused validation parents; no significance, independent-test, WSS or novelty claim",
            "paired": pairs}


def _make_summary(output, status, manifest, reference):
    if len(status["jobs"]) != 5 or any(job["status"] != "complete" for job in status["jobs"]):
        raise ValueError("Scientific comparison requires all five declared jobs")
    original = [_record(Path(reference["root"]) / name, job, reference["results"][name], manifest, "upstream")
                for name, job in reference["jobs"].items()]
    current = [_record(output / job["name"], job, queue.read(output / job["name"] / "result.json"),
                       manifest, POLICY) for job in status["jobs"]]
    controls = [row for row in original if row["stage"] == "confirmation"]
    candidates = [row for row in current if row["stage"] == "confirmation"]
    return {"analysis_status": "complete", "test_evaluations": 0,
            "claim_scope": "Nearest radius-neighbor graph support versus original upstream support; global velocity scaling in both; development validation only",
            "changed_factor": "Physical surface-to-anchor graph support, nearest 32 in-radius anchors including exact cutoff ties",
            "field_norm": "global", "selected_learning_rate": status["selected_learning_rate"],
            "reference_selected_learning_rate": reference["selected_learning_rate"],
            "confirmation": {"upstream": analysis._aggregate(controls), POLICY: analysis._aggregate(candidates)},
            "decision": _decision(candidates, controls), "records": original + current,
            "new_optimizer_updates": 33750, "new_child_wall_s": sum(row["wall_s"] for row in current),
            "historical_reference_wall_s": sum(row["wall_s"] for row in original),
            "limitations": analysis.LIMITATIONS[:2] + analysis.LIMITATIONS[3:] + [
                "Physical anchor sets and index-based anchor selection remain unchanged; this does not establish whole-mesh permutation invariance.",
                "The same validation parents were inspected during earlier work; this is an explicitly post-baseline development intervention."]}


def _markdown(summary):
    lines = ["# Global-scale AB-GATr pooling comparison", "", summary["claim_scope"], "",
             "| Support policy | Selected validation error | Last validation error | Last training error |",
             "| --- | ---: | ---: | ---: |"]
    for arm, values in summary["confirmation"].items():
        fmt = lambda key: f"{100 * values[key]['mean']:.2f}% ± {100 * values[key]['sample_sd']:.2f}"
        lines.append(f"| {arm} | {fmt('selected_parent_macro')} | {fmt('last_parent_macro')} | {fmt('last_train_parent_macro')} |")
    gate = summary["decision"]
    lines.extend(["", f"Declared development gate passed: **{gate['development_gate_passed']}**. "
                  f"Relative error reduction: {100 * gate['relative_reduction']:.2f}%; favorable seeds "
                  f"{gate['favorable_confirmation_seeds']}/3; improved parents {gate['improved_validation_parents']}/6.",
                  "", "The JSON includes every screen, paired seed, parent, selected/final score, fast-flow speed proxy, direction angle, and runtime.",
                  "", *[f"- {line}" for line in summary["limitations"]], ""])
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
    for flag in ("protocol", "manifest", "config", "output-root", "diagnostic-proof",
                 "preflight", "fit-proof", "reference-queue"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args(argv)
    for name, value in vars(args).items():
        setattr(args, name, value.expanduser().resolve())
    output = args.output_root
    if (output.exists() or output.is_relative_to(args.reference_queue)
            or args.reference_queue.is_relative_to(output)):
        raise ValueError("Comparison output must be new and separate from reference artifacts")
    protocol = queue.read(args.protocol)
    _validate_protocol(protocol)
    manifest = queue.load_benchmark(args.manifest)
    queue._validate_manifest(manifest)
    if output.is_relative_to(Path(manifest["dataset_root"])):
        raise ValueError("Output must remain outside the frozen dataset")
    frozen = queue._source_hashes(ROOT)
    reference = _reference(args.reference_queue, manifest)
    source_changes = _source_changes(reference["source_sha256"], frozen)
    jobs = _jobs(args.manifest)
    candidates = {}
    old_cfg = queue.read(args.reference_queue / "screen_abgatr_lr0.0001" / "config.json")
    for job in jobs:
        candidates[job["name"]] = {}
        for lr in ([job["lr"]] if job["lr"] is not None else RATES):
            command = _command(output, job, lr, args.config)
            cfg = queue._resolved_config(command, manifest)
            _same_science(cfg, old_cfg)
            candidates[job["name"]][str(lr)] = {"command": command, "config": cfg}
    production = candidates[jobs[0]["name"]][str(RATES[0])]["config"]
    inputs = {str(path): queue.sha(path) for name, path in vars(args).items()
              if name not in ("output_root", "reference_queue")}
    inputs[str(Path(__file__).resolve())] = queue.sha(__file__)
    inputs.update(_diagnostic_proof(args.diagnostic_proof, manifest, reference["source_sha256"], frozen,
                  reference_run=args.reference_queue / "confirm_seed2345_abgatr", manifest_path=args.manifest))
    inputs.update(_gate_proof(args.preflight, args.manifest, manifest, frozen, production, preflight=True))
    inputs.update(_gate_proof(args.fit_proof, args.manifest, manifest, frozen, production, preflight=False))
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    queue.write(output / "protocol.json", protocol)
    queue.write(output / "frozen_sources.json", frozen)
    queue.write(output / "frozen_input_hashes.json", inputs)
    queue.write(output / "frozen_manifests.json", {str(args.manifest): manifest})
    queue.write(output / "frozen_job_candidates.json", candidates)
    queue.write(output / "reference.json", reference)
    queue.write(output / "source_changes.json", source_changes)
    core = {name: queue.sha(output / name) for name in (
        "protocol.json", "frozen_sources.json", "frozen_input_hashes.json", "frozen_manifests.json",
        "frozen_job_candidates.json", "reference.json", "source_changes.json")}
    started = time.monotonic()
    status = {"status": "starting", "started_at": queue.now(), "test_evaluations": 0,
              "jobs": jobs, "selected_learning_rate": None, "reference_queue": str(args.reference_queue),
              "protocol_sha256": queue.sha(args.protocol), "core_sha256": core}
    child = None
    completed_artifacts = {}

    def save():
        status.update(heartbeat_at=queue.now(), elapsed_seconds=time.monotonic() - started)
        temporary = output / "status.json.tmp"
        queue.write(temporary, status)
        temporary.replace(output / "status.json")

    def verify():
        if queue._source_hashes(ROOT) != frozen:
            raise RuntimeError("Frozen comparison source/config inventory changed")
        if any(queue.sha(path) != digest for path, digest in inputs.items()):
            raise RuntimeError("Frozen comparison input/prerequisite changed")
        if any(queue.sha(output / name) != digest for name, digest in core.items()):
            raise RuntimeError("Frozen comparison record changed")
        if any(queue.sha(path) != digest for path, digest in reference["artifact_sha256"].items()):
            raise RuntimeError("Original reference artifacts changed")
        if queue._source_hashes(Path(reference["repo_root"])) != reference["source_sha256"]:
            raise RuntimeError("Original reference source inventory changed")
        if queue.load_benchmark(args.manifest) != manifest:
            raise RuntimeError("Frozen dataset/manifest changed")
        for name, hashes in completed_artifacts.items():
            if queue._artifact_inventory(output / name) != hashes:
                raise RuntimeError("Previously completed comparison artifacts changed")

    def stop(signum, _frame):
        raise InterruptedError(f"Received {signal.Signals(signum).name}")

    save()
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    for signum in handlers:
        signal.signal(signum, stop)
    try:
        for job in jobs:
            verify()
            if job["stage"] == "confirmation":
                selected = _rates(jobs)
                if status["selected_learning_rate"] is None:
                    status["selected_learning_rate"] = selected
                    queue.write(output / "selected_learning_rate.json", selected)
                elif status["selected_learning_rate"] != selected:
                    raise RuntimeError("Frozen screen selection changed")
                job["lr"] = selected["lr"]
            candidate = candidates[job["name"]][str(job["lr"]) ]
            command = _command(output, job, job["lr"], args.config)
            if candidate != {"command": command, "config": queue._resolved_config(command, manifest)}:
                raise RuntimeError("Command/resolved configuration differs from frozen candidate")
            job.update(status="running", command=command, started_at=queue.now())
            status["status"] = "running"
            save()
            with (output / "logs" / f"{job['name']}.log").open("xb") as log:
                child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                job["pid"] = child.pid
                save()
                while True:
                    try:
                        job["exit_code"] = child.wait(timeout=15)
                        break
                    except subprocess.TimeoutExpired:
                        save()
            if job["exit_code"] != 0:
                raise RuntimeError(f"Child exited {job['exit_code']}; no automatic retry")
            verify()
            result, digest = queue._check_result(output / job["name"], job, candidate["config"], manifest, frozen)
            if digest != reference["sampling_by_seed"][str(job["seed"])]:
                raise RuntimeError("Candidate ordered supervision differs from paired original baseline")
            job.update(status="complete", finished_at=queue.now(), sampling_sha256=digest,
                       selection_score=result["selection_score"], selected_iteration=result["iter"])
            completed_artifacts[job["name"]] = queue._artifact_inventory(output / job["name"])
            queue.write(output / "completed_artifact_hashes.json", completed_artifacts)
            save()
        verify()
        # Revalidate every completed result before recomputing physical metrics.
        for job in jobs:
            queue._check_result(output / job["name"], job,
                                candidates[job["name"]][str(job["lr"])]["config"], manifest, frozen)
        summary = _make_summary(output, status, manifest, reference)
        verify()
        queue.write(output / "summary.json", summary)
        (output / "summary.md").write_text(_markdown(summary))
        status.update(status="complete", finished_at=queue.now(),
                      summary_sha256=queue.sha(output / "summary.json"))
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
