"""Bounded, frozen 28-run parent-held-out development replication.

No final-test evaluation, tuning, automatic extension, retry, or imported model
weights. Full cohorts and matched-count diversity arms use 125 geometry passes.
The final checkpoint is primary; validation-selected checkpoints are secondary.
"""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts import run_parent_queue as queue
from scripts import analyze_parent_queue as analysis

PROTOCOL = {
    "schema_version": 1, "kind": "parent_grouped_development_replication",
    "frozen_before_training": True, "folds": 4, "development_parents": 24,
    "reserved_test_parents": 6, "optimization_seed": 1234,
    "learning_rate": .0003, "baseline_iters": 6750, "diversity_iters": 2250,
    "diversity_draws_per_fold": 3, "eval_every": 450, "log_every": 100,
    "training_geometry_passes": 125, "supervised_interior_points": 4096,
    "targets": "velocity", "condition": "0.001", "field_norm": "global",
    "pooling_neighbors": "nearest32_radius", "eval_anchor_policy": "geometry_fps",
    "input_context": "sampled", "centroid_mode": "sampled", "augmentation": False,
    "physics_weight": 0, "initialization": "fresh_seeded", "test_evaluations": 0,
    "total_training_updates": 81000, "total_training_runs": 28,
    "primary_endpoint": "final_checkpoint_parent_macro_velocity_relative_l2",
    "secondary_endpoint": "validation_selected_checkpoint_parent_macro_velocity_relative_l2",
    "normalization_fit": "each run's training subset only; includes the total pipeline effect",
    "automatic_confirmation": False, "automatic_retry": False,
    "promising_coverage_gate": {"relative_error_reduction": .10, "favorable_parents": 16,
                               "favorable_fold_means": 3},
    "claim_scope": "Reused-parent development replication; not independent final testing, causal isolation of normalization, WSS, SOTA or novelty evidence",
}


def sources():
    values = queue._source_hashes(ROOT)
    for path in sorted(Path(__file__).parent.glob("*.py")):
        values[str(path.relative_to(ROOT))] = queue.sha(path)
    return values


def validate_protocol(protocol):
    if json.dumps(protocol, sort_keys=True) != json.dumps(PROTOCOL, sort_keys=True):
        raise ValueError("Protocol must equal the prespecified bounded replication")


def validate_config(cfg, job):
    expected = queue.read(ROOT / "runs/parent_followup_20261008/completion_snapshot/global_seed2345_geometry_fps/config.json")
    expected["seed"] = PROTOCOL["optimization_seed"]
    expected["train"]["iters"] = job["iters"]
    expected.pop("benchmark")
    actual = copy.deepcopy(cfg)
    actual.pop("benchmark")
    if actual != expected:
        raise ValueError("Replication changes scientific settings beyond fold, training subset, seed and declared budget")


def command(output, job):
    return queue._command(ROOT, output, job, PROTOCOL["learning_rate"]) + [
        "--config", str(ROOT / "configs/abgatr_geometry_fps.yaml")]


def plan_jobs(plan_path):
    """Read the immutable prepared plan, validating all manifest identities."""
    plan_path = Path(plan_path).resolve()
    plan = queue.read(plan_path)
    from benchmarks.parent_replication_20261010 import prepare_replication as preparation
    source_path = Path(plan["source_manifest"])
    if queue.sha(source_path) != plan["source_manifest_sha256"]:
        raise ValueError("Original source manifest changed")
    source = preparation.load_source(source_path, plan["source_data_root"])
    assignments = preparation.fold_assignments(source)
    if (source["inventory_sha256"] != plan["source_inventory_sha256"]
            or plan.get("fold_assignment_seed") != preparation.FOLD_SEED
            or plan.get("reserved_final_test_parent_ids") != assignments[0]["test"]):
        raise ValueError("Plan differs from original source inventory or reserved parents")
    folds = plan.get("folds", [])
    if (plan.get("complete") is not True or plan.get("kind") != "aneumo_grouped_development_replication"
            or plan.get("pilot_optimization_seed") != 1234 or len(folds) != 4):
        raise ValueError("Exactly four prepared folds are required")
    if any(queue.sha(plan_path.parent / path) != digest for path, digest in plan["metadata_artifact_sha256"].items()):
        raise ValueError("Prepared metadata changed")
    jobs, manifests, val_sets, test_rows = [], {}, [], None
    for fold_id, fold in enumerate(folds):
        if fold["fold_id"] != fold_id:
            raise ValueError("Fold order/identity differs from the declared plan")
        path = queue._resolve(fold["baseline_manifest"], plan_path.parent)
        if queue.sha(path) != fold["baseline_manifest_sha256"]:
            raise ValueError("Fold manifest changed")
        manifest = queue.load_benchmark(path)
        queue._validate_manifest(manifest)
        preparation._check_lineage(manifest, source, subset=False)
        for role in ("train", "val", "test"):
            ids = {row["parent_id"] for row in manifest["rows"] if row["partition"] == role}
            if ids != set(assignments[fold_id][role]) or ids != set(fold["parents"][role]):
                raise ValueError("Fold differs from frozen original-parent assignments")
        manifests[str(path)] = manifest
        val_sets.append({row["parent_id"] for row in manifest["rows"] if row["partition"] == "val"})
        tests = {queue._row_identity(row) for row in manifest["rows"] if row["partition"] == "test"}
        if test_rows is not None and tests != test_rows:
            raise ValueError("Reserved test parents or bytes changed between folds")
        test_rows = tests
        jobs.append({"name": f"fold{fold_id}_baseline", "stage": "baseline", "arm": "abgatr",
                     "fold": fold_id, "seed": 1234, "lr": .0003, "iters": 6750,
                     "manifest": str(path), "status": "queued"})
    all_parents = set.union(*val_sets)
    if len(all_parents) != 24 or sum(map(len, val_sets)) != 24:
        raise ValueError("Each of the 24 development parents must be held out exactly once")
    reserved = {row[2] for row in test_rows}
    for fold_id, fold in enumerate(folds):
        main_path = queue._resolve(fold["baseline_manifest"], plan_path.parent)
        main = manifests[str(main_path)]
        train = {row["parent_id"] for row in main["rows"] if row["partition"] == "train"}
        if train != all_parents - val_sets[fold_id] or train & reserved or all_parents & reserved:
            raise ValueError("Parent fold complement or reserved test separation failed")
        diversity_path = queue._resolve(fold["diversity_plan"], plan_path.parent)
        if queue.sha(diversity_path) != fold["diversity_plan_sha256"]:
            raise ValueError("Diversity plan changed")
        subset_manifests, entries = queue._load_diversity(diversity_path, main)
        manifests.update(subset_manifests)
        for entry in entries:
            jobs.append({"name": f"fold{fold_id}_rep{entry['replicate']}_{entry['kind']}",
                         "stage": "diversity", "arm": "abgatr", "fold": fold_id,
                         "subset_replicate": entry["replicate"], "subset_kind": entry["kind"],
                         "seed": 1234, "lr": .0003, "iters": 2250,
                         "manifest": entry["manifest"], "status": "queued"})
        # Exactly once per arm across draws; do not favor selected parent/variant IDs.
        for arm in ("wide", "narrow"):
            cases = [queue._row_identity(row) for entry in entries if entry["kind"] == arm
                     for row in subset_manifests[entry["manifest"]]["rows"] if row["partition"] == "train"]
            expected = {queue._row_identity(row) for row in main["rows"] if row["partition"] == "train"}
            if len(cases) != 54 or set(cases) != expected:
                raise ValueError("Subset draws must balance all 54 training geometries exactly once per arm")
    if len(jobs) != 28 or sum(job["iters"] for job in jobs) != 81000:
        raise ValueError("Run count or training budget differs from protocol")
    return jobs, manifests


def preflight(cfg, manifest):
    """Check actual full-cloud selectors for every eligible case and device fit."""
    import numpy as np
    import torch
    from scripts.run_parent_fit_gate import load_row, preflight as device_preflight
    from src.dataset import Normalizer, build_tensors
    from src.train_gen import _tensor_options
    from src.abgatr_anchors import geometry_fps_indices
    rows = [r for r in manifest["rows"] if r["partition"] in ("train", "val")]
    samples = [load_row(row, ("train", "val")) for row in rows]
    norm = Normalizer().fit([s for s in samples if s["partition"] == "train"])
    coverage = []
    for row, sample in zip(rows, samples):
        batch = build_tensors(sample, norm, device="cuda", **_tensor_options(cfg))
        selected = {}
        for region, mask in (("surface", "wall_mask"), ("volume", "interior_mask")):
            indices = geometry_fps_indices(batch["abgatr_pos"][batch[mask]], cfg["model"][region + "_anchors"])
            selected[region] = {"count": len(indices), "indices_sha256": hashlib.sha256(
                indices.cpu().numpy().astype("<i8").tobytes()).hexdigest()}
        coverage.append({"case_id": row["case_id"], "partition": row["partition"],
                         "source_sha256": row["sha256"], "selectors": selected})
        del batch
    del samples
    torch.cuda.empty_cache()
    result = device_preflight(cfg, manifest)
    result.update(selector_coverage=coverage, normalizer=norm.state(),
                  physical_pooling_radius_m=cfg["model"]["pooling_radius"] * norm.coord_scale,
                  coverage_policy="Each run's actual TRAIN-fitted normalization; no sample substitution")
    return result


def final_diagnostics(run, output, cfg, manifest):
    """Reload last.pt and save validation fields outside immutable training output."""
    import numpy as np
    import torch
    from scipy.spatial import cKDTree
    from scripts.evaluate_benchmark import _restore_normalizer
    from scripts.run_generalization import samples_from_manifest
    from src.dataset import build_tensors
    from src.models import build_model
    from src.train_gen import _tensor_options, evaluate
    checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    if checkpoint["cfg"] != cfg or checkpoint["it"] != cfg["train"]["iters"]:
        raise ValueError("Final checkpoint config/iteration mismatch")
    norm = _restore_normalizer(checkpoint)
    samples = samples_from_manifest(manifest, "val", False, "0.001")
    options = _tensor_options(cfg)
    first = build_tensors(samples[0], norm, device="cpu", **options)
    model = build_model(cfg, first["feat"].shape[1]).to("cuda")
    model.load_state_dict(checkpoint["model"], strict=True)
    output.mkdir(parents=True, exist_ok=False)
    metrics, cases = evaluate(model, samples, norm, torch.device("cuda"), targets="velocity",
                             return_cases=True, prediction_dir=output / "predictions/val", **options)
    original = queue.read(run / "last_per_case_metrics.json")["val"]
    if [c["case"] for c in cases] != [c["case"] for c in original]:
        raise ValueError("Final diagnostic case identity mismatch")
    for a, b in zip(cases, original):
        analysis._close(a["vel"], b["vel"], "Final checkpoint failed to reproduce per-case score")
    queue.write(output / "per_case_metrics.json", {"val": cases})
    parents = {key.split(":", 1)[1]: value["vel"] for key, value in metrics["per_group"].items()}
    spatial = analysis._spatial(output, manifest, parents)
    spatial["checkpoint"] = "last.pt"
    for values in spatial["parents"].values():
        values["final_relative_l2"] = values.pop("selected_relative_l2")
    regions = []
    for sample, case in zip(samples, cases):
        with np.load(output / case["prediction_file"], allow_pickle=False) as saved:
            xyz, pred, truth = saved["interior_xyz"], saved["velocity"], saved["true_velocity"]
        dist = cKDTree(sample["wall"][:, :3]).query(xyz)[0]
        bounds = np.quantile(dist, np.linspace(0, 1, 7))
        bins = np.searchsorted(bounds[1:-1], dist, side="right")
        groups = []
        for index in range(6):
            use = bins == index
            groups.append({"bin": index, "points": int(use.sum()),
                           "distance_bounds_m": [float(bounds[index]), float(bounds[index + 1])],
                           "metrics": analysis._spatial_one(pred[use], truth[use]) if use.any() else None})
        wall = sample["wall"][:, :3]
        regions.append({"case_id": str(sample["case"]), "parent_id": sample["parent_id"],
                        "wall_rms_radius_m": float(np.sqrt(np.mean(np.sum((wall-wall.mean(0))**2, axis=1)))),
                        "mean_inlet_speed_mps": float(np.linalg.norm(sample["inlet"][:, 4:7], axis=1).mean()),
                        "wall_distance_bins": groups})
    result = {"status": "complete", "test_evaluations": 0, "checkpoint_sha256": queue.sha(run / "last.pt"),
              "normalizer": checkpoint["norm"], "physical_pooling_radius_m": cfg["model"]["pooling_radius"] * norm.coord_scale,
              "final_spatial": spatial, "regional_cases": regions,
              "regional_scope": "Six per-geometry nearest-wall-vertex distance quantiles; ties may empty bins. Fastest10percent and direction reference thresholds are recalculated WITHIN each bin. Not wall traction or exact continuous-surface distance"}
    queue.write(output / "result.json", result)
    return result


def summarize(records):
    if len(records) != 28:
        raise ValueError("A completed comparison requires all 28 runs")
    by_name = {r["name"]: r for r in records}
    if len(by_name) != 28:
        raise ValueError("Duplicate run identity")
    parents, folds, pairs = {}, [], []
    for fold in range(4):
        baseline = by_name[f"fold{fold}_baseline"]
        fold_parents = set(baseline["final_parent_errors"])
        if len(fold_parents) != 6 or set(parents) & fold_parents:
            raise ValueError("Held-out parent overlap or missing parent")
        for rep in range(1, 4):
            wide, narrow = [by_name[f"fold{fold}_rep{rep}_{arm}"] for arm in ("wide", "narrow")]
            if any(set(r["final_parent_errors"]) != fold_parents for r in (wide, narrow)):
                raise ValueError("Diversity validation parents differ")
            pairs.append({"fold": fold, "replicate": rep, "wide_minus_narrow": statistics.mean(
                wide["final_parent_errors"][p] - narrow["final_parent_errors"][p] for p in fold_parents)})
        for parent in sorted(fold_parents):
            row = {"fold": fold, "baseline_final": baseline["final_parent_errors"][parent]}
            for arm in ("wide", "narrow"):
                row[arm + "_final"] = statistics.mean(by_name[f"fold{fold}_rep{rep}_{arm}"]["final_parent_errors"][parent]
                                                      for rep in range(1, 4))
            row["wide_minus_narrow"] = row["wide_final"] - row["narrow_final"]
            parents[parent] = row
        folds.append({"fold": fold, "wide_minus_narrow": statistics.mean(parents[p]["wide_minus_narrow"] for p in fold_parents)})
    aggregate = {key: statistics.mean(p[key] for p in parents.values()) for key in
                 ("baseline_final", "wide_final", "narrow_final", "wide_minus_narrow")}
    if aggregate["narrow_final"] <= 0:
        raise ValueError("Relative reduction requires positive reference error")
    reduction = 1 - aggregate["wide_final"] / aggregate["narrow_final"]
    favorable_parents = sum(r["wide_minus_narrow"] < 0 for r in parents.values())
    favorable_folds = sum(r["wide_minus_narrow"] < 0 for r in folds)
    gate = {"relative_error_reduction": reduction, "favorable_parents": favorable_parents,
            "favorable_fold_means": favorable_folds,
            "promising": reduction >= .10 and favorable_parents >= 16 and favorable_folds >= 3,
            "automatic_confirmation": False}
    return {"status": "complete", "test_evaluations": 0, "primary": aggregate, "parents": parents,
            "folds": folds, "all_subset_pairs": pairs, "coverage_gate": gate, "records": records,
            "limitations": [PROTOCOL["claim_scope"],
                "All folds and draws use optimization seed1234; overlapping training folds/draws are not independent repeats.",
                "Parent means average three variants, then three subset draws, then 24 parents; no significance test is implied.",
                "Each subset fits its own normalizer: contrast includes changed input/loss scaling and physical pooling radius.",
                "Full54 versus wide18 changes total updates; only wide18 versus narrow18 matches both sample count and updates.",
                "Poor training fit limits interpretation of a negative coverage result; no convergence claim.",
                "Regional diagnostics use point weighting; bulk velocity does not validate WSS gradients."]}


def worker(args):
    cfg, manifest = queue.read(args.config), queue.load_benchmark(args.manifest)
    job = {"iters": cfg["train"]["iters"]}
    validate_config(cfg, job)
    before = sources()
    if args.worker == "preflight":
        args.output.mkdir(parents=True, exist_ok=False)
        result = preflight(cfg, manifest)
        queue.write(args.output / "result.json", result)
    else:
        final_diagnostics(args.run, args.output, cfg, manifest)
    if sources() != before:
        raise RuntimeError("Source changed during diagnostic")
    queue.write(args.output / "completion.json", {"status": "complete", "source_sha256": before,
        "manifest_sha256": queue.sha(args.manifest), "config_sha256": queue.sha(args.config),
        "result_sha256": queue.sha(args.output / "result.json")})


def check_worker(directory, config, manifest, frozen):
    expected = {"status": "complete", "source_sha256": frozen,
                "manifest_sha256": queue.sha(manifest), "config_sha256": queue.sha(config),
                "result_sha256": queue.sha(directory / "result.json")}
    if queue.read(directory / "completion.json") != expected:
        raise RuntimeError("Worker source/config/manifest/result binding failed")


def runtime():
    from importlib import metadata
    import platform
    from src.abgatr_adapter import PINNED_REVISIONS
    names = ("torch", "numpy", "scipy", "xformers", "gatr", "lab_gatr", "torch-geometric", "opt_einsum")
    revisions = {name: json.loads(metadata.distribution(name).read_text("direct_url.json") or "{}")
                 .get("vcs_info", {}).get("commit_id") for name in PINNED_REVISIONS}
    if revisions != PINNED_REVISIONS:
        raise RuntimeError("Unverified upstream dependency revisions")
    return {"versions": {"python": platform.python_version(), "torch": metadata.version("torch"),
                         "numpy": metadata.version("numpy")},
            "dependency_versions": {name: metadata.version(name) for name in names},
            "dependency_revisions": revisions}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--worker", choices=("preflight", "diagnostics"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args(argv)
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.resolve())
    if args.worker:
        return worker(args)
    if args.plan is None or args.protocol is None:
        parser.error("--plan and --protocol are required")
    validate_protocol(queue.read(args.protocol))
    original_hash = queue.read(ROOT / "runs/parent_followup_20261008/completion_snapshot/global_seed2345_geometry_fps/config.json")["benchmark"]["manifest_sha256"]
    if queue.read(args.plan)["source_manifest_sha256"] != original_hash:
        raise ValueError("Replication source is not the completed baseline's original benchmark")
    jobs, manifests = plan_jobs(args.plan)
    frozen = sources()
    environment = runtime()
    output = args.output
    if output.exists() or any(output.is_relative_to(Path(m["dataset_root"])) for m in manifests.values()):
        raise ValueError("Output must be new and outside every dataset")
    candidates = {}
    for job in jobs:
        cmd = command(output, job)
        cfg = queue._resolved_config(cmd, manifests[job["manifest"]])
        validate_config(cfg, job)
        candidates[job["name"]] = {"command": cmd, "config": cfg}
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "configs", "preflights", "diagnostics"):
        (output / name).mkdir()
    inputs = {str(path): queue.sha(path) for path in [args.plan, args.protocol,
        Path(queue.read(args.plan)["source_manifest"]),
        ROOT / "runs/parent_followup_20261008/completion_snapshot/global_seed2345_geometry_fps/config.json",
        *args.plan.parent.rglob("*.json"), *args.plan.parent.rglob("*.csv")]}
    payloads = {"protocol.json": PROTOCOL, "frozen_sources.json": frozen,
                "frozen_manifests.json": manifests, "frozen_input_hashes.json": inputs,
                "frozen_candidates.json": candidates, "environment.json": environment}
    for name, payload in payloads.items():
        queue.write(output / name, payload)
    for name, candidate in candidates.items():
        queue.write(output / "configs" / f"{name}.json", candidate["config"])
    core = {str(p): queue.sha(p) for p in [*(output / "configs").glob("*.json"), *[output/n for n in payloads]]}
    status = {"status": "starting", "started_at": queue.now(), "jobs": jobs,
              "core_sha256": core,
              "test_evaluations": 0, "training_updates_planned": 81000,
              "discarded_preflight_updates_planned": 28, "completed_jobs": 0,
              "same_weight_historical_comparison": "Separate diagnostic; requires unavailable historical checkpoints and is not fabricated by retraining"}
    child, completed, records, model_provenance = None, {}, [], None
    started = time.monotonic()

    def save():
        status.update(heartbeat_at=queue.now(), elapsed_seconds=time.monotonic()-started)
        temp = output / "status.json.tmp"
        queue.write(temp, status)
        temp.replace(output / "status.json")

    def verify():
        if sources() != frozen:
            raise RuntimeError("Frozen source changed")
        if runtime() != environment:
            raise RuntimeError("Frozen dependency environment changed")
        if any(queue.sha(p) != digest for p, digest in {**inputs, **core}.items()):
            raise RuntimeError("Frozen plan/config/input changed")
        for path, manifest in manifests.items():
            if queue.load_benchmark(path) != manifest:
                raise RuntimeError("Frozen data/cohort changed")
        for name, inventory in completed.items():
            if queue._artifact_inventory(output / name) != inventory:
                raise RuntimeError("Completed artifacts changed")

    def launch(label, cmd, job):
        nonlocal child
        if "--evaluate-test" in cmd:
            raise ValueError("Final-test evaluation prohibited")
        status.update(active_job=job["name"], phase=label, status="running")
        save()
        with (output / "logs" / f"{label}_{job['name']}.log").open("xb") as log:
            child = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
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
    save()
    try:
        for job in jobs:
            verify()
            name, manifest = job["name"], manifests[job["manifest"]]
            cfg_path = output / "configs" / f"{name}.json"
            cfg = candidates[name]["config"]
            job.update(status="running", started_at=queue.now())
            base = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(cfg_path),
                    "--manifest", job["manifest"]]
            launch("preflight", base + ["--worker", "preflight", "--output", str(output / "preflights" / name)], job)
            check_worker(output / "preflights" / name, cfg_path, Path(job["manifest"]), frozen)
            proof = queue.read(output / "preflights" / name / "result.json")
            expected_cases = {r["case_id"] for r in manifest["rows"] if r["partition"] in ("train", "val")}
            if (proof.get("preflight_passed") is not True or proof.get("test_arrays_loaded") != 0
                    or proof.get("optimizer_state_discarded") is not True
                    or {r["case_id"] for r in proof["selector_coverage"]} != expected_cases):
                raise RuntimeError("Incomplete or invalid cohort preflight")
            completed[f"preflights/{name}"] = queue._artifact_inventory(output / "preflights" / name)
            verify()
            launch("training", candidates[name]["command"], job)
            result, digest = queue._check_result(output/name, job, cfg, manifest, frozen)
            metadata = queue.read(output/name/"run_metadata.json")
            provenance = metadata["model_provenance"]
            if (metadata["versions"] != environment["versions"]
                    or provenance["dependency_versions"] != environment["dependency_versions"]
                    or provenance["dependency_revisions"] != environment["dependency_revisions"]
                    or provenance.get("eval_anchor_policy") != "geometry_fps"
                    or provenance.get("pooling_neighbors") != "nearest32_radius"):
                raise RuntimeError("Child runtime/model provenance differs from the frozen recipe")
            if model_provenance is None:
                model_provenance = provenance
                queue.write(output/"model_provenance.json", provenance)
                core[str(output/"model_provenance.json")] = queue.sha(output/"model_provenance.json")
            elif provenance != model_provenance:
                raise RuntimeError("Model provenance changed between children")
            selected = analysis._case_metrics(output/name, manifest, result["val"])
            last = analysis._case_metrics(output/name, manifest, result["last"]["val"], last=True)
            analysis._curve(output/name, job, result)
            completed[name] = queue._artifact_inventory(output/name)
            verify()
            launch("diagnostics", base + ["--worker", "diagnostics", "--run", str(output/name),
                                          "--output", str(output/"diagnostics"/name)], job)
            check_worker(output/"diagnostics"/name, cfg_path, Path(job["manifest"]), frozen)
            diagnostic = queue.read(output/"diagnostics"/name/"result.json")
            if diagnostic["normalizer"] != proof["normalizer"]:
                raise RuntimeError("Actual normalizer differs from preflight")
            completed[f"diagnostics/{name}"] = queue._artifact_inventory(output/"diagnostics"/name)
            records.append({"name": name, "fold": job["fold"], "stage": job["stage"],
                "subset_kind": job.get("subset_kind"), "subset_replicate": job.get("subset_replicate"),
                "selected_parent_errors": selected, "final_parent_errors": last,
                "selected_parent_macro": result["val"]["group_macro"]["vel"],
                "final_parent_macro": result["last"]["val"]["group_macro"]["vel"],
                "final_train_parent_macro": result["last"]["train"]["group_macro"]["vel"],
                "selected_iteration": result["iter"], "sampling_sha256": digest,
                "normalizer": diagnostic["normalizer"], "physical_pooling_radius_m": diagnostic["physical_pooling_radius_m"],
                "final_spatial_parent_macro": diagnostic["final_spatial"]["parent_macro"],
                "wall_s": result["wall_s"], "optimizer_updates": job["iters"]})
            verify()
            job.update(status="complete", finished_at=queue.now(), final_parent_macro=records[-1]["final_parent_macro"])
            status["completed_jobs"] += 1
            queue.write(output/"completed_artifact_hashes.json", completed)
            queue.write(output/"completed_records.json", records)
            save()
        summary = summarize(records)
        queue.write(output/"summary.json", summary)
        lines = ["Completed grouped development replication. Final-test evaluations: 0.", "",
                 "Primary final-checkpoint velocity error (equal parent means):", ""]
        lines.extend(f"- {name}: {100*summary['primary'][name]:.2f}%" for name in ("baseline_final", "wide_final", "narrow_final"))
        lines.extend(["", f"Prespecified coverage-development gate: {summary['coverage_gate']['promising']}.", "",
                      *summary["limitations"], ""])
        (output/"summary.md").write_text("\n".join(lines))
        status.update(status="complete", phase="complete", finished_at=queue.now(), active_job=None)
        save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            import os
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
