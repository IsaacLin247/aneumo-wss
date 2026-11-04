"""Frozen parent-exclusive development queue; held-out test fields stay unloaded.

Six learning-rate screens select one rate per arm, followed by nine fresh-seed
confirmations and six prespecified parent-diversity runs. No budget extensions,
test evaluation, retries, or overwrite of a prior output directory. An explicit
bound amendment may import the known completed prefix into a new directory.
"""
import argparse
import copy
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_generalization import configuration, parser as training_parser
from src.benchmark import load_benchmark
from src.train_gen import resolve_fluid

ARMS = {"control": ("transolver", "sampled", "sampled"),
        "full_fixed": ("transolver", "full", "fixed"),
        "abgatr": ("abgatr", "sampled", "sampled")}
RATES = {"control": [0.0003, 0.001], "full_fixed": [0.0003, 0.001],
         "abgatr": [0.0001, 0.0003]}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _source_hashes(repo):
    paths = [*sorted((repo / "src").glob("*.py")),
             *sorted((repo / "scripts").glob("*.py")),
             *sorted((repo / "configs").glob("*.yaml"))]
    return {str(path.relative_to(repo)): sha(path) for path in paths}


def _validate_protocol(protocol):
    required = {"schema_version": 1, "frozen_before_training": True,
                "condition": "0.001", "screen_seed": 1234,
                "confirmation_seeds": [2345, 3456, 4567], "iters": 6750,
                "diversity_iters": 2250, "eval_every": 450, "log_every": 100,
                "supervised_interior_points": 4096, "arms": list(ARMS),
                "learning_rates": RATES, "diversity_seed": 2345,
                "augmentation": False, "physics_weight": 0,
                "targets": "velocity", "test_evaluations": 0}
    for key, expected in required.items():
        if protocol.get(key) != expected or (isinstance(expected, bool)
                                             and type(protocol.get(key)) is not bool):
            raise ValueError(f"Frozen protocol requires {key}={expected!r}")
        if type(expected) is int and type(protocol.get(key)) is not int:
            raise ValueError(f"Protocol {key} must be an integer")
    if not str(protocol.get("claim_scope", "")).strip():
        raise ValueError("A nonempty claim_scope is required")


def _row_identity(row):
    return tuple(row[key] for key in ("case_id", "condition", "parent_id", "sha256", "size_bytes"))


def _validate_manifest(manifest, *, train_parents=18, variants=3):
    if (manifest.get("mode") != "parent_exclusive"
            or manifest.get("ready_for_parent_exclusive") is not True
            or manifest.get("conditions") != ["0.001"]):
        raise ValueError("A verified, single-condition parent-exclusive manifest is required")
    for partition, parents, count in (("train", train_parents, variants),
                                      ("val", 6, 3), ("test", 6, 3)):
        rows = [row for row in manifest["rows"] if row["partition"] == partition]
        frequencies = Counter(row["parent_id"] for row in rows)
        if len(frequencies) != parents or set(frequencies.values()) != {count}:
            raise ValueError(f"Wrong parent/variant counts for {partition}")


def _resolve(path, base):
    candidate = Path(path)
    return (candidate if candidate.is_absolute() else base / candidate).resolve()


def _load_diversity(plan_path, main):
    plan_path = Path(plan_path)
    plan = read(plan_path)
    if plan.get("schema_version") != 1 or len(plan.get("replicates", [])) != 3:
        raise ValueError("Diversity plan requires exactly three frozen subset replicates")
    if [r.get("replicate") for r in plan["replicates"]] != [1, 2, 3]:
        raise ValueError("Diversity replicates must be ordered 1, 2, 3")
    main_train = {_row_identity(r) for r in main["rows"] if r["partition"] == "train"}
    manifests, entries, signatures = {}, [], set()
    for replicate in plan["replicates"]:
        chosen = []
        for kind, parent_count, variants in (("wide", 18, 1), ("narrow", 6, 3)):
            path = _resolve(replicate[f"{kind}_manifest"], plan_path.parent)
            manifest = load_benchmark(path)
            _validate_manifest(manifest, train_parents=parent_count, variants=variants)
            for partition in ("val", "test"):
                if ({_row_identity(r) for r in manifest["rows"] if r["partition"] == partition}
                        != {_row_identity(r) for r in main["rows"] if r["partition"] == partition}):
                    raise ValueError("Diversity subsets must preserve original validation/test cases and bytes")
            identities = {_row_identity(r) for r in manifest["rows"] if r["partition"] == "train"}
            if not identities <= main_train:
                raise ValueError("Diversity training sample was not in original training cohort")
            chosen.append(tuple(sorted(identities)))
            manifests[str(path)] = manifest
            entries.append({"replicate": replicate["replicate"], "kind": kind, "manifest": str(path)})
        signature = tuple(chosen)
        if signature in signatures:
            raise ValueError("Subset replicates must not repeat the same pair of cohorts")
        signatures.add(signature)
    return manifests, entries


def _validate_gates(gates_path, manifest_path, frozen):
    """Require bound passing artifacts; freeze every artifact checked here."""
    gates_path, manifest_path = Path(gates_path), Path(manifest_path)
    bundle = read(gates_path)
    expected_hash = sha(manifest_path)
    manifest = load_benchmark(manifest_path)
    if bundle.get("schema_version") != 1 or bundle.get("manifest_sha256") != expected_hash:
        raise ValueError("Gates bundle does not identify the exact main manifest")
    paths = [gates_path]
    audit_path = _resolve(bundle["data_audit"], gates_path.parent)
    audit = read(audit_path)
    if (audit.get("passed") is not True or audit.get("manifest_sha256") != expected_hash
            or audit.get("inventory_sha256") != manifest["inventory_sha256"]
            or audit.get("partitions_opened") != ["train"]):
        raise ValueError("Dataset audit did not pass for this manifest")
    paths.append(audit_path)
    for category in ("fit_gates", "preflights"):
        if set(bundle.get(category, {})) != set(ARMS):
            raise ValueError("Exactly three arm-specific fit and GPU gates are required")
        for arm, (model, context, center) in ARMS.items():
            directory = _resolve(bundle[category][arm], gates_path.parent)
            if directory.is_file():
                directory = directory.parent
            is_preflight = category == "preflights"
            result_name = "preflight.json" if is_preflight else "result.json"
            result, completion, provenance, cfg = [read(directory / name) for name in
                (result_name, "completion.json", "source_provenance.json", "config.json")]
            if (result.get("preflight_passed" if is_preflight else "passed") is not True
                    or completion.get("status") != "complete" or completion.get("passed") is not True
                    or completion.get("preflight") is not is_preflight or completion.get("arm") != arm
                    or completion.get("result_sha256") != sha(directory / result_name)):
                raise ValueError(f"Fit/GPU gate did not pass or result binding differs: {arm}/{category}")
            if provenance.get("manifest_sha256") != expected_hash:
                raise ValueError("Gate artifact is not bound to this manifest")
            if (result.get("manifest_sha256") != expected_hash or result.get("arm") != arm
                    or result.get("inventory_sha256") != manifest["inventory_sha256"]
                    or provenance.get("inventory_sha256") != manifest["inventory_sha256"]
                    or result.get("config_sha256") != sha(directory / "config.json")
                    or read(directory / "loaded_manifest.json") != manifest):
                raise ValueError("Gate result/configuration/inventory binding mismatch")
            if result.get("test_evaluations") != 0 or result.get("validation_evaluations") != 0:
                raise ValueError("Gate evaluated held-out solution fields")
            if (cfg["model"]["kind"] != model or cfg["train"].get("input_context") != context
                    or cfg["train"].get("centroid_mode") != center
                    or cfg["train"].get("targets") != "velocity"
                    or cfg["train"].get("field_norm") != "global"
                    or cfg["augment"].get("enabled") is not False
                    or cfg["augment"].get("n_sensors") != 4096
                    or cfg["physics"].get("weight") != 0):
                raise ValueError("Gate configuration differs from declared arm")
            if not cfg.get("device", "").startswith("cuda"):
                raise ValueError("Production fit/preflight gates require GPU execution")
            default = configuration(training_parser().parse_args([
                "--manifest", str(manifest_path), "--model", model, "--boundary-features",
                "--input-context", context, "--centroid-mode", center, "--cache-geometry"]))
            if cfg["model"] != default["model"]:
                raise ValueError("Gate architecture differs from the frozen production model")
            sources = provenance.get("source_sha256", {})
            expected_sources = {k: v for k, v in frozen.items() if k.startswith("src/") or
                                k in ("scripts/run_parent_fit_gate.py", "scripts/run_generalization.py")}
            if sources != expected_sources or result.get("source_sha256") != sources:
                raise ValueError("Fit gate source differs from frozen experiment source")
            for name in (result_name, "completion.json", "source_provenance.json", "config.json", "loaded_manifest.json"):
                paths.append(directory / name)
            if is_preflight:
                if result.get("test_arrays_loaded") != 0 or result.get("optimizer_state_discarded") is not True:
                    raise ValueError("GPU preflight violated its disposable-state/test policy")
            else:
                if result.get("arm") != arm:
                    raise ValueError("Fit result belongs to another arm")
                gate = result.get("gate", {})
                if gate.get("max_relative_l2") != 0.25 or gate.get("min_relative_reduction") != 0.5:
                    raise ValueError("Fit gate thresholds differ from frozen requirements")
                best, initial = result["best"]["vel"], result["initial"]["vel"]
                if (not math.isfinite(best) or not math.isfinite(initial)
                        or initial <= 0 or best < 0 or best > 0.25 or 1.0 - best / initial < 0.5):
                    raise ValueError("Fit gate metrics do not meet declared thresholds")
                loaded = read(directory / "loaded_samples.json")
                if (len(loaded) != 1 or loaded[0]["partition"] != "train"
                        or loaded[0] not in manifest["rows"]):
                    raise ValueError("Fit gate loaded an unexpected or held-out sample")
                paths.extend([directory / "selection.json", directory / "loaded_samples.json"])
                checkpoints = result.get("checkpoint_sha256", {})
                if set(checkpoints) != {"best.pt", "last.pt"}:
                    raise ValueError("Fit gate lacks checkpoint hash bindings")
                for name, expected in checkpoints.items():
                    path = directory / name
                    if sha(path) != expected:
                        raise ValueError("Fit gate checkpoint checksum mismatch")
                    paths.append(path)
    return {str(path): sha(path) for path in paths}


def _command(repo, root, job, lr):
    model, context, center = ARMS[job["arm"]]
    command = [sys.executable, "-u", str(repo / "scripts/run_generalization.py"),
               "--manifest", job["manifest"], "--model", model, "--targets", "velocity",
               "--condition", "0.001", "--device", "cuda", "--iters", str(job["iters"]),
               "--eval-every", "450", "--log-every", "100", "--seed", str(job["seed"]),
               "--n-sensors", "4096", "--input-context", context, "--centroid-mode", center,
               "--cache-geometry", "--report-last", "--boundary-features",
               "--frame", "center", "--field-norm", "global", "--lr", str(lr),
               "--run-dir", str(root / job["name"])]
    return command


def _resolved_config(command, manifest):
    args = training_parser().parse_args(command[3:])
    if args.evaluate_test:
        raise ValueError("Test evaluation is prohibited")
    cfg = configuration(args)
    # The trainer persists this task-dependent default in config.json. Resolve
    # it here too, without replacing explicit values that must remain checked.
    cfg["train"].setdefault("selection_metric", "vel" if cfg["train"].get("targets", "all") == "velocity" else "wss")
    cfg["fluid"] = resolve_fluid(cfg["fluid"])
    cfg["benchmark"] = {"mode": manifest["mode"], "manifest_path": str(Path(args.manifest).resolve()),
                        "manifest_sha256": sha(args.manifest), "selected_condition": "0.001"}
    return cfg


def _jobs(manifest_path, diversity):
    jobs = [{"name": "retrieval", "stage": "retrieval", "manifest": str(manifest_path), "status": "queued"}]
    for arm, rates in RATES.items():
        for lr in rates:
            jobs.append({"name": f"screen_{arm}_lr{lr:g}", "stage": "screen", "arm": arm,
                         "seed": 1234, "lr": lr, "iters": 6750,
                         "manifest": str(manifest_path), "status": "queued"})
    for seed in (2345, 3456, 4567):
        for arm in ARMS:
            jobs.append({"name": f"confirm_seed{seed}_{arm}", "stage": "confirmation", "arm": arm,
                         "seed": seed, "lr": None, "iters": 6750,
                         "manifest": str(manifest_path), "status": "queued"})
    for entry in diversity:
        jobs.append({"name": f"diversity_rep{entry['replicate']}_{entry['kind']}",
                     "stage": "diversity", "arm": "abgatr", "seed": 2345, "lr": None,
                     "iters": 2250, "manifest": entry["manifest"], "status": "queued",
                     "subset_replicate": entry["replicate"], "subset_kind": entry["kind"]})
    return jobs


def _select_rates(jobs):
    selected = {}
    for arm, rates in RATES.items():
        screens = [j for j in jobs if j["stage"] == "screen" and j["arm"] == arm]
        if (len(screens) != 2 or {j["lr"] for j in screens} != set(rates)
                or any(j["status"] != "complete" for j in screens)):
            raise RuntimeError("All six rate screens must complete before rate selection")
        winner = min(screens, key=lambda j: (j["selection_score"], j["lr"]))
        selected[arm] = {"lr": winner["lr"], "selected_from": winner["name"],
                         "selection_score": winner["selection_score"],
                         "selected_iteration": winner["selected_iteration"],
                         "learned_checkpoint": winner["selected_iteration"] > 0}
    return selected


def _check_loaded(run, manifest):
    if read(run / "loaded_manifest.json") != manifest:
        raise RuntimeError("Child loaded manifest differs from frozen manifest")
    expected = [r for r in manifest["rows"] if r["partition"] in ("train", "val")]
    if read(run / "loaded_samples.json") != expected:
        raise RuntimeError("Child loaded unexpected samples or held-out test fields")
    if (run / "predictions" / "test").exists():
        raise RuntimeError("Child wrote test predictions")


def _check_result(run, job, cfg, manifest, frozen):
    _check_loaded(run, manifest)
    result = read(run / "result.json")
    provenance = read(run / "source_provenance.json")
    if "test" in result or result.get("test_evaluations", 0) != 0:
        raise RuntimeError("Child evaluated held-out test data")
    recorded = provenance.get("source_sha256", {})
    if job["stage"] == "retrieval":
        keys = ["scripts/run_retrieval.py", "scripts/run_generalization.py", "src/benchmark.py",
                "src/dataset.py", "src/train_gen.py"]
        if recorded != {key: frozen[key] for key in keys}:
            raise RuntimeError("Retrieval provenance differs from source freeze")
        if provenance.get("manifest_sha256") != sha(job["manifest"]):
            raise RuntimeError("Retrieval manifest hash mismatch")
        score = result["val"]["group_macro"]["vel"]
        if not math.isfinite(score) or score < 0:
            raise RuntimeError("Invalid retrieval validation metric")
        return result, None
    if read(run / "config.json") != cfg:
        raise RuntimeError("Child resolved configuration differs from frozen candidate")
    metadata = read(run / "run_metadata.json")
    expected_sources = {k: v for k, v in frozen.items()
                        if k.startswith("src/") or k == "scripts/run_generalization.py"}
    if recorded != expected_sources or metadata.get("source_sha256") != {
            Path(k).name: v for k, v in frozen.items() if k.startswith("src/")}:
        raise RuntimeError("Child source differs from frozen experiment")
    if (metadata.get("status") != "complete" or metadata.get("test_evaluations") != 0
            or metadata.get("reload_verified") is not True or result.get("reload_verified") is not True
            or set(metadata.get("cohorts", {})) != {"train", "val"}
            or set(metadata.get("cohort_provenance", {})) != {"train", "val"}):
        raise RuntimeError("Child is incomplete, unverified, or loaded test fields")
    for partition in ("train", "val"):
        expected_rows = [r for r in manifest["rows"] if r["partition"] == partition]
        records = metadata["cohort_provenance"][partition]
        actual = [(str(r["case"]), r["parent_id"], r["partition"], r["source_sha256"]) for r in records]
        expected = [(r["case_id"], r["parent_id"], partition, r["sha256"]) for r in expected_rows]
        if actual != expected or metadata["cohorts"][partition] != [Path(r["path"]).stem for r in expected_rows]:
            raise RuntimeError("Child cohort provenance mismatch")
    for name in ("best.pt", "last.pt"):
        if metadata.get("checkpoint_sha256", {}).get(name) != sha(run / name):
            raise RuntimeError(f"Child checkpoint hash mismatch: {name}")
    budget = job["iters"]
    selected = result.get("iter")
    if (type(selected) is not int or selected not in range(0, budget + 1, 450)
            or metadata.get("best_iter") != selected or result.get("last_iter") != budget
            or metadata.get("last_iter") != budget or result.get("last", {}).get("iter") != budget
            or result.get("targets") != "velocity" or result.get("selection_metric") != "vel"
            or result.get("selection_aggregation") != "group_macro"):
        raise RuntimeError("Child selection or update budget mismatch")
    for metrics in (result["train"], result["val"], result["last"]["train"], result["last"]["val"]):
        if any(not math.isfinite(value) or value < 0 for value in
               (metrics["vel"], metrics["group_macro"]["vel"])):
            raise RuntimeError("Child contains invalid velocity errors")
    if not math.isclose(result["selection_score"], result["val"]["group_macro"]["vel"],
                        rel_tol=1e-6, abs_tol=1e-8):
        raise RuntimeError("Selection score differs from reloaded validation score")
    sampling = result.get("sampling", {})
    digest = sampling.get("sha256")
    if (sampling.get("available") is not True or sampling.get("updates") != budget
            or metadata.get("sampling") != sampling
            or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        raise RuntimeError("Missing or invalid ordered supervision digest")
    if not math.isfinite(result["wall_s"]) or result["wall_s"] < 0:
        raise RuntimeError("Invalid child wall time")
    return result, digest


CONTINUATION_CORE = ("status.json", "protocol.json", "frozen_sources.json",
                     "frozen_input_hashes.json", "frozen_manifests.json", "frozen_job_candidates.json")
CONTINUATION_IMPORTS = ("retrieval", "screen_control_lr0.0003")
CONTINUATION_SOURCE_ALLOWLIST = {"scripts/run_parent_queue.py", "scripts/analyze_parent_queue.py"}


def _artifact_inventory(directory):
    """Freeze every regular artifact, including predictions and hidden lock records."""
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Import directory must be a real directory")
    records = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinked import artifacts are prohibited")
        if path.is_file():
            records[str(path.relative_to(directory))] = sha(path)
        elif not path.is_dir():
            raise ValueError("Import artifacts must be regular files")
    if not records:
        raise ValueError("Import directory is empty")
    return records


def _command_at_directory(command, directory):
    result = list(command)
    if result.count("--run-dir") != 1 or "--evaluate-test" in result:
        raise ValueError("Expected one validation-only run directory argument")
    result[result.index("--run-dir") + 1] = str(directory)
    return result


def _prepare_continuation(old_root, amendment_path, new_root, protocol, manifests,
                          frozen_sources, frozen_inputs, jobs, candidates):
    """Admit only the known two-job prefix; never change the failed original queue."""
    old_root, new_root, amendment_path = map(lambda p: Path(p).resolve(),
                                           (old_root, new_root, amendment_path))
    if (new_root.exists() or new_root.is_relative_to(old_root) or old_root.is_relative_to(new_root)):
        raise ValueError("Continuation must use a new, nonoverlapping output directory")
    amendment = read(amendment_path)
    core = {name: sha(old_root / name) for name in CONTINUATION_CORE}
    if (amendment.get("schema_version") != 1
            or amendment.get("kind") != "parent_queue_config_default_recovery"
            or amendment.get("source_queue") != str(old_root)
            or amendment.get("imported_jobs") != list(CONTINUATION_IMPORTS)
            or amendment.get("original_core_sha256") != core):
        raise ValueError("Continuation amendment does not bind the original queue")
    old_sources = read(old_root / "frozen_sources.json")
    if set(old_sources) != set(frozen_sources):
        raise ValueError("Continuation cannot add or delete frozen source files")
    changes = {name: {"before": old_sources[name], "after": frozen_sources[name]}
               for name in frozen_sources if old_sources[name] != frozen_sources[name]}
    if (not changes or not set(changes) <= CONTINUATION_SOURCE_ALLOWLIST
            or amendment.get("source_changes") != changes):
        raise ValueError("Only explicitly bound queue/analyzer orchestration changes are allowed")
    old_inputs = read(old_root / "frozen_input_hashes.json")
    if (read(old_root / "protocol.json") != protocol or old_inputs != frozen_inputs
            or read(old_root / "frozen_manifests.json") != manifests):
        raise ValueError("Continuation changed the protocol, manifests, or prerequisite inputs")
    if any(sha(path) != digest for path, digest in old_inputs.items()):
        raise ValueError("Original frozen input changed")
    status = read(old_root / "status.json")
    if (status.get("status") != "halted" or status.get("test_evaluations") != 0
            or status.get("selected_learning_rates") != {}
            or status.get("protocol_sha256") != sha(old_root / "protocol.json")):
        raise ValueError("Expected the original halted, untuned validation-only queue")
    old_jobs = status.get("jobs", [])
    if len(old_jobs) != 22 or len(jobs) != 22:
        raise ValueError("Continuation requires the unchanged 22-job plan")
    old_candidates = read(old_root / "frozen_job_candidates.json")
    if set(old_candidates) != set(candidates):
        raise ValueError("Original candidate inventory differs from continuation")
    for name, rates in candidates.items():
        if set(old_candidates[name]) != set(rates):
            raise ValueError("Original learning-rate choices changed")
        for rate, planned in rates.items():
            original = old_candidates[name][rate]
            cfg = copy.deepcopy(original["config"])
            if cfg["train"].get("targets") != "velocity" or "selection_metric" in cfg["train"]:
                raise ValueError("Only an absent velocity selection default may be canonicalized")
            cfg["train"]["selection_metric"] = "vel"
            if (cfg != planned["config"] or original["command"] !=
                    _command_at_directory(planned["command"], old_root / name)):
                raise ValueError("Original candidate differs beyond output path and absent default")
    imports = {}
    for index, (old, new) in enumerate(zip(old_jobs, jobs)):
        for key in ("name", "stage", "manifest", "arm", "seed", "lr", "iters",
                    "subset_replicate", "subset_kind"):
            if old.get(key) != new.get(key):
                raise ValueError(f"Original job identity changed: {key}")
        name = new["name"]
        if index >= 2:
            if old.get("status") != "not_run_after_failure" or (old_root / name).exists():
                raise ValueError("Only the declared completed prefix may be reused")
            continue
        if name != CONTINUATION_IMPORTS[index] or old.get("exit_code") != 0:
            raise ValueError("Imported child must have exited successfully")
        if ((index == 0 and old.get("status") != "complete") or
                (index == 1 and (old.get("status") != "failed" or old.get("error") !=
                 "RuntimeError: Child resolved configuration differs from frozen candidate"))):
            raise ValueError("Original failure is not the declared configuration mismatch")
        planned = new["command"] if index == 0 else candidates[name][str(new["lr"])]["command"]
        original_command = _command_at_directory(planned, old_root / name)
        if old.get("command") != original_command:
            raise ValueError("Original executed command changed")
        cfg = None if index == 0 else candidates[name][str(new["lr"])]["config"]
        _check_result(old_root / name, old, cfg, manifests[new["manifest"]], frozen_sources)
        imports[name] = {"original_job": old, "original_run_dir": str(old_root / name),
                         "original_command": original_command, "planned_command": planned,
                         "artifact_sha256": _artifact_inventory(old_root / name)}
    return {"schema_version": 1, "kind": amendment["kind"], "source_queue": str(old_root),
            "amendment_path": str(amendment_path), "amendment_sha256": sha(amendment_path),
            "original_core_sha256": core, "source_changes": changes, "imports": imports,
            "policy": "Byte-identical imported artifacts; only absent selection_metric default canonicalized; no optimizer continuation or scientific protocol change"}


def _verify_imports(root, record):
    """Protect the original evidence and imported copies for the entire continuation."""
    if (record.get("schema_version") != 1 or record.get("kind") != "parent_queue_config_default_recovery"
            or set(record.get("imports", {})) != set(CONTINUATION_IMPORTS)
            or set(record.get("original_core_sha256", {})) != set(CONTINUATION_CORE)):
        raise ValueError("Invalid continuation import record")
    if sha(record["amendment_path"]) != record["amendment_sha256"]:
        raise ValueError("Continuation amendment changed")
    old_root = Path(record["source_queue"])
    amendment = read(record["amendment_path"])
    if (amendment.get("source_queue") != str(old_root)
            or amendment.get("original_core_sha256") != record["original_core_sha256"]
            or amendment.get("source_changes") != record["source_changes"]
            or amendment.get("imported_jobs") != list(CONTINUATION_IMPORTS)):
        raise ValueError("Continuation record differs from bound amendment")
    for name, digest in record["original_core_sha256"].items():
        if sha(old_root / name) != digest:
            raise ValueError("Original queue evidence changed")
    new_sources_path = Path(root) / "frozen_sources.json"
    if new_sources_path.exists():
        old_sources, new_sources = read(old_root / "frozen_sources.json"), read(new_sources_path)
        if set(old_sources) != set(new_sources):
            raise ValueError("Continuation changed source inventory")
        changes = {key: {"before": old_sources[key], "after": new_sources[key]}
                   for key in old_sources if old_sources[key] != new_sources[key]}
        if (changes != record["source_changes"] or not changes
                or not set(changes) <= CONTINUATION_SOURCE_ALLOWLIST):
            raise ValueError("Continuation source changes differ from amendment")
    old_jobs = {j["name"]: j for j in read(old_root / "status.json")["jobs"]}
    for name, imported in record["imports"].items():
        if (Path(imported["original_run_dir"]) != old_root / name
                or imported["original_job"] != old_jobs[name]
                or imported["original_command"] != old_jobs[name]["command"]):
            raise ValueError("Imported execution provenance changed")
        expected = imported["artifact_sha256"]
        if (_artifact_inventory(old_root / name) != expected or
                _artifact_inventory(Path(root) / name) != expected):
            raise ValueError("Original or copied import artifact inventory/hash changed")


def _validate_import(root, job, planned_command, cfg, manifest, frozen, record):
    _verify_imports(root, record)
    imported = record["imports"][job["name"]]
    if (imported["planned_command"] != planned_command
            or imported["original_command"] != _command_at_directory(planned_command, imported["original_run_dir"])
            or job.get("command") != imported["original_command"]
            or job.get("planned_command") != planned_command
            or job.get("imported_from") != imported["original_run_dir"]):
        raise ValueError("Imported command differs from original execution or declared plan")
    return _check_result(Path(root) / job["name"], job, cfg, manifest, frozen)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "protocol", "gates", "diversity-plan", "output-root"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--continue-from")
    ap.add_argument("--continuation-amendment")
    args = ap.parse_args(argv)
    if bool(args.continue_from) != bool(args.continuation_amendment):
        raise ValueError("Continuation requires both original queue and a bound amendment")
    repo, root = ROOT, Path(args.output_root).resolve()
    manifest_path, protocol_path = Path(args.manifest).resolve(), Path(args.protocol).resolve()
    gates_path, diversity_path = Path(args.gates).resolve(), Path(args.diversity_plan).resolve()
    protocol = read(protocol_path)
    _validate_protocol(protocol)
    main_manifest = load_benchmark(manifest_path)
    _validate_manifest(main_manifest)
    manifests, diversity = _load_diversity(diversity_path, main_manifest)
    manifests[str(manifest_path)] = main_manifest
    if any(root.is_relative_to(Path(m["dataset_root"])) for m in manifests.values()):
        raise ValueError("Output directory must be outside all frozen dataset inventories")
    frozen = _source_hashes(repo)
    gate_files = _validate_gates(gates_path, manifest_path, frozen)
    frozen_files = {str(p): sha(p) for p in [protocol_path, diversity_path, *map(Path, manifests)]}
    frozen_files.update(gate_files)
    jobs = _jobs(manifest_path, diversity)
    candidates = {}
    for job in jobs:
        job["log"] = str(root / "logs" / (job["name"] + ".log"))
        if job["stage"] == "retrieval":
            job["command"] = [sys.executable, "-u", str(repo / "scripts/run_retrieval.py"),
                              "--manifest", job["manifest"], "--condition", "0.001",
                              "--run-dir", str(root / job["name"])]
            continue
        rates = [job["lr"]] if job["lr"] is not None else RATES[job["arm"]]
        candidates[job["name"]] = {}
        for lr in rates:
            command = _command(repo, root, job, lr)
            candidates[job["name"]][str(lr)] = {
                "command": command, "config": _resolved_config(command, manifests[job["manifest"]])}
    continuation = None
    if args.continue_from:
        continuation = _prepare_continuation(args.continue_from, args.continuation_amendment,
            root, protocol, manifests, frozen, frozen_files, jobs, candidates)
        frozen_files[str(Path(args.continuation_amendment).resolve())] = sha(args.continuation_amendment)
    root.mkdir(parents=True, exist_ok=False)
    (root / "logs").mkdir()
    if continuation:
        for name, imported in continuation["imports"].items():
            shutil.copytree(imported["original_run_dir"], root / name)
        write(root / "continuation.json", continuation)
        _verify_imports(root, continuation)
    write(root / "protocol.json", protocol)
    write(root / "frozen_sources.json", frozen)
    write(root / "frozen_input_hashes.json", frozen_files)
    write(root / "frozen_manifests.json", manifests)
    write(root / "frozen_job_candidates.json", candidates)
    status = {"status": "running", "pid": os.getpid(), "started_at": now(),
              "claim_scope": protocol["claim_scope"], "test_evaluations": 0,
              "protocol_sha256": sha(protocol_path), "jobs": jobs, "selected_learning_rates": {}}
    if continuation:
        status["continuation"] = {"record": "continuation.json", "sha256": sha(root / "continuation.json"),
                                  "source_queue": continuation["source_queue"],
                                  "imported_jobs": list(CONTINUATION_IMPORTS), "new_neural_jobs": 20}
    artifact_hashes = {str(root / name): sha(root / name) for name in
                       ("protocol.json", "frozen_sources.json", "frozen_input_hashes.json",
                       "frozen_manifests.json", "frozen_job_candidates.json")}
    if continuation:
        artifact_hashes[str(root / "continuation.json")] = sha(root / "continuation.json")

    def verify_freeze():
        if _source_hashes(repo) != frozen:
            raise RuntimeError("Source/config inventory changed after freeze")
        for path, expected in {**frozen_files, **artifact_hashes}.items():
            if sha(path) != expected:
                raise RuntimeError(f"Frozen input/gate/protocol changed: {path}")
        for path, expected in manifests.items():
            if load_benchmark(path) != expected:
                raise RuntimeError("Dataset or manifest changed after freeze")
        if continuation:
            _verify_imports(root, continuation)

    def save():
        status["heartbeat_at"] = now()
        temporary = root / "status.json.tmp"
        write(temporary, status)
        temporary.replace(root / "status.json")

    save()
    sampling_by_cohort_seed = {}
    for job in jobs:
        try:
            verify_freeze()
            expected_config = None
            if job["stage"] != "retrieval":
                if job["lr"] is None:
                    if not status["selected_learning_rates"]:
                        status["selected_learning_rates"] = _select_rates(jobs)
                        write(root / "selected_learning_rates.json", status["selected_learning_rates"])
                        artifact_hashes[str(root / "selected_learning_rates.json")] = sha(root / "selected_learning_rates.json")
                    job["lr"] = status["selected_learning_rates"][job["arm"]]["lr"]
                candidate = candidates[job["name"]][str(job["lr"])]
                job["command"], expected_config = candidate["command"], candidate["config"]
            if "--evaluate-test" in job["command"]:
                raise RuntimeError("Test evaluation is prohibited")
            if continuation and job["name"] in continuation["imports"]:
                imported = continuation["imports"][job["name"]]
                planned = job["command"]
                job.update(planned_command=planned, command=imported["original_command"],
                           imported_from=imported["original_run_dir"], execution="imported",
                           started_at=imported["original_job"]["started_at"], exit_code=0,
                           import_verified_at=now())
                result, sampling = _validate_import(root, job, planned, expected_config,
                    manifests[job["manifest"]], frozen, continuation)
                print(f"{now()} IMPORT {job['name']}", flush=True)
            else:
                job.update(status="running", started_at=now(), execution="new")
                save()
                print(f"{now()} START {job['name']}", flush=True)
                with open(job["log"], "xb") as log:
                    child = subprocess.Popen(job["command"], stdout=log, stderr=subprocess.STDOUT)
                    job["pid"] = child.pid
                    save()
                    while True:
                        try:
                            code = child.wait(timeout=15)
                            break
                        except subprocess.TimeoutExpired:
                            save()
                job["exit_code"] = code
                if code != 0:
                    raise RuntimeError(f"Child exited {code}; see saved log")
                verify_freeze()
                result, sampling = _check_result(root / job["name"], job, expected_config,
                                                  manifests[job["manifest"]], frozen)
            if sampling is not None:
                key = (job["manifest"], job["seed"], job["iters"])
                if sampling_by_cohort_seed.setdefault(key, sampling) != sampling:
                    raise RuntimeError("Paired runs used different ordered supervision sequences")
                job.update(sampling_sha256=sampling, selection_score=result["selection_score"],
                           selected_iteration=result["iter"], learned_checkpoint=result["iter"] > 0,
                           last=result["last"])
            job.update(status="complete", selected_val=result["val"], wall_s=result["wall_s"])
        except Exception as exc:
            job.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            status.update(status="halted", finished_at=now())
        job["finished_at"] = now()
        save()
        print(f"{now()} {job['status'].upper()} {job['name']}", flush=True)
        if status["status"] == "halted":
            for remaining in jobs:
                if remaining["status"] == "queued":
                    remaining["status"] = "not_run_after_failure"
            save()
            return 1
    status.update(status="complete", finished_at=now())
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
