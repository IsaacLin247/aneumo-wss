"""Evaluate a frozen best or final checkpoint on its final test cohort once.

Training evidence stays unchanged. All new outputs go to an exclusively created
final_test directory. Failed attempts leave that directory reserved; this command
never silently repeats an evaluation or retrains a model.

Optional experiment protocol (schema_version=1): experiment_id, declaration,
absolute ledger_path, test_rows_sha256, and entries. Each entry names entry_id,
arm, canonical absolute run_dir, checkpoint (best.pt or last.pt),
checkpoint_sha256, manifest_sha256, the complete training_artifact_sha256 map,
and source_amendment_sha256 (null if absent). An amendment additionally needs
its absolute source_amendment path. The cohort hash is SHA256 of selected test
rows encoded with json.dumps(sort_keys=True, separators=(",", ":")). Artifact
hashes cover the five evidence JSONs, best.pt, and last.pt when it is selected.

Freeze all declared arms BEFORE any target access:
  python scripts/evaluate_benchmark.py --freeze-protocol PROTOCOL.json
Then execute each listed entry exactly once:
  python scripts/evaluate_benchmark.py --run-dir RUN --checkpoint last.pt \
      --protocol PROTOCOL.json --entry-id ARM_DRAW_SEED

A source amendment binds schema_version=1, reason, run_metadata_sha256, the
exact changes map {relative_path: {recorded_sha256, current_sha256}}, and a
nonempty validation_evidence list of {absolute path, sha256} records. Missing
historical source evidence is represented explicitly by recorded_sha256=null.
This records a reviewed exception; a hash alone does not establish scientific
equivalence. Without a protocol, only the historical per-run guard applies.
"""
import argparse
from decimal import Decimal
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import re
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_generalization import samples_from_manifest
from src.benchmark import load_benchmark, sha256_file
from src.dataset import Normalizer, build_tensors
from src.models import build_model
from src.train_gen import evaluate, set_seed, _write_json, evaluation_source_hashes


def _read_json(path, hashes):
    payload = path.read_bytes()
    hashes[path.name] = hashlib.sha256(payload).hexdigest()
    return json.loads(payload)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _score(value, label):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(value), f"{label} must be a finite number")
    return float(value)


def _selected_rows(manifest, partitions, condition):
    return [row for row in manifest["rows"] if row["partition"] in partitions
            and (condition is None or Decimal(row["condition"]) == Decimal(condition))]


def _restore_normalizer(checkpoint):
    state, dtypes = checkpoint.get("norm"), checkpoint.get("norm_dtypes")
    required = {"coord_mu", "coord_sd", "coord_scale", "v_sd", "p_mu", "p_sd", "wss_sd"}
    _require(isinstance(state, dict) and set(state) == required,
             "Checkpoint normalization state is incomplete or unsupported")
    _require(isinstance(dtypes, dict) and set(dtypes) == {"coord_mu", "coord_sd"},
             "Checkpoint must preserve exact normalization array dtypes")
    norm = Normalizer()
    for key, value in state.items():
        if key in dtypes:
            dtype = np.dtype(dtypes[key])
            _require(np.issubdtype(dtype, np.floating), "Normalization arrays require floating dtypes")
            value = np.asarray(value, dtype=dtype)
            _require(value.shape == (3,) and np.isfinite(value).all(),
                     f"Invalid normalization array {key}")
        else:
            value = _score(value, f"norm.{key}")
        if key not in ("coord_mu", "p_mu"):
            _require(bool(np.all(np.asarray(value) > 0)), f"Normalization scale {key} must be positive")
        setattr(norm, key, value)
    return norm


def _verify_sources(metadata, hashes, amendment_path=None):
    current = evaluation_source_hashes()
    recorded = metadata.get("evaluation_source_sha256")
    if recorded is None:
        # Legacy runs recorded every src/*.py but did not bind script entrypoints.
        # Missing historical evidence must be explicitly acknowledged, not filled
        # in retroactively with today's source hashes.
        recorded = {"src/" + name: digest
                    for name, digest in metadata.get("source_sha256", {}).items()}
    _require(isinstance(recorded, dict), "Invalid source hash evidence")
    changes = {name: {"recorded_sha256": recorded.get(name),
                      "current_sha256": current.get(name)}
               for name in sorted(set(recorded) | set(current))
               if recorded.get(name) != current.get(name)}
    amendment_hash, amendment = None, None
    if amendment_path is not None:
        amendment_path = Path(amendment_path).expanduser().resolve()
        payload = amendment_path.read_bytes()
        amendment_hash = hashlib.sha256(payload).hexdigest()
        amendment = json.loads(payload)
        _require(amendment.get("schema_version") == 1
                 and isinstance(amendment.get("reason"), str) and amendment["reason"].strip(),
                 "Source amendment requires schema_version 1 and a reason")
        _require(amendment.get("run_metadata_sha256") == hashes["run_metadata.json"],
                 "Source amendment is not bound to the original training metadata")
        _require(amendment.get("changes") == changes and bool(changes),
                 "Source amendment must enumerate exactly the changed or missing source hashes")
        evidence = amendment.get("validation_evidence")
        _require(isinstance(evidence, list) and bool(evidence),
                 "Source amendment requires hash-bound validation evidence")
        for item in evidence:
            _require(isinstance(item, dict) and isinstance(item.get("path"), str),
                     "Invalid source amendment evidence")
            path = Path(item["path"])
            _require(path.is_absolute() and path.is_file()
                     and sha256_file(path) == item.get("sha256"),
                     "Source amendment validation evidence is missing or changed")
    else:
        _require(not changes, "Evaluation code differs from training: "
                 + ", ".join(changes)
                 + "; restore the recorded version or supply an explicit validated source amendment")
    return current, amendment_hash, amendment


def _verify_state(run_dir, device, checkpoint_name="best.pt", source_amendment=None):
    """Read immutable evidence and reject bad state before reserving an output."""
    _require(run_dir.is_dir(), f"Missing run directory: {run_dir}")
    if (run_dir / "final_test").exists():
        raise FileExistsError(f"Final test already attempted: {run_dir / 'final_test'}")
    _require(checkpoint_name in ("best.pt", "last.pt"), "Checkpoint must be best.pt or last.pt")
    required = ("loaded_manifest.json", "loaded_samples.json", "config.json",
                "run_metadata.json", "result.json", "best.pt")
    if checkpoint_name == "last.pt":
        required += ("last.pt",)
    for filename in required:
        _require((run_dir / filename).is_file(), f"Required training artifact is missing: {filename}")
    hashes = {}
    cfg = _read_json(run_dir / "config.json", hashes)
    metadata = _read_json(run_dir / "run_metadata.json", hashes)
    result = _read_json(run_dir / "result.json", hashes)
    saved_manifest = _read_json(run_dir / "loaded_manifest.json", hashes)
    saved_rows = _read_json(run_dir / "loaded_samples.json", hashes)
    _require(metadata.get("status") == "complete" and metadata.get("reload_verified") is True,
             "Training must be complete with a verified checkpoint reload")
    _require(metadata.get("test_evaluations") == 0 and "test" not in result
             and "test" not in result.get("last", {})
             and "test" not in metadata.get("cohorts", {}),
             "Training already evaluated or loaded the final test cohort")
    _require(result.get("checkpoint") == "best.pt" and result.get("reload_verified") is True,
             "Training result must identify the verified best.pt checkpoint")
    benchmark = cfg.get("benchmark", {})
    manifest_path = Path(benchmark.get("manifest_path", ""))
    _require(manifest_path.is_file(), "Original benchmark manifest is unavailable")
    expected_hash = benchmark.get("manifest_sha256")
    _require(sha256_file(manifest_path) == expected_hash,
             "Original benchmark manifest hash differs from the training configuration")
    manifest = load_benchmark(manifest_path)
    _require(sha256_file(manifest_path) == expected_hash,
             "Original benchmark manifest changed while it was being verified")
    _require(manifest == saved_manifest,
             "Current verified manifest differs from the recorded loaded manifest")
    _require(benchmark.get("mode") == manifest["mode"], "Recorded benchmark mode mismatch")
    condition = benchmark.get("selected_condition")
    _require(condition is None or Decimal(condition) in map(Decimal, manifest["conditions"]),
             "Recorded condition is absent from the manifest")
    rows = _selected_rows(manifest, {"train", "val"}, condition)
    _require(saved_rows == rows,
             "Loaded training/validation sample snapshot differs from the selected manifest rows")
    for partition in ("train", "val"):
        names = [Path(row["path"]).stem for row in rows if row["partition"] == partition]
        _require(names and metadata.get("cohorts", {}).get(partition) == names,
                 f"Recorded {partition} cohort differs from loaded samples")
    test_rows = _selected_rows(manifest, {"test"}, condition)
    _require(bool(test_rows), "The frozen condition selects no test samples")
    payload = (run_dir / "best.pt").read_bytes()
    hashes["best.pt"] = hashlib.sha256(payload).hexdigest()
    _require(hashes["best.pt"] == metadata.get("checkpoint_sha256", {}).get("best.pt"),
             "Best checkpoint checksum differs or was not recorded at training completion")
    # Verify and deserialize the very same checkpoint bytes, without arbitrary pickle loading.
    checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    _require(isinstance(checkpoint, dict) and checkpoint.get("cfg") == cfg,
             "Checkpoint configuration differs from config.json")
    selection = metadata.get("selection", {})
    metric = cfg["train"].get("selection_metric")
    targets = cfg["train"].get("targets")
    _require(targets in ("velocity", "all") and
             metric in (("vel",) if targets == "velocity" else ("vel", "p", "wss")),
             "Invalid frozen target or selection metric")
    _require(selection == {"partition": "val", "metric": metric,
                           "aggregation": "group_macro", "direction": "min"},
             "Training selection must use validation group-macro error")
    _require(checkpoint.get("selection_metric") == result.get("selection_metric") == metric
             and checkpoint.get("selection_aggregation") == result.get("selection_aggregation") == "group_macro",
             "Checkpoint/result selection policy mismatch")
    _require(checkpoint.get("it") == result.get("iter") == metadata.get("best_iter")
             and result.get("last_iter") == metadata.get("last_iter") == cfg["train"]["iters"],
             "Checkpoint/result/metadata iteration mismatch")
    _require(isinstance(checkpoint.get("it"), int) and not isinstance(checkpoint["it"], bool)
             and 0 <= checkpoint["it"] <= cfg["train"]["iters"],
             "Invalid selected checkpoint iteration")
    score = _score(checkpoint.get("selection_score"), "checkpoint selection score")
    for value in (result.get("selection_score"), result.get("val", {}).get("group_macro", {}).get(metric)):
        _require(math.isclose(_score(value, "recorded validation score"), score,
                              rel_tol=1e-6, abs_tol=1e-8),
                 "Checkpoint/result validation score mismatch")
    # Keep the old hash inventory consistent with the extended inventory too.
    for filename, digest in metadata.get("source_sha256", {}).items():
        extended = metadata.get("evaluation_source_sha256", {})
        if extended:
            _require(extended.get("src/" + filename) == digest,
                     f"Evaluation code differs between recorded source inventories: {filename}")
    source_hashes, amendment_hash, amendment = _verify_sources(metadata, hashes, source_amendment)
    normalizer = _restore_normalizer(checkpoint)
    if checkpoint_name == "last.pt":
        _require(cfg["train"].get("report_last") is True and metadata.get("report_last") is True,
                 "Last-checkpoint evaluation requires recorded report_last evidence")
        last_result = result.get("last", {})
        _require(last_result.get("checkpoint") == "last.pt"
                 and last_result.get("iter") == cfg["train"]["iters"],
                 "Last-checkpoint result iteration mismatch")
        payload = (run_dir / "last.pt").read_bytes()
        hashes["last.pt"] = hashlib.sha256(payload).hexdigest()
        _require(hashes["last.pt"] == metadata.get("checkpoint_sha256", {}).get("last.pt"),
                 "Last checkpoint checksum differs or was not recorded at training completion")
        last = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        _require(isinstance(last, dict) and last.get("cfg") == cfg,
                 "Last checkpoint configuration differs from config.json")
        _require(isinstance(last.get("it"), int) and not isinstance(last["it"], bool)
                 and last["it"] == last_result["iter"] == metadata["last_iter"],
                 "Last checkpoint/result/metadata iteration mismatch")
        _require(last.get("selection_metric") == metric
                 and last.get("selection_aggregation") == "group_macro",
                 "Last checkpoint selection policy mismatch")
        last_score = _score(last.get("selection_score"), "last checkpoint validation score")
        _require(math.isclose(last_score, _score(last_result.get("val", {}).get("group_macro", {}).get(metric),
                                               "recorded last validation score"),
                              rel_tol=1e-6, abs_tol=1e-8),
                 "Last checkpoint/result validation score mismatch")
        _restore_normalizer(last)
        _require(last.get("norm") == checkpoint.get("norm")
                 and last.get("norm_dtypes") == checkpoint.get("norm_dtypes"),
                 "Last checkpoint normalization differs from the verified best checkpoint")
        checkpoint = last
    if device.type == "cuda":
        _require(torch.cuda.is_available(), "CUDA is unavailable; use --device cpu or a GPU host")
    return {"cfg": cfg, "metadata": metadata, "result": result,
            "manifest": manifest, "condition": condition, "test_rows": test_rows,
            "checkpoint": checkpoint, "checkpoint_name": checkpoint_name, "normalizer": normalizer,
            "hashes": hashes, "manifest_sha256": expected_hash,
            "evaluation_source_sha256": source_hashes, "source_amendment_sha256": amendment_hash,
            "source_amendment": amendment}


def _test_rows_hash(state):
    payload = json.dumps(state["test_rows"], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _protocol(path):
    path = Path(path).expanduser().resolve()
    payload = path.read_bytes()
    protocol = json.loads(payload)
    _require(protocol.get("schema_version") == 1, "Unsupported final-test protocol schema")
    for key in ("experiment_id", "declaration", "ledger_path", "test_rows_sha256"):
        _require(isinstance(protocol.get(key), str) and protocol[key].strip(),
                 f"Final-test protocol requires {key}")
    ledger = Path(protocol["ledger_path"])
    _require(ledger.is_absolute() and ledger == ledger.resolve(),
             "Protocol ledger_path must be absolute and canonical")
    entries = protocol.get("entries")
    _require(isinstance(entries, list) and bool(entries), "Protocol must allowlist entries")
    seen_ids, seen_runs, seen_checkpoints = set(), set(), set()
    for entry in entries:
        _require(isinstance(entry, dict), "Invalid protocol entry")
        identifier = entry.get("entry_id")
        _require(isinstance(identifier, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", identifier)
                 and identifier not in seen_ids, "Invalid or duplicate protocol entry_id")
        _require(isinstance(entry.get("arm"), str) and entry["arm"].strip(), "Protocol entry needs an arm")
        _require(isinstance(entry.get("run_dir"), str), "Protocol entry needs run_dir")
        run = Path(entry["run_dir"])
        _require(run.is_absolute() and run == run.resolve() and str(run) not in seen_runs,
                 "Protocol run directories must be canonical and unique")
        _require(entry.get("checkpoint") in ("best.pt", "last.pt"), "Invalid protocol checkpoint")
        digest = entry.get("checkpoint_sha256")
        _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest)
                 and digest not in seen_checkpoints, "Duplicate or invalid protocol checkpoint hash")
        _require(isinstance(entry.get("training_artifact_sha256"), dict)
                 and isinstance(entry.get("manifest_sha256"), str)
                 and "source_amendment_sha256" in entry,
                 "Protocol entries must bind training artifacts, manifest, and amendment")
        amendment = entry.get("source_amendment")
        _require(amendment is None or (isinstance(amendment, str)
                                      and Path(amendment).is_absolute()),
                 "Protocol source_amendment must be an absolute path or null")
        seen_ids.add(identifier)
        seen_runs.add(str(run))
        seen_checkpoints.add(digest)
    return protocol, payload, ledger


def _bind_entry(protocol, entry, run_dir, state):
    _require(entry["run_dir"] == str(run_dir), "Run directory is not allowlisted; copied runs are not accepted")
    _require(entry["checkpoint"] == state["checkpoint_name"], "Checkpoint selection is not allowlisted")
    _require(entry["checkpoint_sha256"] == state["hashes"][state["checkpoint_name"]],
             "Checkpoint bytes differ from the frozen protocol")
    _require(entry["manifest_sha256"] == state["manifest_sha256"],
             "Manifest differs from the frozen protocol")
    _require(entry["training_artifact_sha256"] == state["hashes"],
             "Training artifacts differ from the frozen protocol")
    _require(entry["source_amendment_sha256"] == state["source_amendment_sha256"],
             "Source amendment differs from the frozen protocol")
    _require(protocol["test_rows_sha256"] == _test_rows_hash(state),
             "Test cohort differs from the frozen experiment protocol")


def freeze_protocol(protocol_path):
    """Validate every allowlisted run and freeze a shared ledger without loading targets.

    The protocol is authored separately; this action does not select models.
    Failed or interrupted freezes leave the ledger reserved for audit.
    """
    protocol, payload, ledger = _protocol(protocol_path)
    _require(not ledger.exists(), f"Protocol ledger already exists: {ledger}")
    for entry in protocol["entries"]:
        run = Path(entry["run_dir"])
        state = _verify_state(run, torch.device("cpu"), entry["checkpoint"],
                              entry.get("source_amendment"))
        _bind_entry(protocol, entry, run, state)
    ledger.mkdir(parents=True, exist_ok=False)
    (ledger / "protocol.json").write_bytes(payload)
    (ledger / "attempts").mkdir()
    _write_json(ledger / "freeze.json", {
        "status": "frozen", "protocol_sha256": hashlib.sha256(payload).hexdigest(),
        "frozen_unix": time.time(), "experiment_id": protocol["experiment_id"],
        "evaluation_source_sha256": evaluation_source_hashes(),
        "note": "No final targets loaded; all allowlisted training artifacts verified"})
    return {"ledger_path": str(ledger), "entries": len(protocol["entries"])}


def _reserve_protocol(protocol_path, entry_id, run_dir, state):
    protocol, payload, ledger = _protocol(protocol_path)
    _require((ledger / "freeze.json").is_file() and (ledger / "protocol.json").is_file(),
             "Freeze the experiment protocol before evaluating any test entries")
    freeze = json.loads((ledger / "freeze.json").read_text())
    digest = hashlib.sha256(payload).hexdigest()
    _require((ledger / "protocol.json").read_bytes() == payload
             and freeze.get("status") == "frozen" and freeze.get("protocol_sha256") == digest,
             "Protocol was changed after freezing")
    _require(freeze.get("evaluation_source_sha256") == state["evaluation_source_sha256"],
             "Evaluation implementation changed after protocol freeze")
    matches = [entry for entry in protocol["entries"] if entry["entry_id"] == entry_id]
    _require(len(matches) == 1, "Entry is not allowlisted in the frozen protocol")
    entry = matches[0]
    _bind_entry(protocol, entry, run_dir, state)
    attempt = ledger / "attempts" / entry_id
    try:
        attempt.mkdir(exist_ok=False)
    except FileExistsError:
        raise FileExistsError(f"Experiment entry already attempted: {entry_id}") from None
    record = {"status": "reserved", "entry_id": entry_id, "arm": entry["arm"],
              "run_dir": str(run_dir), "checkpoint": state["checkpoint_name"],
              "checkpoint_sha256": entry["checkpoint_sha256"], "protocol_sha256": digest,
              "reserved_unix": time.time()}
    _write_json(attempt / "status.json", record)
    return attempt, record


def evaluate_run(run_dir, device="cpu", checkpoint="best.pt", protocol=None,
                 entry_id=None, source_amendment=None):
    """Evaluate a previously untouched final partition without any optimization."""
    run_dir = Path(run_dir).expanduser().resolve()
    device = torch.device(device)
    _require((protocol is None) == (entry_id is None), "Supply both protocol and entry_id")
    if protocol is not None:
        declaration, _, _ = _protocol(protocol)
        matches = [entry for entry in declaration["entries"] if entry["entry_id"] == entry_id]
        _require(len(matches) == 1, "Entry is not allowlisted in the frozen protocol")
        declared_amendment = matches[0].get("source_amendment")
        _require(source_amendment is None or str(Path(source_amendment).resolve()) == declared_amendment,
                 "Source amendment path differs from the protocol")
        source_amendment = declared_amendment
    state = _verify_state(run_dir, device, checkpoint, source_amendment)
    cfg, norm = state["cfg"], state["normalizer"]
    options = {"use_sdf": cfg["model"].get("use_sdf", False),
               "use_eig": cfg["model"].get("use_eig", False),
               "use_boundary": cfg["model"].get("use_boundary", False),
               "frame": cfg["model"].get("frame", "global"),
               "field_norm": cfg["train"].get("field_norm", "global"),
               "fluid": cfg["fluid"]}
    # Reserve the shared experiment and local output BEFORE accessing test arrays.
    # A target-loading/model-construction failure also consumes this attempt.
    ledger_attempt, ledger_record = None, None
    if protocol is not None:
        ledger_attempt, ledger_record = _reserve_protocol(protocol, entry_id, run_dir, state)
    output = run_dir / "final_test"
    output.mkdir(exist_ok=False)
    started = time.time()
    provenance = {"status": "running", "run_dir": str(run_dir), "device": str(device),
                  "started_unix": started, "test_evaluations": 0,
                  "declaration": "Validation decisions frozen; no retraining or test-driven selection",
                  "training_artifact_sha256": state["hashes"],
                  "checkpoint": checkpoint,
                  "checkpoint_policy": "validation_selected" if checkpoint == "best.pt" else "fixed_optimizer_endpoint",
                  "checkpoint_sha256": state["hashes"][checkpoint],
                  "manifest_sha256": state["manifest_sha256"],
                  "inventory_sha256": state["manifest"]["inventory_sha256"],
                  "selected_condition": state["condition"],
                  "evaluation_source_sha256": state["evaluation_source_sha256"],
                  "source_amendment_sha256": state["source_amendment_sha256"],
                  "source_amendment": state["source_amendment"],
                  "experiment_entry": ledger_record,
                  "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                               "numpy": np.__version__},
                  "evaluation_script_sha256": sha256_file(__file__),
                  "metric": "point_weighted_relative_l2; group-macro aggregation; not area/volume weighted"}
    _write_json(output / "provenance.json", provenance)
    _write_json(output / "loaded_test_samples.json", state["test_rows"])
    try:
        samples = samples_from_manifest(state["manifest"], "test", options["use_eig"], state["condition"])
        expected_names = [Path(row["path"]).stem for row in state["test_rows"]]
        _require([sample["name"] for sample in samples] == expected_names,
                 "Loaded test samples differ from the frozen selected condition")
        set_seed(cfg.get("seed", 1234))
        first = build_tensors(samples[0], norm, device="cpu", **options)
        model = build_model(cfg, first["feat"].shape[1]).to(device)
        model.load_state_dict(state["checkpoint"]["model"], strict=True)
        model.eval()
        model_provenance = model.provenance() if callable(getattr(model, "provenance", None)) else None
        if "model_provenance" in state["metadata"]:
            _require(model_provenance == state["metadata"]["model_provenance"],
                     "Model dependency provenance differs from training")
        provenance["model_provenance"] = model_provenance
        provenance["test_evaluations"] = 1
        _write_json(output / "provenance.json", provenance)
        metrics, per_case = evaluate(model, samples, norm, device,
                                     targets=cfg["train"]["targets"], return_cases=True,
                                     prediction_dir=output / "predictions" / "test", **options)
        result = {"test": metrics, "targets": cfg["train"]["targets"],
                  "selected_iteration": state["checkpoint"]["it"],
                  "validation_selection_metric": state["checkpoint"]["selection_metric"],
                  "validation_selection_score": state["checkpoint"]["selection_score"],
                  "checkpoint": checkpoint,
                  "checkpoint_policy": provenance["checkpoint_policy"],
                  "checkpoint_sha256": state["hashes"][checkpoint],
                  "benchmark_mode": state["manifest"]["mode"],
                  "claim_scope": state["manifest"]["claim_scope"],
                  "wall_s": time.time() - started}
        _write_json(output / "per_case_metrics.json", per_case)
        _write_json(output / "result.json", result)
        provenance.update(status="complete", finished_unix=time.time())
        _write_json(output / "provenance.json", provenance)
        if ledger_attempt is not None:
            _write_json(ledger_attempt / "status.json", dict(ledger_record, status="complete",
                        finished_unix=time.time(), result_sha256=sha256_file(output / "result.json")))
    except Exception as exc:
        provenance.update(status="failed", finished_unix=time.time(),
                          error=f"{type(exc).__name__}: {exc}")
        _write_json(output / "provenance.json", provenance)
        if ledger_attempt is not None:
            _write_json(ledger_attempt / "status.json", dict(ledger_record, status="failed",
                        finished_unix=time.time(), error=provenance["error"]))
        raise
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run-dir", help="Completed run containing untouched final-test data")
    action.add_argument("--freeze-protocol", help="Validate and freeze an authored experiment protocol without loading test arrays")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint", choices=("best.pt", "last.pt"), default="best.pt")
    parser.add_argument("--protocol", help="Previously frozen experiment-wide allowlist")
    parser.add_argument("--entry-id", help="One predeclared entry in --protocol")
    parser.add_argument("--source-amendment", help="Explicit hash-bound source changes with validation evidence")
    args = parser.parse_args(argv)
    if args.freeze_protocol:
        if args.protocol or args.entry_id or args.source_amendment or args.checkpoint != "best.pt":
            parser.error("--freeze-protocol takes its checkpoint/amendment declarations from the protocol")
        print(json.dumps(freeze_protocol(args.freeze_protocol), indent=2))
        return
    result = evaluate_run(args.run_dir, args.device, args.checkpoint, args.protocol,
                          args.entry_id, args.source_amendment)
    print(json.dumps({"output_dir": str(Path(args.run_dir).resolve() / "final_test"),
                      "test": result["test"], "selected_iteration": result["selected_iteration"]}, indent=2))


if __name__ == "__main__":
    main()
