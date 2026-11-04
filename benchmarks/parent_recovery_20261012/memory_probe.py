#!/usr/bin/env python3
"""Disposable production-memory probe and paired allocator mathematical check.

Set PYTORCH_CUDA_ALLOC_CONF before starting this process. The production probe
uses the unchanged 6750-update trainer and exits through an explicit sentinel
immediately after successful AdamW update 500. Its checkpoints are disposable
diagnostic artifacts, never completed training or continuation initialization.
"""
import argparse
from contextlib import ExitStack
import copy
import functools
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from unittest.mock import patch


STOP_AFTER = 500
TOLERANCES = {"prediction_relative_l2": 1e-6, "prediction_rtol": 1e-5, "prediction_atol": 1e-6,
              "gradient_relative_l2": 1e-5, "gradient_rtol": 1e-4, "gradient_atol": 1e-7,
              "loss_rtol": 1e-6, "loss_atol": 1e-8}


class ProbeComplete(BaseException):
    """A deliberate diagnostic stop, never a normal training completion."""


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def validate_allocator_environment(allocator, environ=None):
    """Called before importing torch; never change allocator settings in process."""
    env = os.environ if environ is None else environ
    require(allocator in {"native", "expandable"}, "Unknown allocator probe arm")
    require(not env.get("PYTORCH_ALLOC_CONF"), "Use only the explicitly bound PYTORCH_CUDA_ALLOC_CONF variable")
    text = env.get("PYTORCH_CUDA_ALLOC_CONF", "")
    parts = {}
    for entry in text.split(",") if text else []:
        item = entry.split(":")
        require(len(item) == 2 and item[0] not in parts, "Malformed or duplicated CUDA allocator options")
        parts[item[0]] = item[1]
    require(set(parts) <= {"backend", "expandable_segments"} and parts.get("backend", "native") == "native",
            "Only native backend and the declared expandable-segment setting may differ")
    expected = "True" if allocator == "expandable" else None
    require(parts.get("expandable_segments") == expected, "Allocator environment differs from the declared arm")
    return {"arm": allocator, "PYTORCH_CUDA_ALLOC_CONF": text, "backend": "native"}


def query_payload(sample, indices):
    import numpy as np
    require(indices is not None and isinstance(indices, np.ndarray) and indices.ndim == 1,
            "Production probe requires CPU ordered supervision indices")
    identity = sample["name"].encode("utf-8")
    return (np.asarray([len(identity), len(indices)], dtype="<u8").tobytes() + identity
            + np.asarray(indices, dtype="<i8").tobytes())


def memory_stats(torch, device):
    values = torch.cuda.memory_stats(device)
    return {"allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            "active_bytes": int(values.get("active_bytes.all.current", 0)),
            "inactive_split_bytes": int(values.get("inactive_split_bytes.all.current", 0)),
            "allocation_retries": int(values.get("num_alloc_retries", 0)),
            "allocator_ooms": int(values.get("num_ooms", 0))}


class ProductionTracker:
    """Instrumentation stores CPU metadata only; never retains a training batch."""
    def __init__(self, core, torch, fingerprint, output, train, val, device):
        self.core, self.torch, self.fingerprint = core, torch, fingerprint
        self.output, self.device = output, device
        self.train_ids = [str(s["case"]) for s in train]
        self.val_names = [s["name"] for s in val]
        self.completed = 0
        self.prepared = 0
        self.attempted = 0
        self.visited = set()
        self.current_case = None
        self.current_name = None
        self.pending_payload = None
        self.prepared_digest, self.completed_digest = hashlib.sha256(), hashlib.sha256()
        self.evaluations = []
        self.model = self.optimizer = None
        self.initial_weights = None
        self.last_lr = None
        self.events = None

    def event(self, phase, **extra):
        row = {"phase": phase, "time_unix": time.time(), "completed_updates": self.completed,
               "prepared_batches": self.prepared, "case_id": self.current_case,
               "sample_name": self.current_name, "memory": memory_stats(self.torch, self.device), **extra}
        self.events.write(json.dumps(row, allow_nan=False) + "\n")
        self.events.flush()

    def install(self, stack):
        self.events = stack.enter_context((self.output / "events.jsonl").open("x"))
        prepare, build, evaluate, eval_one = (self.core.prepare_training_batch, self.core.build_model,
                                             self.core.evaluate, self.core._eval_one)
        optimizer_step = self.torch.optim.AdamW.step

        @functools.wraps(build)
        def wrapped_build(*args, **kwargs):
            model = build(*args, **kwargs)
            require(self.model is None, "Production probe unexpectedly rebuilt the model")
            self.model = model
            self.initial_weights = self.fingerprint(model.state_dict())
            self.event("model_initialized", initial_weight_sha256=self.initial_weights)
            return model

        @functools.wraps(prepare)
        def wrapped_prepare(sample, *args, **kwargs):
            require(self.pending_payload is None, "Previous prepared batch has no completed optimizer step")
            self.current_case, self.current_name = str(sample["case"]), sample["name"]
            self.attempted = self.completed + 1
            require(self.current_case in self.train_ids and sample.get("partition") == "train", "Unexpected training case")
            self.event("prepare_begin", next_update=self.completed + 1)
            batch, indices = prepare(sample, *args, **kwargs)
            self.pending_payload = query_payload(sample, indices)
            self.prepared_digest.update(self.pending_payload)
            self.prepared += 1
            self.event("prepare_complete", query_count=len(indices),
                       ordered_query_sha256=hashlib.sha256(self.pending_payload).hexdigest(),
                       prepared_sampling_sha256=self.prepared_digest.hexdigest())
            return batch, indices

        @functools.wraps(optimizer_step)
        def wrapped_step(optimizer, *args, **kwargs):
            require(self.pending_payload is not None, "Optimizer step without a recorded training batch")
            self.optimizer = optimizer
            self.last_lr = [float(group["lr"]) for group in optimizer.param_groups]
            self.event("optimizer_step_begin", learning_rates=self.last_lr)
            result = optimizer_step(optimizer, *args, **kwargs)
            self.completed += 1
            self.visited.add(self.current_case)
            self.completed_digest.update(self.pending_payload)
            self.pending_payload = None
            self.event("optimizer_step_complete", learning_rates=self.last_lr,
                       completed_sampling_sha256=self.completed_digest.hexdigest())
            if self.completed == STOP_AFTER:
                raise ProbeComplete()
            require(self.completed < STOP_AFTER, "Probe exceeded the declared optimizer budget")
            return result

        @functools.wraps(evaluate)
        def wrapped_evaluate(model, samples, *args, **kwargs):
            require([sample["name"] for sample in samples] == self.val_names
                    and all(sample.get("partition") == "val" for sample in samples),
                    "Production probe evaluates only the complete original validation cohort")
            self.event("validation_begin", validation_cases=self.val_names)
            result = evaluate(model, samples, *args, **kwargs)
            self.evaluations.append({"after_updates": self.completed, "case_names": list(self.val_names),
                                     "velocity_parent_macro": result["group_macro"]["vel"]})
            self.event("validation_complete", validation_parent_macro=result["group_macro"]["vel"])
            return result

        @functools.wraps(eval_one)
        def wrapped_eval_one(model, sample, *args, **kwargs):
            old = self.current_case, self.current_name
            self.current_case, self.current_name = str(sample["case"]), sample["name"]
            require(sample.get("partition") == "val", "Unexpected diagnostic evaluation partition")
            self.event("validation_case_begin")
            result = eval_one(model, sample, *args, **kwargs)
            self.event("validation_case_complete")
            self.current_case, self.current_name = old
            return result

        for module, name, replacement in ((self.core, "build_model", wrapped_build),
                (self.core, "prepare_training_batch", wrapped_prepare), (self.core, "evaluate", wrapped_evaluate),
                (self.core, "_eval_one", wrapped_eval_one), (self.torch.optim.AdamW, "step", wrapped_step)):
            stack.enter_context(patch.object(module, name, replacement))

    def proof(self):
        result = {"optimizer_updates": self.completed, "prepared_batches": self.prepared,
                  "attempted_updates": self.attempted,
                  "completed_sampling_sha256": self.completed_digest.hexdigest(),
                  "prepared_sampling_sha256": self.prepared_digest.hexdigest(),
                  "visited_train_case_ids": sorted(self.visited), "expected_train_case_ids": sorted(self.train_ids),
                  "evaluations": self.evaluations, "initial_weight_sha256": self.initial_weights,
                  "last_learning_rates_used": self.last_lr, "last_case_id": self.current_case,
                  "last_sample_name": self.current_name, "memory": memory_stats(self.torch, self.device)}
        # CPU copies occur only after completion/failure, outside measured steps.
        for name, object_ in (("final_model_state_sha256", self.model), ("final_optimizer_state_sha256", self.optimizer)):
            try:
                result[name] = self.fingerprint(object_.state_dict()) if object_ is not None else None
            except Exception as exc:
                result[name] = None
                result[name + "_error"] = f"{type(exc).__name__}: {exc}"
        return result


def production_passed(proof):
    return (proof["optimizer_updates"] == STOP_AFTER and proof["prepared_batches"] == STOP_AFTER
            and proof["completed_sampling_sha256"] == proof["prepared_sampling_sha256"]
            and proof["visited_train_case_ids"] == proof["expected_train_case_ids"]
            and [row["after_updates"] for row in proof["evaluations"]] == [0, 450]
            and all(len(row["case_names"]) == 18 for row in proof["evaluations"])
            and all(math.isfinite(row["velocity_parent_macro"]) for row in proof["evaluations"])
            and all(proof.get(key) for key in ("initial_weight_sha256", "final_model_state_sha256", "final_optimizer_state_sha256")))


def production(cfg, train, val, output, libs):
    core, torch = libs["train"], libs["torch"]
    tracker = ProductionTracker(core, torch, libs["fingerprint"], output, train, val, cfg["device"])
    child = output / "disposable_training"
    status, error = "failed", None
    with ExitStack() as stack:
        tracker.install(stack)
        try:
            core.train_generalization(cfg, train, val, child, test_samples=None)
            raise RuntimeError("Trainer returned normally instead of reaching the explicit probe sentinel")
        except ProbeComplete:
            status = "passed_discarded_probe"
        except torch.cuda.OutOfMemoryError as exc:
            status, error = "failed_oom", f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        tracker.event("probe_stopped", stop_status=status)
    proof = tracker.proof()
    passed = status == "passed_discarded_probe" and production_passed(proof)
    if not passed and status == "passed_discarded_probe":
        status, error = "failed_gate", "500-step probe lacks required validation/coverage/state evidence"
    return {**proof, "status": status, "passed": passed, "error": error,
            "discarded": True, "training_complete": False,
            "halt_location": "immediately after successful AdamW.step500, before scheduler.step500; cfg.iters remains6750",
            "checkpoint_policy": "All disposable_training checkpoints are diagnostic-only; prohibited as continuation initialization"}


def gradient_arrays(model):
    import numpy as np
    layout, arrays = [], []
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        layout.append({"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype), "has_gradient": grad is not None})
        if grad is not None:
            value = grad.detach().cpu().numpy().astype(np.float64).reshape(-1)
            require(np.isfinite(value).all(), "Nonfinite backward gradient")
            arrays.append(value)
    require(bool(arrays), "Backward produced no gradients")
    return np.concatenate(arrays), layout


def compare_equivalence(candidate, reference, candidate_arrays, reference_arrays):
    import numpy as np
    identity_keys = ["config_sha256", "manifest_sha256", "source_sha256", "probe_script_sha256", "case_id",
                     "initial_weight_sha256", "batch_sha256", "normalizer_sha256", "ordered_query_sha256",
                     "gradient_layout", "model_provenance", "versions", "gpu"]
    require(reference.get("mode") == "equivalence" and reference.get("status") == "complete_equivalence"
            and reference.get("passed") is True and reference.get("allocator", {}).get("arm") == "native"
            and candidate.get("allocator", {}).get("arm") == "expandable"
            and reference.get("optimizer_updates") == candidate.get("optimizer_updates") == 0,
            "Equivalence requires a complete native baseline and a fresh expandable candidate")
    require(all(candidate.get(key) == reference.get(key) for key in identity_keys), "Equivalence identity/initial state differs")
    checks = {}
    for name, limit, rtol, atol in (("prediction", TOLERANCES["prediction_relative_l2"], TOLERANCES["prediction_rtol"], TOLERANCES["prediction_atol"]),
            ("gradient", TOLERANCES["gradient_relative_l2"], TOLERANCES["gradient_rtol"], TOLERANCES["gradient_atol"]),
            ("post_clip_gradient", TOLERANCES["gradient_relative_l2"], TOLERANCES["gradient_rtol"], TOLERANCES["gradient_atol"])):
        a, b = candidate_arrays[name].astype(np.float64), reference_arrays[name].astype(np.float64)
        require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all(), "Malformed equivalence arrays")
        relative = float(np.linalg.norm(a-b) / max(float(np.linalg.norm(b)), 1e-12))
        checks[name] = {"relative_l2": relative, "max_absolute_difference": float(np.max(np.abs(a-b))),
                        "passed": relative <= limit and bool(np.allclose(a, b, rtol=rtol, atol=atol))}
    checks["loss"] = {"candidate": candidate["loss"], "reference": reference["loss"],
                       "passed": math.isclose(candidate["loss"], reference["loss"], rel_tol=TOLERANCES["loss_rtol"], abs_tol=TOLERANCES["loss_atol"])}
    return {"passed": all(check["passed"] for check in checks.values()), "checks": checks, "tolerances": TOLERANCES}


def equivalence(cfg, train, output, case_id, libs):
    import numpy as np
    torch, core, dataset, fingerprint = libs["torch"], libs["train"], libs["dataset"], libs["fingerprint"]
    selected = [sample for sample in train if str(sample["case"]) == str(case_id)]
    require(len(selected) == 1 and selected[0].get("partition") == "train", "Equivalence case must belong to the original TRAIN partition")
    norm = dataset.Normalizer().fit(train)
    core.set_seed(cfg["seed"])
    cache = core.GeometryFeatureCache()
    for sample in train:
        cache.get(sample)
    first = dataset.build_tensors(train[0], norm, device="cpu", **core._tensor_options(cfg))
    model = core.build_model(cfg, first["feat"].shape[1]).to(cfg["device"])
    model.train()
    initial = fingerprint(model.state_dict())
    rng = np.random.default_rng(cfg["seed"])
    order = np.arange(len(train))
    rng.shuffle(order)  # Exactly the draw preceding the production first query draw.
    batch, indices = core.prepare_training_batch(selected[0], norm, cfg, rng, device=cfg["device"], geometry_cache=cache)
    batch_hash, norm_hash = fingerprint(batch), fingerprint(norm.state())
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["train"].get("amp", False)):
        prediction = core.forward_model(model, batch)
    prediction = prediction.float()
    loss = core._supervised_loss(prediction, batch, cfg["train"])
    require(bool(torch.isfinite(loss)), "Nonfinite equivalence loss")
    model.zero_grad(set_to_none=True)
    loss.backward()
    gradient, layout = gradient_arrays(model)
    if cfg["train"].get("grad_clip", 0):
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"], error_if_nonfinite=True)
    post_clip_gradient, clipped_layout = gradient_arrays(model)
    require(layout == clipped_layout and fingerprint(model.state_dict()) == initial
            and fingerprint(batch) == batch_hash and fingerprint(norm.state()) == norm_hash,
            "Equivalence forward/backward mutated weights, inputs or normalization")
    arrays = {"prediction": prediction.detach().cpu().numpy(), "gradient": gradient, "post_clip_gradient": post_clip_gradient}
    require(all(np.isfinite(value).all() for value in arrays.values()), "Nonfinite equivalence arrays")
    np.savez_compressed(output / "equivalence_arrays.npz", **arrays)
    return {"status": "complete_equivalence", "passed": True, "discarded": True, "training_complete": False,
            "optimizer_updates": 0, "case_id": str(case_id), "loss": float(loss.detach()), "gradient_layout": layout,
            "initial_weight_sha256": initial, "final_model_state_sha256": initial,
            "batch_sha256": batch_hash, "normalizer_sha256": norm_hash,
            "ordered_query_sha256": hashlib.sha256(query_payload(selected[0], indices)).hexdigest(),
            "model_provenance": model.provenance(), "memory": memory_stats(torch, cfg["device"]),
            "query_rule": "seed1234; shuffle full TRAIN row order once, then the original query draw on the declared TRAIN case"}, arrays


def run(args):
    # This must precede any import of torch or a project module that imports it.
    allocator = validate_allocator_environment(args.allocator)
    repo, config_path, manifest_path, sources_path, output = [Path(value).expanduser().resolve() for value in
        (args.repo_root, args.config, args.manifest, args.frozen_sources, args.output_dir)]
    require(not output.exists(), "Probe output must be new; no overwrite or automatic retry")
    require(args.mode == "equivalence" or not args.compare_to, "Comparison applies only to equivalence mode")
    require(args.mode != "equivalence" or args.case_id, "Equivalence requires a predeclared training case ID")
    require(not args.compare_to or args.allocator == "expandable", "Only expandable equivalence may compare to native")
    sys.path.insert(0, str(repo))
    torch = importlib.import_module("torch")
    replication = importlib.import_module("benchmarks.parent_replication_20261010.run_replication")
    core = importlib.import_module("src.train_gen")
    dataset = importlib.import_module("src.dataset")
    loader = importlib.import_module("scripts.run_generalization")
    helper = importlib.import_module("benchmarks.parent_replication_20261010.evaluate_anchor_policies")
    require(all(Path(module.__file__).resolve().is_relative_to(repo) for module in (replication, core, dataset, loader, helper)),
            "Scientific modules are not from the requested frozen checkout")
    frozen = read(sources_path)
    require(replication.sources() == frozen, "Frozen replication scientific/helper source inventory changed")
    cfg = read(config_path)
    replication.validate_config(cfg, {"iters": 6750})
    require(cfg["train"]["iters"] == 6750 and cfg["seed"] == 1234 and cfg["train"]["eval_every"] == 450
            and cfg["augment"]["n_sensors"] == 4096 and cfg["train"]["geometry_cache"] is True
            and cfg["train"].get("amp", False) is False and cfg["device"] == "cuda",
            "Probe must retain the original full-budget seed1234 CUDA training configuration")
    require(cfg["benchmark"]["manifest_sha256"] == sha(manifest_path), "Config/manifest binding differs")
    manifest = replication.queue.load_benchmark(manifest_path)
    replication.queue._validate_manifest(manifest)
    require(torch.cuda.is_available() and torch.cuda.memory.get_allocator_backend() == "native", "Requires CUDA with native backend")
    artifacts = {str(path): sha(path) for path in (config_path, manifest_path, sources_path, Path(__file__).resolve())}
    libs = {"torch": torch, "train": core, "dataset": dataset, "fingerprint": helper.fingerprint}
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    plan = {"schema_version": 1, "kind": "abgatr_allocator_recovery_probe", "mode": args.mode, "allocator": allocator,
            "config_sha256": artifacts[str(config_path)], "manifest_sha256": artifacts[str(manifest_path)],
            "source_sha256": frozen, "artifact_sha256": artifacts, "probe_script_sha256": sha(__file__),
            "original_config": cfg, "training_schedule_updates": 6750, "stop_after_optimizer_updates": STOP_AFTER if args.mode == "production" else 0,
            "test_evaluations": 0, "field_loads": {"train": 0, "val": 0, "test": 0},
            "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda},
            "gpu": {"name": torch.cuda.get_device_name(), "total_memory": torch.cuda.get_device_properties(0).total_memory,
                    "capability": list(torch.cuda.get_device_capability())},
            "tolerances": TOLERANCES, "started_unix": started,
            "scope": "Disposable allocator diagnostic. No completed benchmark, validation-based model selection decision, final-test field evaluation or checkpoint continuation."}
    write(output / "plan.json", plan)
    try:
        train = loader.samples_from_manifest(manifest, "train", cfg["model"].get("use_eig", False), "0.001")
        plan["field_loads"]["train"] = len(train)
        if args.mode == "production":
            val = loader.samples_from_manifest(manifest, "val", cfg["model"].get("use_eig", False), "0.001")
            plan["field_loads"]["val"] = len(val)
            details = production(cfg, train, val, output, libs)
        else:
            details, arrays = equivalence(cfg, train, output, args.case_id, libs)
            if args.compare_to:
                reference_root = Path(args.compare_to).expanduser().resolve()
                reference = read(reference_root / "results.json")
                expected_outputs = reference.get("output_artifact_sha256", {})
                require(expected_outputs.get("equivalence_arrays.npz") == sha(reference_root / "equivalence_arrays.npz"), "Native equivalence arrays changed")
                require(expected_outputs.get("plan.json") == sha(reference_root / "plan.json"), "Native equivalence plan changed")
                require(read(reference_root / "plan.json")["artifact_sha256"] == reference.get("artifact_sha256"), "Native proof input bindings differ")
                for name, digest in reference["artifact_sha256"].items():
                    require(sha(name) == digest, "Native equivalence input artifact changed")
                import numpy as np
                with np.load(reference_root / "equivalence_arrays.npz", allow_pickle=False) as source:
                    reference_arrays = {key: source[key] for key in arrays}
                compared = compare_equivalence({**plan, **details}, reference, arrays, reference_arrays)
                details.update(comparison=compared, passed=compared["passed"],
                               reference_result_sha256=sha(reference_root / "results.json"), reference_dir=str(reference_root))
                if not compared["passed"]:
                    details["status"] = "failed_equivalence"
        require(replication.sources() == frozen and all(sha(path) == digest for path, digest in artifacts.items()),
                "Frozen source/config/manifest/helper changed during probe")
        require(all(sha(row["path"]) == row["sha256"] for row in manifest["rows"] if row["partition"] in {"train", "val"}),
                "Development field source bytes changed during probe")
        result = {**plan, **details}
    except Exception as exc:
        result = {**plan, "status": "failed", "passed": False, "discarded": True, "training_complete": False,
                  "error": f"{type(exc).__name__}: {exc}"}
    result.update(finished_unix=time.time(), wall_s=time.time() - started,
                  output_artifact_sha256={str(path.relative_to(output)): sha(path) for path in sorted(output.rglob("*")) if path.is_file()})
    write(output / "results.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("production", "equivalence"), required=True)
    parser.add_argument("--allocator", choices=("native", "expandable"), required=True)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--config", required=True, help="Original resolved JSON, retaining6750updates")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--frozen-sources", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--case-id")
    parser.add_argument("--compare-to", help="Completed native equivalence directory")
    args = parser.parse_args(argv)
    result = run(args)
    print(json.dumps({key: result.get(key) for key in ("status", "passed", "optimizer_updates", "error", "wall_s")}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
