"""Mocked children exercise real queue sequencing and artifact acceptance."""
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from unittest.mock import patch

from scripts import run_parent_queue as queue


class ParentQueueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / "repo"
        for directory in ("src", "scripts", "configs"):
            (self.repo / directory).mkdir(parents=True)
        for name in ("src/train_gen.py", "src/dataset.py", "src/benchmark.py",
                     "scripts/run_parent_queue.py", "scripts/run_parent_fit_gate.py",
                     "scripts/run_generalization.py", "scripts/run_retrieval.py",
                     "configs/transolver.yaml", "configs/abgatr.yaml"):
            (self.repo / name).write_text(name)
        self.output = self.root / "output"
        self.manifest_path = self.root / "main.json"
        rows = []
        for parent in range(1, 31):
            partition = "train" if parent <= 18 else "val" if parent <= 24 else "test"
            for variant in range(3):
                case = str(parent * 10 + variant)
                rows.append({"case_id": case, "parent_id": str(parent), "partition": partition,
                             "condition": "0.001", "path": str(self.root / "data" / f"{case}_m0.001.npz"),
                             "sha256": hashlib.sha256(case.encode()).hexdigest(), "size_bytes": 10})
        self.manifest = {"mode": "parent_exclusive", "ready_for_parent_exclusive": True,
                         "conditions": ["0.001"], "dataset_root": str(self.root / "data"), "rows": rows}
        queue.write(self.manifest_path, self.manifest)
        replicates = []
        for rep in (1, 2, 3):
            entry = {"replicate": rep}
            for kind in ("wide", "narrow"):
                manifest = copy.deepcopy(self.manifest)
                manifest["rows"] = [r for r in manifest["rows"] if r["partition"] != "train" or
                    (int(r["case_id"]) % 10 == rep - 1 if kind == "wide" else
                     6 * (rep - 1) < int(r["parent_id"]) <= 6 * rep)]
                path = self.root / f"{rep}_{kind}.json"
                queue.write(path, manifest)
                entry[kind + "_manifest"] = path.name
            replicates.append(entry)
        self.plan = self.root / "plan.json"
        queue.write(self.plan, {"schema_version": 1, "replicates": replicates})
        self.protocol = self.root / "protocol.json"
        queue.write(self.protocol, {"schema_version": 1, "frozen_before_training": True,
                    "condition": "0.001", "screen_seed": 1234,
                    "confirmation_seeds": [2345, 3456, 4567], "iters": 6750,
                    "diversity_iters": 2250, "eval_every": 450, "log_every": 100,
                    "supervised_interior_points": 4096, "arms": list(queue.ARMS),
                    "learning_rates": queue.RATES, "diversity_seed": 2345,
                    "augmentation": False, "physics_weight": 0, "targets": "velocity",
                    "test_evaluations": 0, "claim_scope": "development only"})
        self.gates = self.root / "gates.json"
        queue.write(self.gates, {"fixture": True})
        self.commands = []
        self.mutation = None
        self.failed_child = None
        self.timeout = False

    def _child(self, command, **kwargs):
        self.commands.append(command)
        run = Path(command[command.index("--run-dir") + 1])
        job = next(j for j in queue.read(self.output / "status.json")["jobs"] if j["name"] == run.name)
        manifest = queue.read(job["manifest"])
        frozen = queue.read(self.output / "frozen_sources.json")
        run.mkdir()
        queue.write(run / "loaded_manifest.json", manifest)
        queue.write(run / "loaded_samples.json", [r for r in manifest["rows"] if r["partition"] != "test"])
        metric = {"vel": 0.8, "group_macro": {"vel": 0.8}}
        if job["stage"] == "retrieval":
            result = {"val": metric, "test_evaluations": 0, "wall_s": 1.0}
            keys = ["scripts/run_retrieval.py", "scripts/run_generalization.py", "src/benchmark.py",
                    "src/dataset.py", "src/train_gen.py"]
            provenance = {"source_sha256": {k: frozen[k] for k in keys},
                          "manifest_sha256": queue.sha(job["manifest"])}
        else:
            candidate = queue.read(self.output / "frozen_job_candidates.json")[job["name"]][str(job["lr"])]
            queue.write(run / "config.json", candidate["config"])
            score = 0.75 if job["arm"] == "control" and job["lr"] == 0.001 else 0.8
            metric = {"vel": score, "group_macro": {"vel": score}}
            sampling = {"available": True, "updates": job["iters"], "sha256": hashlib.sha256(
                f"{job['manifest']}/{job['seed']}/{job['iters']}".encode()).hexdigest()}
            result = {"val": metric, "train": metric, "last": {"iter": job["iters"],
                      "train": metric, "val": metric}, "iter": 0, "last_iter": job["iters"],
                      "targets": "velocity", "selection_metric": "vel", "selection_aggregation": "group_macro",
                      "selection_score": score, "reload_verified": True, "sampling": sampling, "wall_s": 1.0}
            for name in ("best.pt", "last.pt"):
                (run / name).write_bytes(name.encode())
            metadata = {"status": "complete", "reload_verified": True, "test_evaluations": 0,
                        "source_sha256": {Path(k).name: v for k, v in frozen.items() if k.startswith("src/")},
                        "checkpoint_sha256": {name: queue.sha(run / name) for name in ("best.pt", "last.pt")},
                        "best_iter": 0, "last_iter": job["iters"], "sampling": sampling,
                        "cohorts": {}, "cohort_provenance": {}}
            for partition in ("train", "val"):
                rows = [r for r in manifest["rows"] if r["partition"] == partition]
                metadata["cohorts"][partition] = [Path(r["path"]).stem for r in rows]
                metadata["cohort_provenance"][partition] = [{"case": r["case_id"], "parent_id": r["parent_id"],
                    "partition": partition, "source_sha256": r["sha256"]} for r in rows]
            queue.write(run / "run_metadata.json", metadata)
            provenance = {"source_sha256": {k: v for k, v in frozen.items()
                          if k.startswith("src/") or k == "scripts/run_generalization.py"}}
        queue.write(run / "source_provenance.json", provenance)
        queue.write(run / "result.json", result)
        if self.mutation:
            self.mutation(run, job)
        code = 7 if self.failed_child == job["name"] else 0
        parent = self

        class Child:
            pid = 123

            def wait(self, timeout):
                if parent.timeout:
                    parent.timeout = False
                    raise subprocess.TimeoutExpired(command, timeout)
                return code
        return Child()

    def _run(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(queue, "ROOT", self.repo))
            stack.enter_context(patch.object(queue, "load_benchmark", side_effect=queue.read))
            stack.enter_context(patch.object(queue, "_validate_gates", return_value={str(self.gates): queue.sha(self.gates)}))
            stack.enter_context(patch.object(queue.subprocess, "Popen", side_effect=self._child))
            stack.enter_context(redirect_stdout(io.StringIO()))
            result = queue.main(["--manifest", str(self.manifest_path), "--protocol", str(self.protocol),
                                 "--gates", str(self.gates), "--diversity-plan", str(self.plan),
                                 "--output-root", str(self.output)])
        return result, queue.read(self.output / "status.json")

    def test_complete_frozen_stages_ties_and_fresh_confirmation_seeds(self):
        self.timeout = True
        code, status = self._run()
        self.assertEqual(code, 0)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(len(self.commands), 22)
        self.assertEqual([v["lr"] for v in status["selected_learning_rates"].values()], [0.001, 0.0003, 0.0001])
        self.assertTrue(all(not v["learned_checkpoint"] for v in status["selected_learning_rates"].values()))
        confirmations = [j for j in status["jobs"] if j["stage"] == "confirmation"]
        self.assertEqual({j["seed"] for j in confirmations}, {2345, 3456, 4567})
        self.assertEqual(len(confirmations), 9)
        self.assertTrue(all("--evaluate-test" not in command for command in self.commands))
        self.assertEqual(len([j for j in status["jobs"] if j["stage"] == "diversity"]), 6)
        self.assertTrue(all(j["iters"] == 2250 for j in status["jobs"] if j["stage"] == "diversity"))

    def test_nonzero_child_stops_queue(self):
        self.failed_child = "screen_control_lr0.0003"
        code, status = self._run()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.commands), 2)
        self.assertTrue(all(j["status"] == "not_run_after_failure" for j in status["jobs"][2:]))

    def test_source_change_after_final_child_stops_completion(self):
        def mutate(run, job):
            if job["name"] == "diversity_rep3_narrow":
                (self.repo / "src/dataset.py").write_text("changed")
        self.mutation = mutate
        code, status = self._run()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.commands), 22)
        self.assertIn("Source/config inventory changed", status["jobs"][-1]["error"])

    def test_unexpected_test_loaded_rows_rejected(self):
        def mutate(run, job):
            if job["stage"] == "retrieval":
                queue.write(run / "loaded_samples.json", self.manifest["rows"])
        self.mutation = mutate
        code, status = self._run()
        self.assertEqual(code, 1)
        self.assertIn("held-out test", status["jobs"][0]["error"])
        self.assertEqual(len(self.commands), 1)

    def test_sampling_sequence_mismatch_rejected(self):
        def mutate(run, job):
            if job["name"] == "screen_control_lr0.001":
                for name in ("result.json", "run_metadata.json"):
                    payload = queue.read(run / name)
                    payload["sampling"]["sha256"] = "a" * 64
                    queue.write(run / name, payload)
        self.mutation = mutate
        code, status = self._run()
        self.assertEqual(code, 1)
        self.assertIn("supervision sequences", status["jobs"][2]["error"])

    def test_checkpoint_corruption_rejected(self):
        def mutate(run, job):
            if job["stage"] == "screen":
                (run / "last.pt").write_bytes(b"corrupted")
        self.mutation = mutate
        code, status = self._run()
        self.assertEqual(code, 1)
        self.assertIn("checkpoint hash mismatch", status["jobs"][1]["error"])

    def test_protocol_and_subsets_fail_closed(self):
        protocol = queue.read(self.protocol)
        protocol["test_evaluations"] = 1
        with self.assertRaises(ValueError):
            queue._validate_protocol(protocol)
        subset = queue.read(self.root / "1_wide.json")
        subset["rows"][-1]["sha256"] = "a" * 64
        queue.write(self.root / "1_wide.json", subset)
        with patch.object(queue, "load_benchmark", side_effect=queue.read), self.assertRaisesRegex(ValueError, "preserve"):
            queue._load_diversity(self.plan, self.manifest)

    def test_gate_bindings_thresholds_and_corrupted_checkpoint(self):
        self.manifest["inventory_sha256"] = "d" * 64
        queue.write(self.manifest_path, self.manifest)
        manifest_hash = queue.sha(self.manifest_path)
        frozen = queue._source_hashes(self.repo)
        sources = {k: v for k, v in frozen.items() if k.startswith("src/") or
                   k in ("scripts/run_parent_fit_gate.py", "scripts/run_generalization.py")}
        audit = self.root / "audit.json"
        queue.write(audit, {"passed": True, "manifest_sha256": manifest_hash,
                           "inventory_sha256": "d" * 64, "partitions_opened": ["train"]})
        bundle = {"schema_version": 1, "manifest_sha256": manifest_hash,
                  "data_audit": audit.name, "fit_gates": {}, "preflights": {}}
        for category in ("fit_gates", "preflights"):
            for arm, (model, context, center) in queue.ARMS.items():
                directory = self.root / f"{category}_{arm}"
                directory.mkdir()
                bundle[category][arm] = directory.name
                cfg = queue.configuration(queue.training_parser().parse_args([
                    "--manifest", str(self.manifest_path), "--model", model, "--boundary-features",
                    "--input-context", context, "--centroid-mode", center, "--cache-geometry"]))
                queue.write(directory / "config.json", cfg)
                queue.write(directory / "loaded_manifest.json", self.manifest)
                result = {"manifest_sha256": manifest_hash, "inventory_sha256": "d" * 64,
                          "arm": arm, "test_evaluations": 0, "validation_evaluations": 0,
                          "source_sha256": sources, "config_sha256": queue.sha(directory / "config.json")}
                preflight = category == "preflights"
                if preflight:
                    result.update(preflight_passed=True, test_arrays_loaded=0, optimizer_state_discarded=True)
                else:
                    queue.write(directory / "selection.json", {})
                    queue.write(directory / "loaded_samples.json", [self.manifest["rows"][0]])
                    for name in ("best.pt", "last.pt"):
                        (directory / name).write_bytes(b"checkpoint")
                    result.update(passed=True, gate={"max_relative_l2": 0.25, "min_relative_reduction": 0.5},
                                  initial={"vel": 1.0}, best={"vel": 0.2}, checkpoint_sha256={
                                      name: queue.sha(directory / name) for name in ("best.pt", "last.pt")})
                result_name = "preflight.json" if preflight else "result.json"
                queue.write(directory / result_name, result)
                queue.write(directory / "completion.json", {"status": "complete", "passed": True,
                    "arm": arm, "preflight": preflight, "result_sha256": queue.sha(directory / result_name)})
                queue.write(directory / "source_provenance.json", {"manifest_sha256": manifest_hash,
                    "inventory_sha256": "d" * 64, "source_sha256": sources})
        queue.write(self.gates, bundle)
        with patch.object(queue, "load_benchmark", side_effect=queue.read):
            hashes = queue._validate_gates(self.gates, self.manifest_path, frozen)
            self.assertIn(str(self.root / "fit_gates_control" / "best.pt"), hashes)
            (self.root / "fit_gates_control" / "best.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checkpoint checksum"):
                queue._validate_gates(self.gates, self.manifest_path, frozen)


if __name__ == "__main__":
    unittest.main()
