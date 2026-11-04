"""A mocked child process exercises all frozen queue acceptance and halt paths."""
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from scripts import run_context_queue as queue
from scripts import run_generalization as generalization
from src.train_gen import _context_options


class ContextQueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.repo = self.root / "repo"
        for directory in ("src", "scripts", "configs"):
            (self.repo / directory).mkdir(parents=True)
        for name in ("src/train_gen.py", "src/dataset.py", "scripts/run_context_queue.py",
                     "scripts/run_cluster_pilot.py", "scripts/run_generalization.py",
                     "scripts/run_retrieval.py", "configs/transolver.yaml", "configs/abgatr.yaml"):
            (self.repo / name).write_text(f"frozen fixture {name}\n")
        self.data = self.root / "data"
        self.data.mkdir()
        self.data_file = self.data / "inventory-payload"
        self.data_file.write_bytes(b"all original input bytes")
        self.split = self.root / "split.json"
        self.split.write_text("historical split bytes")
        self.mapping = self.root / "parents.csv"
        self.mapping.write_text("authoritative parent mapping bytes")
        self.protocol = self.root / "protocol.json"
        protocol_source = Path(queue.__file__).resolve().parents[1] / "benchmarks/CONTEXT_PROTOCOL_20261004.json"
        self.protocol.write_bytes(protocol_source.read_bytes())
        self.output = self.root / "queue"
        self.commands = []
        self.mutation = None
        self.exit_code = 0
        self.timeout_once = False

    def manifest(self, *_args, **_kwargs):
        return {"kind": "aneumo_two_cluster_pilot", "mode": "two_cluster_validation_pilot",
                "dataset_root": str(self.data), "selected_condition": "0.001",
                "inventory_sha256": queue.sha(self.data_file), "rows": [],
                "source_split_sha256": queue.sha(self.split),
                "parent_map_sha256": queue.sha(self.mapping), "n_test_samples": 0,
                "ready_for_parent_exclusive": False, "claim_scope": "Two-parent development diagnostic"}

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value, indent=2) + "\n")

    def child(self, command, stdout, stderr):
        self.commands.append(command)
        run = Path(command[command.index("--run-dir") + 1])
        run.mkdir()
        cfg = json.loads((self.output / "frozen_job_configs.json").read_text())[run.name]
        manifest = json.loads((self.output / "frozen_pilot_manifest.json").read_text())
        self.write(run / "pilot_manifest.json", manifest)
        cfg["pilot"] = {"independent_test": False, "ready_for_parent_exclusive": False,
                        "manifest_sha256": queue.sha(run / "pilot_manifest.json")}
        seed = command[command.index("--seed") + 1]
        sampling = {"available": True, "updates": 2000,
                    "sha256": hashlib.sha256(seed.encode()).hexdigest()}
        metrics = {"vel": 0.8, "group_macro": {"vel": 0.8}}
        result = {"iter": 200, "last_iter": 2000, "targets": "velocity",
                  "selection_metric": "vel", "selection_aggregation": "group_macro",
                  "selection_score": 0.8, "reload_verified": True,
                  "sampling": sampling, "wall_s": 10.0, "train": metrics, "val": metrics,
                  "last": {"iter": 2000, "checkpoint": "last.pt", "train": metrics, "val": metrics}}
        frozen = json.loads((self.output / "frozen_sources.json").read_text())
        for filename in ("best.pt", "last.pt"):
            (run / filename).write_bytes(b"mocked model weights")
        meta = {"status": "complete", "test_evaluations": 0, "reload_verified": True,
                "best_iter": 200, "last_iter": 2000, "sampling": copy.deepcopy(sampling),
                "checkpoint_sha256": {name: queue.sha(run / name) for name in ("best.pt", "last.pt")},
                "source_sha256": {Path(name).name: digest for name, digest in frozen.items()
                                  if name.startswith("src/")}}
        provenance = {"source_sha256": {name: digest for name, digest in frozen.items()
                                        if name.startswith("src/") or name in (
                                            "scripts/run_cluster_pilot.py", "scripts/run_generalization.py",
                                            "scripts/run_retrieval.py")},
                      "inventory_sha256": manifest["inventory_sha256"],
                      "cluster_split_sha256": manifest["source_split_sha256"]}
        payloads = {"config.json": cfg, "result.json": result, "run_metadata.json": meta,
                    "source_provenance.json": provenance,
                    "pilot_summary.json": {"independent_test": False, "test_evaluations": 0},
                    "pilot_manifest.json": manifest}
        if self.mutation is not None:
            self.mutation(len(self.commands), run, payloads)
        for name, payload in payloads.items():
            self.write(run / name, payload)
        owner = self

        class Process:
            pid = 12345
            waited = False

            def wait(self, timeout):
                if owner.timeout_once and not self.waited:
                    self.waited = True
                    raise subprocess.TimeoutExpired(command, timeout)
                return owner.exit_code

        return Process()

    def run_queue(self):
        args = ["--dataset-root", str(self.data), "--cluster-split", str(self.split),
                "--parent-map", str(self.mapping), "--protocol", str(self.protocol),
                "--output-root", str(self.output)]
        with patch.object(queue, "__file__", str(self.repo / "scripts/run_context_queue.py")), \
                patch.object(queue, "build_pilot_manifest", side_effect=self.manifest), \
                patch.object(queue.subprocess, "Popen", side_effect=self.child), \
                redirect_stdout(io.StringIO()):
            code = queue.main(args)
        return code, json.loads((self.output / "status.json").read_text())

    def assert_halted(self, expected_jobs=1):
        code, status = self.run_queue()
        self.assertEqual(code, 1)
        self.assertEqual(status["status"], "halted")
        self.assertEqual(len(self.commands), expected_jobs)
        self.assertEqual(status["jobs"][expected_jobs - 1]["status"], "failed")
        self.assertTrue(all(job["status"] == "not_run_after_failure" for job in status["jobs"][expected_jobs:]))
        return status

    def test_all_fifteen_jobs_use_frozen_schedule_and_no_test(self):
        self.timeout_once = True
        code, status = self.run_queue()
        self.assertEqual(code, 0)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(len(self.commands), 15)
        self.assertFalse(status["independent_test"])
        expected = [(seed, *arm) for seed in (1234, 2345, 3456) for arm in queue.ARMS]
        for command, (seed, arm, model, context, center) in zip(self.commands, expected):
            values = lambda flag: command[command.index(flag) + 1]
            self.assertEqual(values("--seed"), str(seed))
            self.assertEqual(values("--model"), model)
            self.assertEqual(values("--input-context"), context)
            self.assertEqual(values("--centroid-mode"), center)
            for flag, value in (("--condition", "0.001"), ("--iters", "2000"),
                                ("--eval-every", "200"), ("--log-every", "50"),
                                ("--n-sensors", "4096"), ("--device", "cuda")):
                self.assertEqual(values(flag), value)
            self.assertIn("--cache-geometry", command)
            self.assertIn("--report-last", command)
            self.assertNotIn("--evaluate-test", command)
            if model == "transolver":
                self.assertIn("--boundary-features", command)
        self.assertEqual(queue.sha(self.protocol), status["protocol_sha256"])
        self.assertTrue(all(job["status"] == "complete" for job in status["jobs"]))

    def test_nonzero_child_exit_halts_without_next_job(self):
        self.exit_code = 2
        self.assert_halted()

    def test_unequal_sampling_digest_halts_same_seed(self):
        def mutate(number, run, payloads):
            if number == 2:
                for file in ("result.json", "run_metadata.json"):
                    payloads[file]["sampling"]["sha256"] = "a" * 64
        self.mutation = mutate
        self.assert_halted(2)

    def test_source_mutation_during_final_child_is_caught(self):
        def mutate(number, run, payloads):
            if number == 15:
                (self.repo / "src/train_gen.py").write_text("modified during final child")
        self.mutation = mutate
        self.assert_halted(15)

    def test_changed_inventory_split_parent_or_protocol_halts(self):
        for path in (self.data_file, self.split, self.mapping, self.protocol):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                self.output = self.root / f"queue-{path.name}"
                self.commands = []
                self.mutation = lambda number, run, payloads, p=path: p.write_bytes(b"mutated input")
                self.assert_halted()
                path.write_bytes(original)

    def test_invalid_child_artifacts_halt(self):
        mutations = [
            lambda p: p["pilot_manifest.json"].update(inventory_sha256="different"),
            lambda p: p["config.json"]["train"].update(n_sensors=2048),
            lambda p: p["run_metadata.json"].update(test_evaluations=1),
            lambda p: p["run_metadata.json"].update(status="running"),
            lambda p: p["result.json"]["sampling"].update(sha256=None),
            lambda p: p["result.json"]["sampling"].update(updates=1999),
            lambda p: p["result.json"].update(test={"vel": 0.5}),
            lambda p: p["result.json"]["last"].update(iter=1800),
            lambda p: p["source_provenance.json"]["source_sha256"].update({"src/train_gen.py": "modified"}),
            lambda p: p["run_metadata.json"]["checkpoint_sha256"].update({"best.pt": "modified"}),
        ]
        for i, mutation in enumerate(mutations):
            with self.subTest(mutation=i):
                self.output = self.root / f"bad-artifact-{i}"
                self.commands = []
                self.mutation = lambda number, run, payloads, change=mutation: change(payloads)
                self.assert_halted()

    def test_contradictory_protocol_rejected_before_launch(self):
        original = json.loads(self.protocol.read_text())
        for key, value in (("eval_every", 100), ("supervised_interior_points", 2048),
                           ("arms", ["full_fixed"]), ("augmentation", True),
                           ("physics_weight", 1), ("test_evaluations", 1), ("targets", "all")):
            with self.subTest(key=key):
                self.write(self.protocol, dict(original, **{key: value}))
                with self.assertRaises(ValueError):
                    self.run_queue()
                self.assertFalse(self.output.exists())
                self.assertEqual(self.commands, [])


class ContextCLIConfigurationTests(unittest.TestCase):
    def test_direct_cli_context_is_compatible_with_trainer_guards(self):
        base = ["--manifest", "unused", "--input-context", "full", "--centroid-mode", "fixed",
                "--cache-geometry", "--report-last"]
        cfg = generalization.configuration(generalization.parser().parse_args(base))
        self.assertFalse(cfg["augment"]["rotate"])
        self.assertEqual(_context_options(cfg)["input_context"], "full")
        for options in (["--aug"], ["--targets", "all"], ["--frame", "global"],
                        ["--phys-weight", "0.1"], ["--jitter-frac", "0.1"]):
            with self.subTest(options=options), self.assertRaises(ValueError):
                generalization.configuration(generalization.parser().parse_args(base + options))


if __name__ == "__main__":
    unittest.main()
