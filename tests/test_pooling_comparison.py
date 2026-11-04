"""Frozen pooling comparison: real child acceptance with synthetic process runs."""
import copy
import io
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from benchmarks.parent_followup_20261006 import run_pooling_comparison as comparison
from scripts import run_parent_queue as queue
from tests import test_parent_queue as existing_queue_tests


class PoolingComparisonTests(unittest.TestCase):
    def setUp(self):
        # Reuse the existing valid 22-run child fixture instead of inventing a
        # weaker representation of the original queue or bypassing its checker.
        self.fixture = existing_queue_tests.ParentQueueTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        code, _ = self.fixture._run()
        self.assertEqual(code, 0)
        self.reference = self.fixture.output
        self.old_repo = self.fixture.repo
        self.root = self.fixture.root
        self.repo = self.root / "new_repo"
        shutil.copytree(self.old_repo, self.repo)
        self.config = self.repo / "configs/abgatr_nearest32.yaml"
        shutil.copyfile(comparison.ROOT / "configs/abgatr_nearest32.yaml", self.config)
        shutil.copyfile(comparison.ROOT / "src/abgatr_pooling.py", self.repo / "src/abgatr_pooling.py")
        self.output = self.root / "comparison"
        self.protocol = self.root / "comparison_protocol.json"
        self.protocol_payload = queue.read(comparison.ROOT / "benchmarks/parent_followup_20261006/pooling_comparison_protocol.json")
        queue.write(self.protocol, self.protocol_payload)
        self.proofs = {}
        for name in ("diagnostic", "preflight", "fit"):
            self.proofs[name] = self.root / f"{name}.json"
            queue.write(self.proofs[name], {"mocked_prerequisite": name})
        self.original_inventory = queue._artifact_inventory(self.reference)
        self.fixture.output = self.output
        self.fixture.commands = []
        self.mutation = None
        self.tie = False

    def child(self, command, **kwargs):
        child = self.fixture._child(command, **kwargs)
        run = Path(command[command.index("--run-dir") + 1])
        result = queue.read(run / "result.json")
        rate = float(command[command.index("--lr") + 1])
        score = 0.7 if not self.tie and rate == 0.0003 else 0.8
        for metric in (result["train"], result["val"], result["last"]["train"], result["last"]["val"]):
            metric["vel"] = score
            metric["group_macro"]["vel"] = score
        result["selection_score"] = score
        queue.write(run / "result.json", result)
        if self.mutation:
            self.mutation(run)
        return child

    def run_comparison(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(comparison, "ROOT", self.repo))
            stack.enter_context(patch.object(queue, "load_benchmark", side_effect=queue.read))
            stack.enter_context(patch.object(comparison, "_diagnostic_proof", return_value={}))
            stack.enter_context(patch.object(comparison, "_gate_proof", return_value={}))
            stack.enter_context(patch.object(comparison.subprocess, "Popen", side_effect=self.child))
            stack.enter_context(patch.object(comparison, "_terminate"))
            stack.enter_context(patch.object(comparison, "_make_summary", return_value={
                "analysis_status": "complete", "test_evaluations": 0}))
            stack.enter_context(patch.object(comparison, "_markdown", return_value="mocked spatial summary\n"))
            stack.enter_context(redirect_stderr(io.StringIO()))
            code = comparison.main([
                "--manifest", str(self.fixture.manifest_path), "--protocol", str(self.protocol),
                "--config", str(self.config), "--output-root", str(self.output),
                "--diagnostic-proof", str(self.proofs["diagnostic"]),
                "--preflight", str(self.proofs["preflight"]), "--fit-proof", str(self.proofs["fit"]),
                "--reference-queue", str(self.reference)])
        return code, queue.read(self.output / "status.json")

    def test_five_jobs_exact_budget_selection_pairing_and_original_evidence_preserved(self):
        self.fixture.timeout = True
        code, status = self.run_comparison()
        self.assertEqual(code, 0)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(len(self.fixture.commands), 5)
        self.assertEqual(sum(job["iters"] for job in status["jobs"]), 33750)
        self.assertEqual([job["seed"] for job in status["jobs"]], [1234, 1234, 2345, 3456, 4567])
        self.assertEqual(status["selected_learning_rate"]["lr"], 0.0003)
        self.assertEqual([job["lr"] for job in status["jobs"]], [0.0001, 0.0003, 0.0003, 0.0003, 0.0003])
        self.assertEqual(status["test_evaluations"], 0)
        self.assertTrue(all("--evaluate-test" not in command for command in self.fixture.commands))
        self.assertEqual(queue._artifact_inventory(self.reference), self.original_inventory)
        for job in status["jobs"]:
            cfg = queue.read(self.output / job["name"] / "config.json")
            self.assertEqual(cfg["train"]["field_norm"], "global")
            self.assertEqual(cfg["model"]["pooling_neighbors"], "nearest32_radius")
        self.assertEqual(status["summary_sha256"], queue.sha(self.output / "summary.json"))

    def test_exact_score_tie_selects_lower_rate(self):
        self.tie = True
        code, status = self.run_comparison()
        self.assertEqual(code, 0)
        self.assertEqual(status["selected_learning_rate"]["lr"], 0.0001)

    def test_child_failure_stops_without_retry_or_scientific_summary(self):
        self.fixture.failed_child = "screen_nearest_lr0.0003"
        code, status = self.run_comparison()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.fixture.commands), 2)
        self.assertEqual(status["jobs"][1]["status"], "failed")
        self.assertTrue(all(job["status"] == "not_run_after_failure" for job in status["jobs"][2:]))
        self.assertFalse((self.output / "summary.json").exists())

    def test_loaded_test_row_is_rejected(self):
        self.mutation = lambda run: queue.write(run / "loaded_samples.json", self.fixture.manifest["rows"])
        code, status = self.run_comparison()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.fixture.commands), 1)
        self.assertIn("held-out test", status["error"])

    def test_different_ordered_supervision_is_rejected(self):
        def mutate(run):
            for name in ("result.json", "run_metadata.json"):
                payload = queue.read(run / name)
                payload["sampling"]["sha256"] = "a" * 64
                queue.write(run / name, payload)
        self.mutation = mutate
        code, status = self.run_comparison()
        self.assertEqual(code, 1)
        self.assertIn("paired original baseline", status["error"])

    def test_original_checkpoint_tamper_during_training_is_rejected(self):
        self.mutation = lambda run: (self.reference / "confirm_seed2345_abgatr" / "best.pt").write_bytes(b"changed")
        code, status = self.run_comparison()
        self.assertEqual(code, 1)
        self.assertIn("Original reference artifacts changed", status["error"])

    def test_source_change_after_last_job_prevents_complete_summary(self):
        def mutate(run):
            if run.name == "confirm_seed4567_nearest":
                (self.repo / "src/train_gen.py").write_text("changed")
        self.mutation = mutate
        code, status = self.run_comparison()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.fixture.commands), 5)
        self.assertIn("source/config inventory changed", status["error"])
        self.assertFalse((self.output / "summary.json").exists())

    def test_previous_new_result_tamper_is_rejected(self):
        def mutate(run):
            if run.name == "screen_nearest_lr0.0003":
                path = self.output / "screen_nearest_lr0.0001/result.json"
                payload = queue.read(path)
                payload["wall_s"] += 1
                queue.write(path, payload)
        self.mutation = mutate
        code, status = self.run_comparison()
        self.assertEqual(code, 1)
        self.assertIn("Previously completed", status["error"])

    def test_no_overwrite_of_existing_output(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "must be new"):
            self.run_comparison()
        self.assertEqual(self.fixture.commands, [])

    def test_protocol_refuses_normalization_budget_threshold_and_fit_changes(self):
        for name, value in (("field_norm", "persample"), ("iters", 6751),
                            ("confirmation_seeds", [1234, 3456, 4567]), ("test_evaluations", 1),
                            ("future_method_gate", dict(comparison.GATE, relative_reduction=0.0)),
                            ("fit_gate", dict(comparison.FIT_GATE, lr=0.0001))):
            changed = dict(self.protocol_payload, **{name: value})
            with self.subTest(name=name), self.assertRaises(ValueError):
                comparison._validate_protocol(changed)

    def test_scientific_config_guard_allows_support_but_rejects_other_changes(self):
        baseline = queue.read(self.reference / "screen_abgatr_lr0.0001/config.json")
        candidate = copy.deepcopy(baseline)
        candidate["model"]["pooling_neighbors"] = "nearest32_radius"
        candidate["seed"] = 2345
        candidate["train"]["lr"] = 0.0003
        comparison._same_science(candidate, baseline)
        for group, key, value in (("train", "field_norm", "persample"),
                                  ("model", "pooling_radius", 0.1),
                                  ("augment", "n_sensors", 2048),
                                  ("train", "grad_clip", 0.0)):
            changed = copy.deepcopy(candidate)
            changed[group][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "scientific settings"):
                comparison._same_science(changed, baseline)

    def test_source_allowlist_rejects_unrelated_scientific_edits(self):
        original = queue._source_hashes(self.old_repo)
        current = queue._source_hashes(self.repo)
        comparison._source_changes(original, current)
        current["src/train_gen.py"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "beyond the declared"):
            comparison._source_changes(original, current)


class PoolingDevelopmentDecisionTests(unittest.TestCase):
    def records(self, candidate_errors, parent_errors=None):
        reference, candidate = [], []
        for seed, error in zip(comparison.SEEDS, candidate_errors):
            for destination, arm, value in ((reference, "upstream", 0.6),
                                            (candidate, "nearest32_radius", error)):
                parents = {str(parent): value for parent in range(6)}
                if destination is candidate and parent_errors is not None:
                    parents = {str(parent): value for parent, value in enumerate(parent_errors)}
                    value = sum(parents.values()) / len(parents)
                destination.append({"seed": seed, "arm": arm, "selected_parent_macro": value,
                                    "last_parent_macro": value, "selected_parent_errors": parents,
                                    "last_parent_errors": parents, "selected_initialization": False})
        return candidate, reference

    def test_requires_mean_improvement_all_three_seeds_and_four_parents(self):
        candidate, reference = self.records([0.53, 0.52, 0.53])
        self.assertTrue(comparison._decision(candidate, reference)["development_gate_passed"])
        for scores, parent_errors in (([0.59, 0.59, 0.59], None),
                                     ([0.4, 0.4, 0.61], None),
                                     ([0.5, 0.5, 0.5], [0.2, 0.2, 0.2, 0.61, 0.61, 0.61])):
            candidate, reference = self.records(scores, parent_errors)
            self.assertFalse(comparison._decision(candidate, reference)["development_gate_passed"])


if __name__ == "__main__":
    unittest.main()
