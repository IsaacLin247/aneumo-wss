"""Recover completed children without changing their experiment or provenance.

The historical fixture deliberately differs from a new queue: its frozen
candidate omits the trainer's persisted selection_metric default.  Reusing the
new resolver to construct both sides would fail to reproduce the original bug.
"""
import copy
from contextlib import ExitStack, redirect_stdout
import io
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from scripts import analyze_parent_queue as analysis
from scripts import run_parent_queue as queue
from tests import test_analyze_parent_queue as analysis_tests
from tests import test_parent_queue as queue_tests


CORE_FILES = (
    "status.json", "protocol.json", "frozen_sources.json",
    "frozen_input_hashes.json", "frozen_manifests.json",
    "frozen_job_candidates.json",
)
IMPORTED_JOBS = ["retrieval", "screen_control_lr0.0003"]
KNOWN_FAILURE = "RuntimeError: Child resolved configuration differs from frozen candidate"


class ParentContinuationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = queue_tests.ParentQueueTests(
            methodName="test_complete_frozen_stages_ties_and_fresh_confirmation_seeds")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        (f.repo / "scripts/analyze_parent_queue.py").write_text("old analyzer\n")
        code, old_status = f._run()
        self.assertEqual(code, 0)
        self._freeze_historical_fixture(old_status)

    def _freeze_historical_fixture(self, old_status):
        f = self.fixture
        self.old_root = f.output
        self.new_root = f.root / "continued"
        self.amendment = f.root / "continuation_amendment.json"

        # Keep only the two children actually executed before the real halt.
        for job in old_status["jobs"][2:]:
            shutil.rmtree(self.old_root / job["name"])
            Path(job["log"]).unlink()
        (self.old_root / "selected_learning_rates.json").unlink()
        old_status.update(status="halted", selected_learning_rates={})
        first_neural = old_status["jobs"][1]
        first_neural.update(status="failed", exit_code=0, error=KNOWN_FAILURE)
        for key in ("sampling_sha256", "selection_score", "selected_iteration",
                    "learned_checkpoint", "last", "selected_val", "wall_s"):
            first_neural.pop(key, None)
        for job in old_status["jobs"][2:]:
            for key in ("command", "pid", "exit_code", "started_at", "finished_at",
                        "sampling_sha256", "selection_score", "selected_iteration",
                        "learned_checkpoint", "last", "selected_val", "wall_s"):
                job.pop(key, None)
            if job["stage"] in ("confirmation", "diversity"):
                job["lr"] = None
            job["status"] = "not_run_after_failure"
        queue.write(self.old_root / "status.json", old_status)
        candidates = queue.read(self.old_root / "frozen_job_candidates.json")
        for rates in candidates.values():
            for candidate in rates.values():
                self.assertEqual(candidate["config"]["train"].pop("selection_metric"), "vel")
        queue.write(self.old_root / "frozen_job_candidates.json", candidates)
        self.assertEqual(queue.read(self.old_root / IMPORTED_JOBS[1] / "config.json")
                         ["train"]["selection_metric"], "vel")

        old_sources = queue.read(self.old_root / "frozen_sources.json")
        changes = {}
        for name in ("scripts/run_parent_queue.py", "scripts/analyze_parent_queue.py"):
            (f.repo / name).write_text("corrected orchestration: " + name + "\n")
            changes[name] = {"before": old_sources[name], "after": queue.sha(f.repo / name)}
        queue.write(self.amendment, {
            "schema_version": 1,
            "kind": "parent_queue_config_default_recovery",
            "source_queue": str(self.old_root),
            "imported_jobs": IMPORTED_JOBS,
            "source_changes": changes,
            "original_core_sha256": self._core_hashes(),
        })
        f.output = self.new_root
        f.commands.clear()

    def _core_hashes(self):
        return {name: queue.sha(self.old_root / name) for name in CORE_FILES}

    def _rebind_core(self):
        amendment = queue.read(self.amendment)
        amendment["original_core_sha256"] = self._core_hashes()
        queue.write(self.amendment, amendment)

    @staticmethod
    def _tree_hashes(root):
        return {str(path.relative_to(root)): queue.sha(path)
                for path in sorted(root.rglob("*")) if path.is_file()}

    def _run_continuation(self, extra_args=None):
        f = self.fixture
        args = ["--manifest", str(f.manifest_path), "--protocol", str(f.protocol),
                "--gates", str(f.gates), "--diversity-plan", str(f.plan),
                "--output-root", str(f.output), "--continue-from", str(self.old_root),
                "--continuation-amendment", str(self.amendment)]
        if extra_args:
            args.extend(extra_args)
        with ExitStack() as stack:
            stack.enter_context(patch.object(queue, "ROOT", f.repo))
            stack.enter_context(patch.object(queue, "load_benchmark", side_effect=queue.read))
            stack.enter_context(patch.object(queue, "_validate_gates", return_value={
                str(f.gates): queue.sha(f.gates)}))
            stack.enter_context(patch.object(queue.subprocess, "Popen", side_effect=f._child))
            stack.enter_context(redirect_stdout(io.StringIO()))
            return queue.main(args)

    def _assert_rejected_before_launch(self):
        try:
            code = self._run_continuation()
        except (ValueError, RuntimeError, FileNotFoundError, FileExistsError):
            pass
        else:
            self.assertNotEqual(code, 0, "Invalid continuation was accepted")
        self.assertEqual(self.fixture.commands, [], "A child launched before import validation")

    def test_historical_default_recovery_imports_two_and_runs_twenty(self):
        original = self._tree_hashes(self.old_root)
        self.assertEqual(self._run_continuation(), 0)
        self.assertEqual(self._tree_hashes(self.old_root), original)
        self.assertEqual(len(self.fixture.commands), 20)
        launched = {Path(command[command.index("--run-dir") + 1]).name
                    for command in self.fixture.commands}
        self.assertFalse(launched.intersection(IMPORTED_JOBS))
        status = queue.read(self.new_root / "status.json")
        self.assertEqual(status["status"], "complete")
        self.assertEqual(len(status["jobs"]), 22)
        self.assertEqual(sum(job.get("iters", 0) for job in status["jobs"]), 114750)
        self.assertEqual(sum(job["iters"] for job in status["jobs"]
                             if job["name"] in launched), 108000)
        record = queue.read(self.new_root / "continuation.json")
        self.assertEqual(set(record["imports"]), set(IMPORTED_JOBS))
        for job in status["jobs"][:2]:
            imported = record["imports"][job["name"]]
            self.assertEqual(job["command"], imported["original_command"])
            self.assertEqual(job["planned_command"], imported["planned_command"])
            self.assertIn(str(self.old_root / job["name"]), job["command"])
            self.assertIn(str(self.new_root / job["name"]), job["planned_command"])
            self.assertTrue(job["imported_from"])
            self.assertEqual(self._tree_hashes(self.old_root / job["name"]),
                             self._tree_hashes(self.new_root / job["name"]))
        self.assertEqual(queue.read(self.old_root / "status.json")["status"], "halted")

    def test_explicit_wrong_candidate_selection_metric_is_not_defaulted(self):
        path = self.old_root / "frozen_job_candidates.json"
        candidates = queue.read(path)
        candidates[IMPORTED_JOBS[1]]["0.0003"]["config"]["train"]["selection_metric"] = "wss"
        queue.write(path, candidates)
        self._rebind_core()
        self._assert_rejected_before_launch()

    def test_explicit_null_child_selection_metric_is_not_defaulted(self):
        path = self.old_root / IMPORTED_JOBS[1] / "config.json"
        cfg = queue.read(path)
        cfg["train"]["selection_metric"] = None
        queue.write(path, cfg)
        self._assert_rejected_before_launch()

    def test_nonimported_frozen_candidate_change_is_rejected(self):
        path = self.old_root / "frozen_job_candidates.json"
        candidates = queue.read(path)
        candidates["confirm_seed4567_abgatr"]["0.0001"]["config"]["augment"]["n_sensors"] = 2048
        queue.write(path, candidates)
        self._rebind_core()
        self._assert_rejected_before_launch()

    def test_actual_command_change_other_than_output_is_rejected(self):
        path = self.old_root / "status.json"
        status = queue.read(path)
        command = status["jobs"][1]["command"]
        command[command.index("--seed") + 1] = "9999"
        queue.write(path, status)
        self._rebind_core()
        self._assert_rejected_before_launch()

    def test_training_source_change_cannot_be_authorized_by_amendment(self):
        f = self.fixture
        name = "src/train_gen.py"
        before = queue.sha(f.repo / name)
        (f.repo / name).write_text("changed training implementation\n")
        amendment = queue.read(self.amendment)
        amendment["source_changes"][name] = {
            "before": before, "after": queue.sha(f.repo / name)}
        queue.write(self.amendment, amendment)
        self._assert_rejected_before_launch()

    def test_added_source_file_is_rejected(self):
        (self.fixture.repo / "src/new_model.py").write_text("new model\n")
        self._assert_rejected_before_launch()

    def test_deleted_source_file_is_rejected(self):
        (self.fixture.repo / "src/dataset.py").unlink()
        self._assert_rejected_before_launch()

    def test_gate_change_is_rejected(self):
        queue.write(self.fixture.gates, {"fixture": True, "changed": True})
        self._assert_rejected_before_launch()

    def test_nonzero_exit_is_not_imported_even_with_complete_artifacts(self):
        path = self.old_root / "status.json"
        status = queue.read(path)
        status["jobs"][1]["exit_code"] = 7
        queue.write(path, status)
        self._rebind_core()
        self._assert_rejected_before_launch()

    def test_unrelated_failure_is_not_reclassified(self):
        path = self.old_root / "status.json"
        status = queue.read(path)
        status["jobs"][1]["error"] = "RuntimeError: Child checkpoint hash mismatch: last.pt"
        queue.write(path, status)
        self._rebind_core()
        self._assert_rejected_before_launch()

    def test_incomplete_child_is_not_imported(self):
        path = self.old_root / IMPORTED_JOBS[1] / "run_metadata.json"
        metadata = queue.read(path)
        metadata["status"] = "running"
        queue.write(path, metadata)
        self._assert_rejected_before_launch()

    def test_corrupt_checkpoint_is_not_imported(self):
        (self.old_root / IMPORTED_JOBS[1] / "best.pt").write_bytes(b"corrupted")
        self._assert_rejected_before_launch()

    def test_test_predictions_are_not_imported(self):
        (self.old_root / IMPORTED_JOBS[1] / "predictions" / "test").mkdir(parents=True)
        self._assert_rejected_before_launch()

    def test_symlinked_import_file_is_rejected(self):
        path = self.old_root / IMPORTED_JOBS[1] / "best.pt"
        target = self.fixture.root / "external_checkpoint.pt"
        path.rename(target)
        path.symlink_to(target)
        self._assert_rejected_before_launch()

    def test_original_output_directory_cannot_be_reused(self):
        self.fixture.output = self.old_root
        original = self._tree_hashes(self.old_root)
        self._assert_rejected_before_launch()
        self.assertEqual(self._tree_hashes(self.old_root), original)

    def test_nested_output_directory_cannot_modify_original_tree(self):
        self.fixture.output = self.old_root / "continued"
        original = self._tree_hashes(self.old_root)
        self._assert_rejected_before_launch()
        self.assertEqual(self._tree_hashes(self.old_root), original)

    def test_imported_sampling_digest_constrains_new_paired_run(self):
        def mutate(run, job):
            if job["name"] == "screen_control_lr0.001":
                for name in ("result.json", "run_metadata.json"):
                    payload = queue.read(run / name)
                    payload["sampling"]["sha256"] = "a" * 64
                    queue.write(run / name, payload)
        self.fixture.mutation = mutate
        self.assertEqual(self._run_continuation(), 1)
        self.assertEqual(len(self.fixture.commands), 1)
        status = queue.read(self.new_root / "status.json")
        self.assertIn("supervision sequences", status["jobs"][2]["error"])

    def test_import_inventory_detects_added_and_modified_files(self):
        self.assertEqual(self._run_continuation(), 0)
        record = queue.read(self.new_root / "continuation.json")
        queue._verify_imports(self.new_root, record)
        for root in (self.old_root, self.new_root):
            with self.subTest(root=root.name):
                path = root / IMPORTED_JOBS[1] / "unrecorded.txt"
                path.write_text("unexpected artifact\n")
                with self.assertRaises((ValueError, RuntimeError)):
                    queue._verify_imports(self.new_root, record)
                path.unlink()
                checkpoint = root / IMPORTED_JOBS[1] / "last.pt"
                original = checkpoint.read_bytes()
                checkpoint.write_bytes(b"mutated after import")
                with self.assertRaises((ValueError, RuntimeError)):
                    queue._verify_imports(self.new_root, record)
                checkpoint.write_bytes(original)
        queue._verify_imports(self.new_root, record)

    def test_import_verification_binds_original_core_and_amendment(self):
        self.assertEqual(self._run_continuation(), 0)
        record = queue.read(self.new_root / "continuation.json")
        for path in (self.old_root / "status.json", self.amendment):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.assertRaises((ValueError, RuntimeError)):
                    queue._verify_imports(self.new_root, record)
                path.write_bytes(original)

    def test_import_validator_rejects_rewritten_actual_command(self):
        self.assertEqual(self._run_continuation(), 0)
        record = queue.read(self.new_root / "continuation.json")
        job = copy.deepcopy(queue.read(self.new_root / "status.json")["jobs"][1])
        candidates = queue.read(self.new_root / "frozen_job_candidates.json")
        candidate = candidates[job["name"]][str(job["lr"])]
        frozen = queue.read(self.new_root / "frozen_sources.json")
        manifest = queue.read(job["manifest"])
        result, digest = queue._validate_import(
            self.new_root, job, candidate["command"], candidate["config"], manifest, frozen, record)
        self.assertEqual(result["last_iter"], 6750)
        self.assertEqual(digest, job["sampling_sha256"])
        job["command"] = candidate["command"]
        with self.assertRaises((ValueError, RuntimeError)):
            queue._validate_import(
                self.new_root, job, candidate["command"], candidate["config"], manifest, frozen, record)

    def test_completed_continuation_analysis_cost_provenance_and_predictions(self):
        # Reuse the independently exercised rich fixture, including per-parent
        # metrics, prediction/reference arrays and full checkpoint curves.
        rich = analysis_tests.ParentAnalysisTests(
            methodName="test_complete_summary_separates_repetition_units_and_initialization")
        rich.setUp()
        self.addCleanup(rich.doCleanups)
        self.fixture = rich.fixture
        f = self.fixture
        (f.repo / "scripts/analyze_parent_queue.py").write_text("old analyzer\n")
        rich._completed()
        templates = f.root / "synthetic_completed_templates"
        shutil.copytree(f.output, templates)
        old_status = queue.read(f.output / "status.json")
        self._freeze_historical_fixture(old_status)
        original_tree = self._tree_hashes(self.old_root)
        base_child = f._child

        def rich_child(command, **kwargs):
            child = base_child(command, **kwargs)
            run = Path(command[command.index("--run-dir") + 1])
            template = templates / run.name
            for name in ("result.json", "per_case_metrics.json", "last_per_case_metrics.json", "log.csv"):
                if (template / name).is_file():
                    shutil.copy2(template / name, run / name)
            shutil.copytree(template / "predictions", run / "predictions")
            return child

        with patch.object(f, "_child", side_effect=rich_child):
            self.assertEqual(self._run_continuation(), 0)
        self.assertEqual(len(f.commands), 20)
        self.assertEqual(self._tree_hashes(self.old_root), original_tree)

        def summarize():
            with ExitStack() as stack:
                stack.enter_context(patch.object(analysis, "ROOT", f.repo))
                stack.enter_context(patch.object(queue, "load_benchmark", side_effect=queue.read))
                stack.enter_context(patch.object(queue, "_validate_gates", return_value={
                    str(f.gates): queue.sha(f.gates)}))
                return analysis.summarize(self.new_root)

        summary = summarize()
        self.assertEqual(summary["analysis_status"], "complete")
        self.assertEqual(summary["test_evaluations"], 0)
        self.assertEqual(len(summary["jobs"]), 22)
        self.assertEqual(sum(job["execution"] == "imported" for job in summary["jobs"]), 2)
        self.assertEqual(sum(job["execution"] == "new" for job in summary["jobs"]), 20)
        self.assertEqual(summary["cost"]["imported_optimizer_updates"], 6750)
        self.assertEqual(summary["cost"]["new_optimizer_updates"], 108000)
        self.assertEqual(summary["cost"]["imported_child_wall_s"], 2.0)
        self.assertEqual(summary["cost"]["new_child_wall_s"], 20.0)
        self.assertEqual(summary["cost"]["total_child_wall_s"], 22.0)
        self.assertIn("excludes original execution time", summary["cost"]["includes"])

        # The old output directory is accepted only through immutable import
        # provenance. Falsely claiming the new command was executed must fail.
        status_path = self.new_root / "status.json"
        saved_status = status_path.read_bytes()
        status = queue.read(status_path)
        job = status["jobs"][1]
        self.assertIn(str(self.old_root / job["name"]), job["command"])
        job["command"] = job["planned_command"]
        queue.write(status_path, status)
        with self.assertRaisesRegex(ValueError, "Imported command"):
            summarize()
        status_path.write_bytes(saved_status)

        # Ordinary analysis must also refuse a byte change in an imported
        # prediction, even when the original remains intact.
        prediction = self.new_root / IMPORTED_JOBS[1] / "predictions" / "val" / "000000.npz"
        prediction.write_bytes(prediction.read_bytes() + b"tampered prediction")
        with self.assertRaisesRegex(ValueError, "artifact inventory/hash"):
            summarize()
        self.assertEqual(self._tree_hashes(self.old_root), original_tree)


if __name__ == "__main__":
    unittest.main()
