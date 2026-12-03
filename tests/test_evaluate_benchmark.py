"""A held-out evaluation resumes frozen artifacts, never training or selecting again."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import evaluate_benchmark as final_eval
from scripts.run_generalization import main as train_main
from scripts.smoke_benchmark import pipe_fixture
from src.benchmark import build_benchmark, write_benchmark


class FinalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        for case in range(1, 4):
            for flow in (0.001, 0.004):
                fixture = pipe_fixture(case, 0.003 + case * 0.0002, seed=case)
                factor = flow / fixture["m"]
                for region in ("interior", "wall", "inlet", "outlet"):
                    fixture[region][:, 4:7] *= factor
                fixture["wall_wss"] *= factor
                fixture["Re"] *= factor
                fixture["m"] = flow
                np.savez_compressed(self.data / f"{case}_m{flow}.npz", **fixture)
        mapping = self.root / "parents.csv"
        with mapping.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
            for case in range(1, 4):
                writer.writerow([case, f"fixture-{case}", "Independent analytic software fixture"])
        split = self.root / "split.json"
        split.write_text(json.dumps({role: [f"fixture-{case}"]
                                     for case, role in enumerate(("train", "val", "test"), 1)}))
        self.manifest_path = self.root / "benchmark.json"
        write_benchmark(build_benchmark(self.data, mapping, split), self.manifest_path)
        self.run = self.root / "run"
        with redirect_stdout(io.StringIO()):
            train_main(["--manifest", str(self.manifest_path), "--device", "cpu",
                        "--iters", "1", "--eval-every", "1", "--n-sensors", "12",
                        "--hidden", "8", "--layers", "1", "--slices", "2",
                        "--boundary-features", "--condition", "0.001", "--report-last",
                        "--run-dir", str(self.run)])

    def mutate_json(self, filename, change):
        path = self.run / filename
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value))

    def assert_early_refusal(self, pattern, **kwargs):
        with patch.object(final_eval, "samples_from_manifest", side_effect=AssertionError("must not load targets")):
            with self.assertRaisesRegex((ValueError, FileExistsError), pattern):
                final_eval.evaluate_run(self.run, "cpu", **kwargs)
        self.assertFalse((self.run / "final_test").exists())

    def mutate_checkpoint(self, filename, change):
        path = self.run / filename
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        change(checkpoint)
        torch.save(checkpoint, path)
        self.mutate_json("run_metadata.json", lambda data: data["checkpoint_sha256"].update(
            {filename: final_eval.sha256_file(path)}))

    def make_protocol(self, checkpoint="last.pt"):
        state = final_eval._verify_state(self.run, torch.device("cpu"), checkpoint)
        self.protocol = self.root / "protocol.json"
        self.ledger = self.root / "test-ledger"
        self.protocol.write_text(json.dumps({
            "schema_version": 1, "experiment_id": "synthetic-comparison",
            "declaration": "Fixed synthetic fixture; no scientific final targets",
            "ledger_path": str(self.ledger), "test_rows_sha256": final_eval._test_rows_hash(state),
            "entries": [{"entry_id": "fixture-a", "arm": "fixture", "run_dir": str(self.run),
                         "checkpoint": checkpoint, "checkpoint_sha256": state["hashes"][checkpoint],
                         "manifest_sha256": state["manifest_sha256"],
                         "training_artifact_sha256": state["hashes"],
                         "source_amendment_sha256": None}]}))
        return self.protocol

    def test_saved_best_tested_once_without_touching_training_artifacts(self):
        original = {path.name: path.read_bytes() for path in self.run.iterdir() if path.is_file()}
        real_samples = final_eval.samples_from_manifest
        with patch.object(final_eval, "samples_from_manifest", wraps=real_samples) as loader, \
                patch.object(final_eval, "evaluate", wraps=final_eval.evaluate) as evaluator, \
                patch.object(final_eval.Normalizer, "fit", side_effect=AssertionError("must not refit")):
            result = final_eval.evaluate_run(self.run, "cpu")
        self.assertEqual(loader.call_count, 1)
        self.assertEqual(loader.call_args.args[1], "test")
        self.assertEqual(evaluator.call_count, 1)
        self.assertEqual(result["test"]["n_samples"], 1)
        self.assertEqual(result["test"]["n_groups"], 1)
        output = self.run / "final_test"
        provenance = json.loads((output / "provenance.json").read_text())
        self.assertEqual(provenance["status"], "complete")
        self.assertEqual(provenance["test_evaluations"], 1)
        self.assertEqual(provenance["selected_condition"], "0.001")
        self.assertEqual(provenance["checkpoint_sha256"], final_eval.sha256_file(self.run / "best.pt"))
        rows = json.loads((output / "loaded_test_samples.json").read_text())
        self.assertEqual([(r["case_id"], r["condition"]) for r in rows], [("3", "0.001")])
        cases = json.loads((output / "per_case_metrics.json").read_text())
        with np.load(output / cases[0]["prediction_file"], allow_pickle=False) as saved:
            metric = np.linalg.norm(saved["velocity"] - saved["true_velocity"]) / np.linalg.norm(saved["true_velocity"])
        self.assertAlmostEqual(cases[0]["vel"], float(metric), places=6)
        for filename, payload in original.items():
            self.assertEqual((self.run / filename).read_bytes(), payload, filename)
        with self.assertRaisesRegex(FileExistsError, "already attempted"):
            final_eval.evaluate_run(self.run, "cpu")

    def test_previously_tested_training_is_rejected(self):
        self.mutate_json("run_metadata.json", lambda x: x.update(test_evaluations=1))
        self.assert_early_refusal("already evaluated")

    def test_prior_last_checkpoint_test_metrics_are_rejected_for_either_checkpoint(self):
        self.mutate_json("result.json", lambda data: data["last"].update(test={"vel": 0.2}))
        for checkpoint in ("best.pt", "last.pt"):
            with self.subTest(checkpoint=checkpoint):
                self.assert_early_refusal("already evaluated", checkpoint=checkpoint)

    def test_incomplete_training_is_rejected(self):
        self.mutate_json("run_metadata.json", lambda x: x.update(status="running"))
        self.assert_early_refusal("Training must be complete")

    def test_changed_manifest_bytes_are_rejected(self):
        self.manifest_path.write_text(self.manifest_path.read_text() + "\n")
        self.assert_early_refusal("manifest hash")

    def test_changed_sample_even_in_training_partition_is_rejected(self):
        path = self.data / "1_m0.001.npz"
        with np.load(path, allow_pickle=False) as source:
            values = {key: source[key] for key in source.files}
        values["interior"][0, 4] += 0.1
        np.savez_compressed(path, **values)
        self.assert_early_refusal("content/size changed")

    def test_missing_loaded_samples_snapshot_is_rejected(self):
        (self.run / "loaded_samples.json").unlink()
        self.assert_early_refusal("missing: loaded_samples")

    def test_loaded_rows_must_match_the_frozen_condition(self):
        self.mutate_json("loaded_samples.json", lambda x: x.pop())
        self.assert_early_refusal("sample snapshot")

    def test_checkpoint_configuration_cannot_be_rewritten(self):
        self.mutate_json("config.json", lambda x: x["train"].update(lr=0.123))
        self.assert_early_refusal("Checkpoint configuration")

    def test_checkpoint_iteration_must_match_selection_records(self):
        self.mutate_json("result.json", lambda x: x.update(iter=999))
        self.assert_early_refusal("iteration mismatch")

    def test_modified_checkpoint_weights_are_rejected(self):
        path = self.run / "best.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        value = next(value for value in checkpoint["model"].values() if value.is_floating_point())
        value.reshape(-1)[0] += 0.5
        torch.save(checkpoint, path)
        self.assert_early_refusal("checkpoint checksum")

    def test_changed_evaluation_code_provenance_is_rejected(self):
        self.mutate_json("run_metadata.json", lambda x: x["source_sha256"].update({"dataset.py": "0" * 64}))
        self.assert_early_refusal("Evaluation code differs")

    def test_failed_final_pass_remains_reserved(self):
        with patch.object(final_eval, "evaluate", side_effect=FloatingPointError("synthetic evaluation failure")):
            with self.assertRaisesRegex(FloatingPointError, "synthetic"):
                final_eval.evaluate_run(self.run, "cpu")
        provenance = json.loads((self.run / "final_test" / "provenance.json").read_text())
        self.assertEqual(provenance["status"], "failed")
        self.assertEqual(provenance["test_evaluations"], 1)
        with self.assertRaisesRegex(FileExistsError, "already attempted"):
            final_eval.evaluate_run(self.run, "cpu")

    def test_last_checkpoint_is_evaluated_at_fixed_endpoint(self):
        result = final_eval.evaluate_run(self.run, "cpu", checkpoint="last.pt")
        self.assertEqual(result["checkpoint"], "last.pt")
        self.assertEqual(result["checkpoint_policy"], "fixed_optimizer_endpoint")
        self.assertEqual(result["selected_iteration"], 1)
        self.assertEqual(result["checkpoint_sha256"], final_eval.sha256_file(self.run / "last.pt"))

    def test_last_requires_reported_endpoint(self):
        self.mutate_json("run_metadata.json", lambda data: data.update(report_last=False))
        self.assert_early_refusal("report_last evidence", checkpoint="last.pt")

    def test_last_result_iteration_is_checked(self):
        self.mutate_json("result.json", lambda data: data["last"].update(iter=0))
        self.assert_early_refusal("Last-checkpoint result iteration", checkpoint="last.pt")

    def test_last_checkpoint_iteration_is_checked_even_with_recorded_hash(self):
        self.mutate_checkpoint("last.pt", lambda data: data.update(it=0))
        self.assert_early_refusal("Last checkpoint/result/metadata iteration", checkpoint="last.pt")

    def test_last_normalizer_must_equal_best_without_refitting(self):
        self.mutate_checkpoint("last.pt", lambda data: data["norm"].update(v_sd=123.0))
        self.assert_early_refusal("normalization differs", checkpoint="last.pt")

    def test_last_configuration_is_checked_even_with_recorded_hash(self):
        self.mutate_checkpoint("last.pt", lambda data: data["cfg"]["train"].update(lr=0.99))
        self.assert_early_refusal("Last checkpoint configuration", checkpoint="last.pt")

    def test_last_recorded_validation_score_is_checked(self):
        self.mutate_json("result.json", lambda data: data["last"]["val"]["group_macro"].update(vel=999.0))
        self.assert_early_refusal("Last checkpoint/result validation score", checkpoint="last.pt")

    def test_all_source_modules_and_evaluator_are_bound(self):
        metadata = json.loads((self.run / "run_metadata.json").read_text())
        for name in ("src/abgatr_anchors.py", "src/abgatr_pooling.py", "src/cpu_attention.py",
                     "scripts/evaluate_benchmark.py", "scripts/run_generalization.py"):
            self.assertIn(name, metadata["evaluation_source_sha256"])
        real_hashes = final_eval.evaluation_source_hashes()
        for name in ("src/abgatr_anchors.py", "src/abgatr_pooling.py"):
            with self.subTest(name=name), patch.object(final_eval, "evaluation_source_hashes",
                                                       return_value=dict(real_hashes, **{name: "0" * 64})):
                self.assert_early_refusal("Evaluation code differs")

    def test_added_module_after_training_requires_explicit_source_amendment(self):
        current = final_eval.evaluation_source_hashes()
        with patch.object(final_eval, "evaluation_source_hashes",
                          return_value=dict(current, **{"src/new_dependency.py": "a" * 64})):
            self.assert_early_refusal("src/new_dependency.py")

    def test_freeze_never_loads_test_arrays_and_protocol_executes_once(self):
        self.make_protocol()
        with patch.object(final_eval, "samples_from_manifest", side_effect=AssertionError("no target loading")):
            frozen = final_eval.freeze_protocol(self.protocol)
        self.assertEqual(frozen["entries"], 1)
        self.assertFalse((self.run / "final_test").exists())
        final_eval.evaluate_run(self.run, checkpoint="last.pt", protocol=self.protocol, entry_id="fixture-a")
        status = json.loads((self.ledger / "attempts/fixture-a/status.json").read_text())
        self.assertEqual(status["status"], "complete")
        # A user deleting the local output cannot erase the experiment attempt.
        shutil.rmtree(self.run / "final_test")
        self.assert_early_refusal("Experiment entry already attempted", checkpoint="last.pt",
                                  protocol=self.protocol, entry_id="fixture-a")

    def test_unfrozen_protocol_is_rejected_before_target_loading(self):
        self.make_protocol()
        self.assert_early_refusal("Freeze the experiment protocol", checkpoint="last.pt",
                                  protocol=self.protocol, entry_id="fixture-a")

    def test_duplicate_checkpoint_cannot_be_allowlisted_as_another_run(self):
        self.make_protocol()
        declaration = json.loads(self.protocol.read_text())
        copied = self.root / "copied-run"
        shutil.copytree(self.run, copied)
        declaration["entries"].append(dict(declaration["entries"][0],
                                            entry_id="duplicate", run_dir=str(copied)))
        self.protocol.write_text(json.dumps(declaration))
        with self.assertRaisesRegex(ValueError, "Duplicate or invalid protocol checkpoint hash"):
            final_eval.freeze_protocol(self.protocol)
        self.assertFalse(self.ledger.exists())

    def test_wrong_manifest_or_cohort_hash_rejected_when_freezing(self):
        self.make_protocol()
        declaration = json.loads(self.protocol.read_text())
        original = self.protocol.read_text()
        declaration["entries"][0]["manifest_sha256"] = "0" * 64
        self.protocol.write_text(json.dumps(declaration))
        with self.assertRaisesRegex(ValueError, "Manifest differs"):
            final_eval.freeze_protocol(self.protocol)
        declaration = json.loads(original)
        declaration["test_rows_sha256"] = "0" * 64
        self.protocol.write_text(json.dumps(declaration))
        with self.assertRaisesRegex(ValueError, "Test cohort differs"):
            final_eval.freeze_protocol(self.protocol)
        self.assertFalse(self.ledger.exists())

    def test_changed_protocol_and_unlisted_entry_are_rejected(self):
        self.make_protocol()
        final_eval.freeze_protocol(self.protocol)
        self.assert_early_refusal("Entry is not allowlisted", checkpoint="last.pt",
                                  protocol=self.protocol, entry_id="unlisted")
        original = self.protocol.read_text()
        self.protocol.write_text(original + "\n")
        self.assert_early_refusal("changed after freezing", checkpoint="last.pt",
                                  protocol=self.protocol, entry_id="fixture-a")

    def test_copied_run_is_not_an_allowlisted_run(self):
        self.make_protocol()
        final_eval.freeze_protocol(self.protocol)
        copied = self.root / "copied-run"
        shutil.copytree(self.run, copied)
        with patch.object(final_eval, "samples_from_manifest", side_effect=AssertionError("no targets")):
            with self.assertRaisesRegex(ValueError, "copied runs"):
                final_eval.evaluate_run(copied, checkpoint="last.pt", protocol=self.protocol, entry_id="fixture-a")
        self.assertFalse((copied / "final_test").exists())

    def test_wrong_allowlisted_checkpoint_is_rejected(self):
        self.make_protocol()
        final_eval.freeze_protocol(self.protocol)
        self.assert_early_refusal("Checkpoint selection is not allowlisted",
                                  protocol=self.protocol, entry_id="fixture-a")

    def test_target_loading_failure_is_reserved_in_both_locations(self):
        self.make_protocol()
        final_eval.freeze_protocol(self.protocol)
        with patch.object(final_eval, "samples_from_manifest", side_effect=RuntimeError("synthetic loader failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic loader"):
                final_eval.evaluate_run(self.run, checkpoint="last.pt", protocol=self.protocol, entry_id="fixture-a")
        status = json.loads((self.ledger / "attempts/fixture-a/status.json").read_text())
        self.assertEqual(status["status"], "failed")
        provenance = json.loads((self.run / "final_test/provenance.json").read_text())
        self.assertEqual(provenance["status"], "failed")
        self.assertEqual(provenance["test_evaluations"], 0)

    def test_source_amendment_binds_exact_changes_metadata_and_validation_evidence(self):
        old_digest = "0" * 64
        self.mutate_json("run_metadata.json", lambda data: (
            data["source_sha256"].update({"abgatr_pooling.py": old_digest}),
            data["evaluation_source_sha256"].update({"src/abgatr_pooling.py": old_digest})))
        self.assert_early_refusal("Evaluation code differs")
        evidence = self.root / "synthetic-validation.json"
        evidence.write_text(json.dumps({"fixture": "explicit amendment plumbing check"}))
        amendment = self.root / "amendment.json"
        amendment.write_text(json.dumps({
            "schema_version": 1, "reason": "Synthetic historical hash mismatch; exercise explicit evidence binding",
            "run_metadata_sha256": final_eval.sha256_file(self.run / "run_metadata.json"),
            "changes": {"src/abgatr_pooling.py": {
                "recorded_sha256": old_digest,
                "current_sha256": final_eval.evaluation_source_hashes()["src/abgatr_pooling.py"]}},
            "validation_evidence": [{"path": str(evidence), "sha256": final_eval.sha256_file(evidence)}]}))
        state = final_eval._verify_state(self.run, torch.device("cpu"), source_amendment=amendment)
        self.assertEqual(state["source_amendment_sha256"], final_eval.sha256_file(amendment))
        evidence.write_text("changed")
        self.assert_early_refusal("validation evidence is missing or changed", source_amendment=amendment)


if __name__ == "__main__":
    unittest.main()
