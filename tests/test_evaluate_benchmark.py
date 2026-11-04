"""A held-out evaluation resumes frozen artifacts, never training or selecting again."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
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
                        "--boundary-features", "--condition", "0.001",
                        "--run-dir", str(self.run)])

    def mutate_json(self, filename, change):
        path = self.run / filename
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value))

    def assert_early_refusal(self, pattern):
        with self.assertRaisesRegex((ValueError, FileExistsError), pattern):
            final_eval.evaluate_run(self.run, "cpu")
        self.assertFalse((self.run / "final_test").exists())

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


if __name__ == "__main__":
    unittest.main()
