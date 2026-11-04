"""The legacy two-cohort pilot never masquerades as a three-way parent test."""
from contextlib import redirect_stdout, redirect_stderr
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import run_cluster_pilot as pilot
from scripts.smoke_benchmark import pipe_fixture
from src.benchmark import BenchmarkError, validate_benchmark


class ClusterPilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        for case in range(1, 41):
            for condition in pilot.CONDITIONS:
                fixture = pipe_fixture(case, 0.003 + case * 0.00001, seed=case)
                factor = float(condition) / fixture["m"]
                for region in ("interior", "wall", "inlet", "outlet"):
                    fixture[region][:, 4:7] *= factor
                fixture["wall_wss"] *= factor
                fixture["Re"] *= factor
                fixture["m"] = float(condition)
                if case == 13:
                    fixture["interior"] = np.tile(fixture["interior"], (2, 1))
                if case == 40:
                    fixture["wall"] = np.tile(fixture["wall"], (2, 1))
                    fixture["wall_wss"] = np.tile(fixture["wall_wss"], 2)
                np.savez_compressed(self.data / f"{case}_m{condition}.npz", **fixture)
        self.split = self.root / "historical_split.json"
        self.split.write_text(json.dumps({"train_cases": [str(i) for i in range(1, 17)],
                                          "test_cases": [str(i) for i in range(17, 41)],
                                          "conds": pilot.CONDITIONS,
                                          "note": "Legacy 0.08 threshold, deliberately not certified here"}))

    def args(self, model="transolver"):
        return ["--dataset-root", str(self.data), "--cluster-split", str(self.split),
                "--condition", "0.001", "--model", model, "--device", "cpu",
                "--iters", "1", "--eval-every", "1", "--n-sensors", "8",
                "--hidden", "8", "--layers", "1", "--slices", "2"]

    def test_manifest_has_unknown_ancestry_two_groups_and_no_test(self):
        manifest = pilot.build_pilot_manifest(self.data, self.split)
        self.assertEqual(len(manifest["rows"]), 120)
        self.assertEqual({r["partition"] for r in manifest["rows"]}, {"train", "val"})
        self.assertEqual(len({r["group_id"] for r in manifest["rows"]}), 2)
        self.assertTrue(all(r["parent_id"] is None and r["ancestry_status"] == "unknown"
                            for r in manifest["rows"]))
        self.assertFalse(manifest["ready_for_parent_exclusive"])
        self.assertFalse(manifest["legacy_threshold_note_verified"])
        self.assertEqual(manifest["n_test_samples"], 0)
        for case in range(1, 41):
            self.assertEqual(len({r["partition"] for r in manifest["rows"]
                                  if r["case_id"] == str(case)}), 1)
        with self.assertRaisesRegex(BenchmarkError, "not an inventory/legacy split"):
            validate_benchmark(manifest)
        cohorts, selected = pilot.load_pilot_samples(manifest)
        self.assertEqual((len(cohorts["train"]), len(cohorts["val"])), (16, 24))
        self.assertEqual({row["condition"] for row in selected}, {"0.001"})

    def test_frozen_inventory_detects_changed_bytes(self):
        manifest = pilot.build_pilot_manifest(self.data, self.split)
        path = self.data / "1_m0.004.npz"
        with np.load(path, allow_pickle=False) as archive:
            fields = {key: archive[key] for key in archive.files}
        fields["interior"][0, 4] += 1
        np.savez_compressed(path, **fields)
        with self.assertRaisesRegex(ValueError, "differs from the current"):
            pilot.load_pilot_samples(manifest)

    def test_authoritative_ancestry_preserves_two_parent_development_scope(self):
        mapping = self.root / "parents.csv"
        with mapping.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
            for case in range(1, 41):
                writer.writerow([case, "1" if case <= 16 else "2", "test fixture provenance"])
        manifest = pilot.build_pilot_manifest(self.data, self.split, parent_map=mapping)
        self.assertEqual(manifest["n_parents"], 2)
        self.assertFalse(manifest["ready_for_parent_exclusive"])
        self.assertEqual(manifest["n_test_samples"], 0)
        cohorts, _ = pilot.load_pilot_samples(manifest)
        self.assertEqual({s["parent_id"] for s in cohorts["train"]}, {"1"})
        self.assertEqual({s["parent_id"] for s in cohorts["val"]}, {"2"})
        mapping.write_text(mapping.read_text().replace("test fixture provenance", "changed provenance"))
        with self.assertRaisesRegex(ValueError, "differs from the current"):
            pilot.validate_pilot_manifest(manifest)

    def test_full_context_preflight_uses_full_input_and_sampled_loss(self):
        with redirect_stdout(io.StringIO()):
            result = pilot.main(self.args() + ["--preflight", "--input-context", "full",
                                "--centroid-mode", "fixed", "--cache-geometry"])
        self.assertEqual(result["backward_interior_nodes"], 96)
        self.assertEqual(result["supervised_interior_nodes"], 8)
        self.assertEqual(result["backward_nodes"], 96 + 36)

    def test_missing_flow_cannot_be_silently_skipped(self):
        (self.data / "12_m0.0035.npz").unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete condition"):
            pilot.build_pilot_manifest(self.data, self.split)

    def test_missing_whole_case_is_rejected(self):
        for path in self.data.glob("40_m*.npz"):
            path.unlink()
        with self.assertRaisesRegex(ValueError, "exactly every historical case"):
            pilot.build_pilot_manifest(self.data, self.split)

    def test_bad_mapping_and_unknown_split_fields_are_rejected(self):
        split = json.loads(self.split.read_text())
        split["train_cases"][0], split["test_cases"][0] = "17", "1"
        self.split.write_text(json.dumps(split))
        with self.assertRaisesRegex(ValueError, "requires historical cases"):
            pilot.build_pilot_manifest(self.data, self.split)
        split["parent_id"] = "invented"
        self.split.write_text(json.dumps(split))
        with self.assertRaisesRegex(ValueError, "optional note only"):
            pilot.build_pilot_manifest(self.data, self.split)

    def test_real_cpu_training_and_retrieval_write_validation_only(self):
        for model in ("transolver", "retrieval"):
            run = self.root / model
            with redirect_stdout(io.StringIO()):
                result = pilot.main(self.args(model) + ["--run-dir", str(run)])
            self.assertFalse(result["independent_test"])
            self.assertEqual(result["test_evaluations"], 0)
            self.assertEqual(result["val"]["n_samples"], 24)
            saved = json.loads((run / "result.json").read_text())
            self.assertNotIn("test", saved)
            self.assertFalse((run / "predictions" / "test").exists())
            self.assertFalse((run / "loaded_manifest.json").exists())
            self.assertTrue((run / "pilot_manifest.json").is_file())
            if model == "transolver":
                self.assertEqual(saved["train"]["n_samples"], 16)
                self.assertTrue((run / "best.pt").is_file())
            with self.assertRaises(FileExistsError):
                pilot.main(self.args(model) + ["--run-dir", str(run)])

    def test_preflight_uses_largest_full_clouds_and_no_output_directory(self):
        run = self.root / "preflight"
        with redirect_stdout(io.StringIO()):
            result = pilot.main(self.args() + ["--preflight", "--run-dir", str(run)])
        self.assertFalse(run.exists())
        self.assertEqual([r["sample"] for r in result["checked_forward"]],
                         ["13_m0.001", "40_m0.001"])
        self.assertEqual(result["backward_interior_nodes"], 8)
        self.assertEqual(result["backward_nodes"], 8 + 36)
        self.assertTrue(result["preflight_passed"])

    def test_final_test_flag_does_not_exist(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pilot.parser().parse_args(self.args() + ["--evaluate-test"])


if __name__ == "__main__":
    unittest.main()
