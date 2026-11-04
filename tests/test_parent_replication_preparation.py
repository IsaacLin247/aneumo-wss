"""Parent folds, source lineage and balanced subsets without solution fields."""

from collections import Counter
import copy
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from src import benchmark


PATH = Path(__file__).resolve().parents[1] / "benchmarks/parent_replication_20261010/prepare_replication.py"
SPEC = importlib.util.spec_from_file_location("parent_replication_preparation", PATH)
prepare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare)


def fixture(root):
    data = root / "source_data"
    data.mkdir()
    mapping = root / "parents.csv"
    with mapping.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
        for parent in range(1, 31):
            for variant in range(3):
                case = parent * 10 + variant
                # Target, geometry and boundary arrays deliberately do not exist.
                np.savez(data / f"{case}_m0.001.npz", case=case, m=.001)
                writer.writerow([case, parent, f"Fixture author map: parent {parent}"])
    split = root / "split.json"
    split.write_text(json.dumps({"train": [str(i) for i in range(1, 19)],
                                "val": [str(i) for i in range(19, 25)],
                                "test": [str(i) for i in range(25, 31)]}))
    manifest = benchmark.build_benchmark(data, mapping, split, conditions=["0.001"])
    manifest["data_version"] = {"name": "active_volume_cells_v1", "unchanged_parent_and_case_roles": True}
    path = root / "source.json"
    benchmark.write_benchmark(manifest, path)
    return path


class CompletePreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.source_path = fixture(cls.root)
        cls.source_bytes = cls.source_path.read_bytes()
        cls.source = benchmark.load_benchmark(cls.source_path)
        cls.plan = prepare.prepare(cls.source_path, cls.root / "data", cls.root / "metadata")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_exact_four_complete_folds_preserve_reserved_parents_and_fold_zero(self):
        self.assertTrue(self.plan["complete"])
        self.assertEqual(len(self.plan["folds"]), 4)
        self.assertEqual(self.plan["reserved_final_test_parent_ids"], [str(i) for i in range(25, 31)])
        appearances = Counter()
        source_test = {prepare._identity(row) for row in self.source["rows"] if row["partition"] == "test"}
        for record in self.plan["folds"]:
            fold = benchmark.load_benchmark(record["baseline_manifest"])
            self.assertEqual(len(fold["rows"]), 90)
            self.assertEqual(fold["inventory_sha256"], self.source["inventory_sha256"])
            self.assertEqual(source_test, {prepare._identity(row) for row in fold["rows"] if row["partition"] == "test"})
            counts = {role: Counter(row["parent_id"] for row in fold["rows"] if row["partition"] == role)
                      for role in ("train", "val", "test")}
            self.assertEqual([len(counts[role]) for role in counts], [18, 6, 6])
            self.assertTrue(all(set(count.values()) == {3} for count in counts.values()))
            self.assertFalse(set(counts["train"]) & set(counts["val"]))
            appearances.update(counts["val"].keys())
            self.assertEqual(fold["replication_design"]["source_manifest_sha256"], prepare.sha(self.source_path))
            if record["fold_id"] == 0:
                self.assertEqual({(row["case_id"], row["partition"]) for row in fold["rows"]},
                                 {(row["case_id"], row["partition"]) for row in self.source["rows"]})
        self.assertEqual(appearances, Counter(str(i) for i in range(1, 25)))
        self.assertEqual(self.source_path.read_bytes(), self.source_bytes)

    def test_all_twenty_four_subsets_preserve_lineage_and_explicit_exclusions(self):
        count = 0
        for record in self.plan["folds"]:
            fold = benchmark.load_benchmark(record["baseline_manifest"])
            master_train = {row["case_id"] for row in fold["rows"] if row["partition"] == "train"}
            expected_heldout = {(prepare._identity(row), row["partition"]) for row in fold["rows"] if row["partition"] != "train"}
            wide, narrow = Counter(), Counter()
            for draw in record["diversity_replicates"]:
                for arm, parents in (("wide", 18), ("narrow", 6)):
                    result = draw[arm]
                    subset = benchmark.load_benchmark(result["manifest"])
                    train = [row for row in subset["rows"] if row["partition"] == "train"]
                    self.assertEqual(len(train), 18)
                    self.assertEqual(len({row["parent_id"] for row in train}), parents)
                    self.assertEqual(expected_heldout, {(prepare._identity(row), row["partition"]) for row in subset["rows"] if row["partition"] != "train"})
                    self.assertEqual(set(result["excluded_training_case_ids"]), master_train - set(result["training_case_ids"]))
                    self.assertEqual(result["excluded_training_geometry_count"], 36)
                    self.assertEqual(result["excluded_training_parent_count"], 0 if arm == "wide" else 12)
                    self.assertEqual(result["excluded_validation_cases"], [])
                    self.assertEqual(result["excluded_final_test_cases"], [])
                    self.assertEqual(prepare.sha(result["manifest"]), result["manifest_sha256"])
                    if arm == "wide":
                        wide.update(result["training_case_ids"])
                    else:
                        narrow.update(result["training_parent_ids"])
                    count += 1
            self.assertEqual(wide, Counter(master_train))
            self.assertEqual(narrow, Counter(record["parents"]["train"]))
        self.assertEqual(count, 24)

    def test_plan_scopes_budgets_and_every_metadata_hash_bound(self):
        self.assertEqual(self.plan["pilot_optimization_seed"], 1234)
        self.assertEqual(self.plan["planned_optimizer_updates"], 81000)
        self.assertEqual(self.plan["planned_baseline_runs"], 4)
        self.assertEqual(self.plan["planned_diversity_runs"], 24)
        self.assertIn("Final-checkpoint", self.plan["primary_endpoint"])
        self.assertIn("Total-pipeline", self.plan["diversity_effect_scope"])
        for name in ("selection_uses_field_values", "test_evaluations", "optimizer_updates",
                     "test_field_arrays_loaded", "solution_field_arrays_loaded"):
            self.assertFalse(self.plan[name])
        for relative, digest in self.plan["metadata_artifact_sha256"].items():
            self.assertEqual(prepare.sha(self.root / "metadata" / relative), digest)

    def test_existing_output_cannot_be_reused_or_overwritten(self):
        before = (self.root / "metadata" / "replication_plan.json").read_bytes()
        with self.assertRaises(FileExistsError):
            prepare.prepare(self.source_path, self.root / "data", self.root / "metadata")
        self.assertEqual((self.root / "metadata" / "replication_plan.json").read_bytes(), before)

    def test_fold_assignments_ignore_input_row_order_and_random_global_state(self):
        expected = prepare.fold_assignments(self.source)
        reordered = copy.deepcopy(self.source)
        reordered["rows"].reverse()
        np.random.seed(913)
        state = np.random.get_state()
        self.assertEqual(prepare.fold_assignments(reordered), expected)
        actual = np.random.get_state()
        self.assertEqual(actual[0], state[0])
        np.testing.assert_array_equal(actual[1], state[1])
        self.assertEqual(actual[2:], state[2:])


class FailureAndRelocationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = fixture(self.root)

    def test_explicit_root_relocation_preserves_hashes_and_rejects_changed_data(self):
        original = prepare.load_source(self.path)
        self.path.write_text(json.dumps(original))  # Exercise absolute-row relocation.
        relocated = self.root / "relocated"
        shutil.copytree(self.root / "source_data", relocated)
        shutil.rmtree(self.root / "source_data")
        actual = prepare.load_source(self.path, relocated)
        self.assertEqual(actual["inventory_sha256"], original["inventory_sha256"])
        self.assertEqual([prepare._identity(row) for row in actual["rows"]],
                         [prepare._identity(row) for row in original["rows"]])
        with (relocated / "10_m0.001.npz").open("ab") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(benchmark.BenchmarkError, "changed"):
            prepare.load_source(self.path, relocated)

    def test_relative_data_root_relocation_supported(self):
        raw = json.loads(self.path.read_text())
        root = Path(raw["dataset_root"])
        for row in raw["rows"]:
            value = Path(row["path"])
            row["path"] = str(value.relative_to(root) if value.is_absolute() else value)
        raw["dataset_root"] = "source_data"
        self.path.write_text(json.dumps(raw))
        relocated = self.root / "other"
        shutil.copytree(root, relocated)
        shutil.rmtree(root)
        self.assertEqual(prepare.load_source(self.path, relocated)["dataset_root"], str(relocated))

    def test_duplicate_and_escaping_relocated_rows_fail(self):
        raw = json.loads(self.path.read_text())
        raw["rows"].append(copy.deepcopy(raw["rows"][0]))
        self.path.write_text(json.dumps(raw))
        with self.assertRaisesRegex(benchmark.BenchmarkError, "Duplicate"):
            prepare.load_source(self.path, self.root / "source_data")
        raw["rows"].pop()
        raw["rows"][0]["path"] = "/elsewhere/10_m0.001.npz"
        self.path.write_text(json.dumps(raw))
        with self.assertRaisesRegex(ValueError, "escapes"):
            prepare.load_source(self.path, self.root / "source_data")

    def test_parent_leakage_rejected_before_output_creation(self):
        raw = json.loads(self.path.read_text())
        raw["rows"][0]["partition"] = "val"
        self.path.write_text(json.dumps(raw))
        with self.assertRaises(benchmark.BenchmarkError):
            prepare.prepare(self.path, self.root / "newdata", self.root / "newmeta")
        self.assertFalse((self.root / "newdata").exists())
        self.assertFalse((self.root / "newmeta").exists())

    def test_extra_duplicate_basename_in_source_inventory_fails_before_outputs(self):
        nested = self.root / "source_data" / "duplicate"
        nested.mkdir()
        shutil.copyfile(self.root / "source_data" / "10_m0.001.npz", nested / "10_m0.001.npz")
        with self.assertRaisesRegex(benchmark.BenchmarkError, "complete current NPZ inventory"):
            prepare.prepare(self.path, self.root / "newdata", self.root / "newmeta")
        self.assertFalse((self.root / "newdata").exists())
        self.assertFalse((self.root / "newmeta").exists())

    def test_helper_source_lineage_cannot_be_rebound(self):
        real = prepare.diversity.prepare
        def bad(*args):
            plan = real(*args)
            plan["master_manifest_sha256"] = "0" * 64
            return plan
        with patch.object(prepare.diversity, "prepare", side_effect=bad):
            with self.assertRaisesRegex(ValueError, "invalid source lineage"):
                prepare.prepare(self.path, self.root / "newdata", self.root / "newmeta")
        failure = json.loads((self.root / "newmeta" / "preparation_failure.json").read_text())
        self.assertFalse(failure["complete"])
        self.assertFalse((self.root / "newmeta" / "replication_plan.json").exists())

    def test_incomplete_parent_cohort_and_multiple_conditions_rejected(self):
        source = prepare.load_source(self.path)
        for changed in (dict(source, n_parents=29), dict(source, conditions=["0.001", "0.002"])):
            with self.assertRaises(ValueError):
                prepare.fold_assignments(changed)
        source["rows"] = source["rows"][1:]
        with self.assertRaisesRegex(ValueError, "three variants"):
            prepare.fold_assignments(source)

    def test_outputs_must_be_separate_and_outside_source_inventory(self):
        for data, meta in ((self.root / "source_data" / "new", self.root / "meta"),
                           (self.root / "new", self.root / "new" / "meta")):
            with self.assertRaisesRegex(ValueError, "separate"):
                prepare.prepare(self.path, data, meta)
            self.assertFalse(data.exists())

    def test_helper_cannot_drop_heldout_samples_and_partial_outputs_are_marked(self):
        real = prepare.diversity.prepare
        def bad(*args):
            plan = real(*args)
            manifest = Path(args[2]) / plan["replicates"][0]["wide_manifest"]
            raw = json.loads(manifest.read_text())
            raw["rows"] = [row for row in raw["rows"] if row["partition"] != "test"]
            manifest.write_text(json.dumps(raw))
            plan["replicates"][0]["wide_manifest_sha256"] = prepare.sha(manifest)
            return plan
        with patch.object(prepare.diversity, "prepare", side_effect=bad):
            with self.assertRaises(benchmark.BenchmarkError):
                prepare.prepare(self.path, self.root / "newdata", self.root / "newmeta")
        failure = json.loads((self.root / "newmeta" / "preparation_failure.json").read_text())
        self.assertFalse(failure["complete"])
        self.assertFalse((self.root / "newmeta" / "replication_plan.json").exists())


if __name__ == "__main__":
    unittest.main()
