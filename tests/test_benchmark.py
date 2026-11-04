"""Small synthetic files exercise benchmark failures before any model is loaded."""
import copy
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.benchmark import (BenchmarkError, build_benchmark, inventory_dataset,
                           load_benchmark, validate_benchmark, write_benchmark)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base / "samples"
        self.root.mkdir()
        for case in range(1, 7):
            for flow in (0.001, 0.004):
                self.sample(case, flow)
        self.mapping = self.base / "parents.csv"
        self.write_mapping()
        self.split = self.base / "split.json"
        self.split.write_text(json.dumps({"train": ["p1"], "val": ["p2"], "test": ["p3"]}))

    def sample(self, case, flow, path=None, embedded_case=None):
        path = path or self.root / f"{case}_m{flow}.npz"
        np.savez(path, case=case if embedded_case is None else embedded_case,
                 m=flow, value=np.array([case, flow]))
        return path

    def write_mapping(self, mode="parent_exclusive", cases=range(1, 7), evidence=True):
        authoritative = mode == "parent_exclusive"
        columns = ["case_id", "parent_id" if authoritative else "group_id",
                   "ancestry_evidence" if authoritative else "group_evidence"]
        with self.mapping.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for case in cases:
                writer.writerow([case, f"p{(case + 1) // 2}", "Synthetic test provenance" if evidence else ""])

    def build(self, **kwargs):
        return build_benchmark(self.root, self.mapping, self.split, **kwargs)

    def test_round_trip_preserves_all_conditions_and_resolves_paths(self):
        manifest = self.build()
        path = write_benchmark(manifest, self.base / "benchmark.json")
        loaded = load_benchmark(path)
        self.assertEqual(len(loaded["rows"]), 12)
        self.assertEqual(loaded["n_parents"], 3)
        self.assertEqual(loaded["conditions"], ["0.001", "0.004"])
        self.assertTrue(all(Path(row["path"]).is_absolute() for row in loaded["rows"]))
        self.assertEqual({row["partition"] for row in loaded["rows"] if row["case_id"] == "1"}, {"train"})

    def test_relative_root_resolves_from_manifest_location(self):
        manifest = self.build()
        manifest["dataset_root"] = "samples"
        path = write_benchmark(manifest, self.base / "relative.json")
        self.assertEqual(load_benchmark(path)["dataset_root"], str(self.root))

    def test_refuses_overwrite(self):
        path = self.base / "benchmark.json"
        write_benchmark(self.build(), path)
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_benchmark(self.build(), path)
        self.assertEqual(before, path.read_bytes())

    def test_parent_mode_rejects_missing_ancestry(self):
        self.write_mapping(cases=range(1, 6))
        with self.assertRaisesRegex(BenchmarkError, "Missing ancestry"):
            self.build()

    def test_parent_mode_requires_evidence(self):
        self.write_mapping(evidence=False)
        with self.assertRaisesRegex(BenchmarkError, "ancestry_evidence"):
            self.build()

    def test_duplicate_mapping_rejected(self):
        with self.mapping.open("a") as stream:
            stream.write("1,p1,Synthetic test provenance\n")
        with self.assertRaisesRegex(BenchmarkError, "Duplicate case_id"):
            self.build()

    def test_missing_condition_rejected(self):
        (self.root / "1_m0.004.npz").unlink()
        with self.assertRaisesRegex(BenchmarkError, "Incomplete condition"):
            self.build()

    def test_condition_subset_cannot_hide_existing_flows(self):
        with self.assertRaisesRegex(BenchmarkError, "unexpected"):
            self.build(conditions=["0.001"])

    def test_duplicate_sample_metadata_rejected(self):
        other = self.root / "alias"
        other.mkdir()
        self.sample(1, 0.001, other / "1_m0.001.npz")
        with self.assertRaisesRegex(BenchmarkError, "Duplicate sample"):
            self.build()

    def test_filename_checked_against_embedded_identity(self):
        self.sample(1, 0.001, embedded_case=2)
        with self.assertRaisesRegex(BenchmarkError, "embedded case mismatch"):
            self.build()

    def test_sample_outside_root_rejected(self):
        outside = self.sample(7, 0.001, self.base / "7_m0.001.npz")
        os.symlink(outside, self.root / "7_m0.001.npz")
        with self.assertRaisesRegex(BenchmarkError, "escapes"):
            self.build()

    def test_split_rejects_group_overlap(self):
        self.split.write_text(json.dumps({"train": ["p1"], "val": ["p2"], "test": ["p1", "p3"]}))
        with self.assertRaisesRegex(BenchmarkError, "overlapping group"):
            self.build()

    def test_two_groups_cannot_fake_three_way_split(self):
        self.split.write_text(json.dumps({"train": ["p1"], "val": [], "test": ["p2", "p3"]}))
        with self.assertRaisesRegex(BenchmarkError, "val must contain"):
            self.build()

    def test_changed_row_partition_rejected_before_training(self):
        manifest = self.build()
        manifest["rows"][0]["partition"] = "test"
        with self.assertRaisesRegex(BenchmarkError, "split assignment"):
            validate_benchmark(manifest)

    def test_changed_bytes_rejected(self):
        manifest = self.build()
        np.savez(self.root / "1_m0.001.npz", case=1, m=0.001, value=np.arange(20))
        with self.assertRaisesRegex(BenchmarkError, "content/size changed"):
            validate_benchmark(manifest)

    def test_deleted_file_rejected(self):
        manifest = self.build()
        (self.root / "1_m0.001.npz").unlink()
        with self.assertRaisesRegex(BenchmarkError, "Missing file"):
            validate_benchmark(manifest)

    def test_added_file_rejected(self):
        manifest = self.build()
        self.sample(7, 0.001)
        with self.assertRaisesRegex(BenchmarkError, "complete current NPZ inventory"):
            validate_benchmark(manifest)

    def test_added_alias_cannot_hide_from_inventory_check(self):
        manifest = self.build()
        alias = self.root / "alias"
        alias.mkdir()
        os.symlink(self.root / "1_m0.001.npz", alias / "1_m0.001.npz")
        with self.assertRaisesRegex(BenchmarkError, "complete current NPZ inventory"):
            validate_benchmark(manifest)

    def test_duplicate_manifest_rows_rejected(self):
        manifest = self.build()
        manifest["rows"].append(copy.deepcopy(manifest["rows"][0]))
        with self.assertRaisesRegex(BenchmarkError, "Duplicate sample"):
            validate_benchmark(manifest)

    def test_cluster_diagnostic_cannot_be_labeled_parent_exclusive(self):
        self.write_mapping(mode="geometry_cluster_diagnostic")
        manifest = self.build(mode="geometry_cluster_diagnostic")
        self.assertIsNone(manifest["n_parents"])
        self.assertFalse(manifest["ready_for_parent_exclusive"])
        self.assertTrue(all(row["parent_id"] is None and row["ancestry_status"] == "unknown"
                            for row in manifest["rows"]))
        manifest["mode"] = "parent_exclusive"
        with self.assertRaisesRegex(BenchmarkError, "requires supplied parent ancestry"):
            validate_benchmark(manifest)

    def test_inventory_cannot_be_loaded_as_trainable_benchmark(self):
        manifest = inventory_dataset(self.root)
        self.assertEqual(manifest["ancestry_status"], "unknown")
        self.assertIsNone(manifest["n_parents"])
        path = write_benchmark(manifest, self.base / "inventory.json")
        with self.assertRaisesRegex(BenchmarkError, "not an inventory"):
            load_benchmark(path)


if __name__ == "__main__":
    unittest.main()
