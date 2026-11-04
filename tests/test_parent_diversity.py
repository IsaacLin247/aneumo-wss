import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.prepare_parent_diversity import prepare
from src.benchmark import build_benchmark, load_benchmark, write_benchmark


class ParentDiversityTests(unittest.TestCase):
    def fixture(self, root):
        data = root / "master_data"
        data.mkdir()
        mapping = root / "parents.csv"
        with mapping.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
            for parent in range(1, 31):
                for variant in range(3):
                    case = parent * 10 + variant
                    # Deliberately no field arrays: selection uses identities only.
                    np.savez(data / f"{case}_m0.001.npz", case=case, m=0.001)
                    writer.writerow([case, parent, "Synthetic ancestry fixture"])
        split = root / "split.json"
        split.write_text(json.dumps({"train": [str(p) for p in range(1, 19)],
                                     "val": [str(p) for p in range(19, 25)],
                                     "test": [str(p) for p in range(25, 31)]}))
        path = root / "master.json"
        write_benchmark(build_benchmark(data, mapping, split, conditions=["0.001"]), path)
        return path

    def test_equal_counts_disjoint_training_subsets_and_identical_heldout_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            master_path = self.fixture(root)
            master = load_benchmark(master_path)
            plan = prepare(master_path, root / "subsets", root / "meta")
            heldout = {(r["case_id"], r["partition"], r["sha256"]) for r in master["rows"]
                       if r["partition"] != "train"}
            all_narrow_parents, all_wide_cases = [], []
            for rep in plan["replicates"]:
                all_narrow_parents.extend(rep["narrow_parents"])
                all_wide_cases.extend(rep["wide_train_cases"])
                for arm, expected_parents in (("wide", 18), ("narrow", 6)):
                    m = load_benchmark(root / "meta" / rep[f"{arm}_manifest"])
                    train = [r for r in m["rows"] if r["partition"] == "train"]
                    self.assertEqual(len(train), 18)
                    self.assertEqual(len({r["parent_id"] for r in train}), expected_parents)
                    self.assertEqual(heldout, {(r["case_id"], r["partition"], r["sha256"])
                                              for r in m["rows"] if r["partition"] != "train"})
            self.assertEqual(len(set(all_narrow_parents)), 18)
            self.assertEqual(len(set(all_wide_cases)), 54)
            self.assertFalse(plan["selection_uses_field_values"])
            with self.assertRaises(FileExistsError):
                prepare(master_path, root / "subsets", root / "meta")

    def test_frozen_selection_reproducible_without_reading_solution_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = self.fixture(root)
            first = prepare(path, root / "first", root / "first_meta")
            second = prepare(path, root / "second", root / "second_meta")
            for a, b in zip(first["replicates"], second["replicates"]):
                for key in ("narrow_parents", "wide_train_cases", "narrow_train_cases"):
                    self.assertEqual(a[key], b[key])


if __name__ == "__main__":
    unittest.main()
