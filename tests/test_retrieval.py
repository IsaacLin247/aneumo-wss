"""A reference search cannot use held-out labels or the wrong flow condition."""
import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from scripts.run_retrieval import RetrievalBaseline, main
from src.benchmark import build_benchmark, write_benchmark


def sample(case, radius=1., flow=0.001, partition="train"):
    wall = np.zeros((6, 7), dtype=np.float64)
    wall[:, :3] = radius * np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                                   [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    interior = np.zeros((3, 7), dtype=np.float64)
    interior[:, :3] = radius * np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.2, 0]])
    interior[:, 4:7] = np.array([[case, 1., 0.], [case, 2., 0.], [case, 3., 0.]])
    inlet, outlet = interior.copy(), interior.copy()
    return {"name": f"{case}_m{flow}", "case": case, "m": flow, "Re": 100.,
            "interior": interior, "wall": wall, "inlet": inlet, "outlet": outlet,
            "wall_wss": np.arange(6, dtype=float) + 1.,
            "partition": partition, "parent_id": f"p{case}", "group_id": f"p{case}"}


class RetrievalTests(unittest.TestCase):
    def test_heldout_target_permutation_cannot_change_reference_or_prediction(self):
        baseline = RetrievalBaseline([sample(1), sample(2, radius=2.)])
        query = sample(3, radius=1.1, partition="val")
        predicted, reference = baseline.predict(query)
        changed = copy.deepcopy(query)
        changed["interior"][:, 3:] = changed["interior"][::-1, 3:] * -100.
        changed["wall"][:, 3:] += 1000.
        changed["wall_wss"] *= 1000.
        changed["outlet"][:, 3:] += 1000.
        other, other_reference = baseline.predict(changed)
        self.assertEqual(reference, other_reference)
        self.assertEqual(reference["reference_case"], 1)
        np.testing.assert_array_equal(predicted, other)

    def test_same_condition_reference_wins_even_if_other_flow_geometry_is_identical(self):
        baseline = RetrievalBaseline([sample(1, radius=1., flow=0.004), sample(2, radius=2.)])
        _, reference = baseline.predict(sample(3, radius=1., partition="val"))
        self.assertEqual(reference["reference_case"], 2)

    def test_missing_exact_condition_fails(self):
        baseline = RetrievalBaseline([sample(1)])
        with self.assertRaisesRegex(ValueError, "exact mass-flow"):
            baseline.predict(sample(2, flow=0.0035, partition="val"))

    def test_translating_query_does_not_change_retrieval_or_vector_transfer(self):
        baseline = RetrievalBaseline([sample(1)])
        query = sample(2, partition="val")
        before, ref_before = baseline.predict(query)
        for region in ("wall", "interior", "inlet", "outlet"):
            query[region][:, :3] += np.array([4., -2., 7.])
        after, ref_after = baseline.predict(query)
        self.assertEqual(ref_before, ref_after)
        np.testing.assert_array_equal(before, after)

    def test_reference_library_rejects_validation_samples(self):
        with self.assertRaisesRegex(ValueError, "TRAIN"):
            RetrievalBaseline([sample(1, partition="val")])

    def test_cli_verified_manifest_is_validation_only_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "samples"
            data.mkdir()
            for case in range(1, 4):
                source = sample(case)
                np.savez(data / f"{case}_m0.001.npz", **{key: source[key] for key in (
                    "case", "m", "Re", "interior", "wall", "wall_wss", "inlet", "outlet")})
            mapping = root / "parents.csv"
            with mapping.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
                for case in range(1, 4):
                    writer.writerow([case, f"p{case}", "Independent synthetic software fixture"])
            split = root / "split.json"
            split.write_text(json.dumps({"train": ["p1"], "val": ["p2"], "test": ["p3"]}))
            manifest = root / "manifest.json"
            write_benchmark(build_benchmark(data, mapping, split), manifest)
            run = root / "run"
            args = ["--manifest", str(manifest), "--condition", "0.001", "--run-dir", str(run)]
            with mock.patch("builtins.print"):
                result = main(args)
            self.assertEqual(result["test_evaluations"], 0)
            self.assertNotIn("test", result)
            self.assertTrue((run / "predictions/val/000000.npz").is_file())
            self.assertFalse((run / "predictions/test").exists())
            records = json.loads((run / "per_case_metrics.json").read_text())
            self.assertEqual(records["val"][0]["reference_case"], 1)
            self.assertEqual(result["val"]["vel"], result["val"]["group_macro"]["vel"])
            with self.assertRaises(FileExistsError):
                main(args)
            with mock.patch("builtins.print"):
                final = main(args[:-1] + [str(root / "final"), "--evaluate-test"])
            self.assertEqual(final["test_evaluations"], 1)
            self.assertEqual(final["test"]["n_samples"], 1)


if __name__ == "__main__":
    unittest.main()
