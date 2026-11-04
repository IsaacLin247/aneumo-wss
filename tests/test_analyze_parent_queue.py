"""Scientific aggregation, guarded completed-run identity and spatial endpoints."""
import copy
import csv
from contextlib import ExitStack
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts import analyze_parent_queue as analysis
from scripts import run_parent_queue as queue
from tests import test_parent_queue as queue_tests


class ParentAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fixture = queue_tests.ParentQueueTests(methodName="test_complete_frozen_stages_ties_and_fresh_confirmation_seeds")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def _completed(self):
        fixture = self.fixture
        (fixture.root / "data").mkdir()
        hashes = {}
        for row in fixture.manifest["rows"]:
            interior = np.zeros((20, 7), dtype=np.float64)
            interior[:, 0] = np.arange(20) * 0.01
            interior[:, 4] = np.linspace(0.1, 2, 20)
            np.savez(row["path"], interior=interior, case=int(row["case_id"]), m=0.001)
            hashes[row["case_id"]] = queue.sha(row["path"])
        for path in [fixture.manifest_path, *fixture.root.glob("[123]_*.json")]:
            manifest = queue.read(path)
            for row in manifest["rows"]:
                row["sha256"] = hashes[row["case_id"]]
                row["size_bytes"] = Path(row["path"]).stat().st_size
            queue.write(path, manifest)
        fixture.manifest = queue.read(fixture.manifest_path)
        queue.write(fixture.gates, {"fit_gates": {}, "preflights": {}})
        code, status = fixture._run()
        self.assertEqual(code, 0)
        for job in status["jobs"]:
            run = fixture.output / job["name"]
            manifest = queue.read(job["manifest"])
            result = queue.read(run / "result.json")
            score = result["val"]["group_macro"]["vel"]
            parents = sorted({row["parent_id"] for row in manifest["rows"] if row["partition"] == "val"})
            aggregate = {"vel": score, "group_macro": {"vel": score}, "n_groups": 6, "n_samples": 18,
                         "per_group": {f"parent_id:{parent}": {"vel": score} for parent in parents}}
            result["val"] = aggregate
            prediction_dir = run / "predictions" / "val"
            prediction_dir.mkdir(parents=True)
            cases = []
            for index, row in enumerate(r for r in manifest["rows"] if r["partition"] == "val"):
                with np.load(row["path"], allow_pickle=False) as source:
                    interior = source["interior"]
                name = Path(row["path"]).stem
                relative = f"predictions/val/{index:06d}.npz"
                np.savez(run / relative, interior_xyz=interior[:, :3], true_velocity=interior[:, 4:7],
                         velocity=interior[:, 4:7] * (1 - score), name=np.asarray(name))
                cases.append({"case": int(row["case_id"]), "parent_id": row["parent_id"],
                              "aggregation_group": f"parent_id:{row['parent_id']}", "name": name,
                              "source_sha256": row["sha256"], "vel": score, "prediction_file": relative})
            payload = {"val": cases}
            if job["stage"] != "retrieval":
                payload["train"] = []
                result["last"]["val"] = copy.deepcopy(aggregate)
                result["geometry_cache_preparation_s"] = 0.1
                queue.write(run / "last_per_case_metrics.json", payload)
                with (run / "log.csv").open("w") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["iter", "selection_group_macro"])
                    for iteration in range(0, job["iters"] + 1, 450):
                        writer.writerow([iteration, score])
            queue.write(run / "per_case_metrics.json", payload)
            queue.write(run / "result.json", result)
        return fixture.output

    def _summarize(self):
        with ExitStack() as stack:
            stack.enter_context(patch.object(analysis, "ROOT", self.fixture.repo))
            stack.enter_context(patch.object(queue, "load_benchmark", side_effect=queue.read))
            stack.enter_context(patch.object(queue, "_validate_gates", return_value={
                str(self.fixture.gates): queue.sha(self.fixture.gates)}))
            return analysis.summarize(self.fixture.output)

    def test_complete_summary_separates_repetition_units_and_initialization(self):
        self._completed()
        summary = self._summarize()
        self.assertEqual(summary["analysis_status"], "complete")
        self.assertEqual(summary["test_evaluations"], 0)
        self.assertEqual(summary["confirmation_seeds"], [2345, 3456, 4567])
        self.assertEqual(summary["confirmation"]["control"]["selected_initialization_count"], 3)
        self.assertAlmostEqual(summary["confirmation"]["control"]["last_parent_macro"]["mean"], 0.75)
        self.assertAlmostEqual(summary["paired_confirmation_contrasts"][0]["last_delta"]["mean"], 0.05)
        self.assertEqual(summary["diversity"]["optimization_seed"], 2345)
        self.assertEqual(summary["diversity"]["repeat_unit"], "prespecified training-subset draw")
        self.assertEqual(len(summary["paired_confirmation_contrasts"][0]["pairs"][0]["last"]["per_parent_delta"]), 6)
        self.assertEqual(summary["cost"]["total_child_wall_s"], 22.0)
        self.assertIn("not pooled-point", analysis.markdown(summary))
        self.assertAlmostEqual(summary["confirmation"]["control"]["selected_spatial_parent_macro"]["fast_speed_ratio"]["mean"], 0.25)

    def test_incomplete_status_never_invents_comparison(self):
        self.fixture.output.mkdir()
        queue.write(self.fixture.output / "status.json", {"status": "halted", "jobs": [
            {"name": "screen", "status": "failed", "error": "gate failed", "exit_code": 1}]})
        summary = analysis.summarize(self.fixture.output)
        self.assertEqual(summary["analysis_status"], "incomplete")
        self.assertFalse(summary["scientific_comparisons_available"])
        self.assertNotIn("confirmation", summary)
        self.assertNotIn("test_evaluations", summary)
        self.assertIn("gate failed", analysis.markdown(summary))

    def test_completed_missing_job_fails(self):
        self._completed()
        status = queue.read(self.fixture.output / "status.json")
        status["jobs"].pop()
        queue.write(self.fixture.output / "status.json", status)
        with self.assertRaisesRegex(ValueError, "22 successful"):
            self._summarize()

    def test_wrong_parent_identity_and_aggregate_rejected(self):
        self._completed()
        path = self.fixture.output / "retrieval" / "per_case_metrics.json"
        payload = queue.read(path)
        payload["val"][0]["parent_id"] = "wrong"
        queue.write(path, payload)
        with self.assertRaisesRegex(ValueError, "identity/source/parent"):
            self._summarize()

    def test_prediction_reference_mismatch_rejected(self):
        self._completed()
        path = self.fixture.output / "retrieval" / "predictions" / "val" / "000000.npz"
        with np.load(path, allow_pickle=False) as source:
            payload = {key: source[key] for key in source.files}
        payload["true_velocity"] = payload["true_velocity"] + 1.0
        np.savez(path, **payload)
        with self.assertRaisesRegex(ValueError, "do not match frozen validation source"):
            self._summarize()

    def test_direction_handles_zero_and_reversed_predictions(self):
        truth = np.array([[1.0, 0, 0], [0.01, 0, 0], [0, 0, 0]])
        zero = analysis._spatial_one(np.zeros_like(truth), truth)
        self.assertIsNone(zero["direction_mean_degrees"])
        self.assertEqual(zero["direction_nearzero_prediction_fraction"], 1)
        self.assertEqual(zero["direction_eligible_points"], 1)
        self.assertEqual(zero["direction_excluded_low_reference_points"], 2)
        reversed_flow = analysis._spatial_one(-truth, truth)
        self.assertAlmostEqual(reversed_flow["direction_mean_degrees"], 180)
        self.assertEqual(reversed_flow["direction_nearzero_prediction_fraction"], 0)
        entirely_zero = analysis._spatial_one(np.zeros_like(truth), np.zeros_like(truth))
        self.assertIsNone(entirely_zero["fast_speed_ratio"])
        self.assertIsNone(entirely_zero["direction_nearzero_prediction_fraction"])

    def test_fast_region_uses_reference_speed_not_predicted_speed(self):
        truth = np.column_stack([np.arange(1, 21, dtype=float), np.zeros((20, 2))])
        prediction = truth.copy()
        prediction[:2, 0] = 1000
        prediction[-2:, 0] *= 0.5
        metrics = analysis._spatial_one(prediction, truth)
        self.assertEqual(metrics["fast_point_count"], 2)
        self.assertAlmostEqual(metrics["fast_true_mean_speed_mps"], 19.5)
        self.assertAlmostEqual(metrics["fast_speed_ratio"], 0.5)
        self.assertAlmostEqual(metrics["fast_speed_bias_mps"], -9.75)


if __name__ == "__main__":
    unittest.main()
