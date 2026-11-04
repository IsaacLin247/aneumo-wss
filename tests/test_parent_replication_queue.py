"""Guard the scientific budget, held-out identities and unit of aggregation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.parent_replication_20261010 import run_replication as stage
from benchmarks.parent_replication_20261010.prepare_replication import prepare
from tests.test_parent_replication_preparation import fixture


class PreparedQueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.source = fixture(cls.root)
        prepare(cls.source, cls.root / "subsets", cls.root / "meta")
        cls.plan = cls.root / "meta/replication_plan.json"

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_all_28_jobs_validated_and_test_never_in_command(self):
        jobs, manifests = stage.plan_jobs(self.plan)
        self.assertEqual(len(jobs), 28)
        self.assertEqual(len(manifests), 28)
        self.assertEqual(sum(j["iters"] for j in jobs), 81000)
        self.assertEqual([j["stage"] for j in jobs[:4]], ["baseline"] * 4)
        for job in jobs:
            command = stage.command(self.root / "output", job)
            self.assertNotIn("--evaluate-test", command)
            self.assertNotIn("--resume", command)
            cfg = stage.queue._resolved_config(command, manifests[job["manifest"]])
            stage.validate_config(cfg, job)
            self.assertEqual(cfg["model"]["eval_anchor_policy"], "geometry_fps")
            self.assertEqual(cfg["model"]["pooling_neighbors"], "nearest32_radius")
            self.assertEqual(cfg["train"]["field_norm"], "global")
            self.assertEqual(cfg["physics"]["weight"], 0)

    def test_source_or_heldout_partition_tampering_is_rejected(self):
        plan = stage.queue.read(self.plan)
        corrupt = copy.deepcopy(plan)
        corrupt["folds"][0]["baseline_manifest_sha256"] = "0" * 64
        original = stage.queue.read
        with patch.object(stage.queue, "read", side_effect=lambda path: corrupt if Path(path)==self.plan else original(path)):
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                stage.plan_jobs(self.plan)

    def test_original_source_binding_cannot_be_replaced_by_crossfold_consistency(self):
        corrupt = stage.queue.read(self.plan)
        corrupt["source_manifest_sha256"] = "0" * 64
        original = stage.queue.read
        with patch.object(stage.queue, "read", side_effect=lambda path: corrupt if Path(path)==self.plan else original(path)):
            with self.assertRaisesRegex(ValueError, "Original source"):
                stage.plan_jobs(self.plan)

    def test_worker_proof_detects_result_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("result.json", "config.json", "manifest.json"):
                (root/name).write_text("{}")
            proof = {"status": "complete", "source_sha256": {"source.py": "bound"},
                     "config_sha256": stage.queue.sha(root/"config.json"),
                     "manifest_sha256": stage.queue.sha(root/"manifest.json"),
                     "result_sha256": stage.queue.sha(root/"result.json")}
            stage.queue.write(root/"completion.json", proof)
            stage.check_worker(root, root/"config.json", root/"manifest.json", proof["source_sha256"])
            (root/"result.json").write_text('{"changed": true}')
            with self.assertRaisesRegex(RuntimeError, "binding failed"):
                stage.check_worker(root, root/"config.json", root/"manifest.json", proof["source_sha256"])

    def test_scientific_recipe_may_not_drift(self):
        jobs, manifests = stage.plan_jobs(self.plan)
        job = jobs[0]
        cfg = stage.queue._resolved_config(stage.command(self.root / "out", job), manifests[job["manifest"]])
        for section, key, value in [("train", "lr", .001), ("train", "field_norm", "persample"),
                                    ("model", "eval_anchor_policy", "eval_indices"),
                                    ("physics", "weight", 1.0), ("augment", "n_sensors", 2048)]:
            changed = copy.deepcopy(cfg)
            changed[section][key] = value
            with self.assertRaises(ValueError):
                stage.validate_config(changed, job)


def synthetic_records():
    records = []
    for fold in range(4):
        parents = [str(6 * fold + i) for i in range(6)]
        records.append({"name": f"fold{fold}_baseline", "final_parent_errors": {p: .4 for p in parents}})
        for rep in range(1, 4):
            for arm, error in [("wide", .4), ("narrow", .5)]:
                records.append({"name": f"fold{fold}_rep{rep}_{arm}",
                                "final_parent_errors": {p: error for p in parents}})
    return records


class AggregationTests(unittest.TestCase):
    def test_gate_uses_24_parents_not_72_draw_observations(self):
        summary = stage.summarize(synthetic_records())
        self.assertEqual(len(summary["parents"]), 24)
        self.assertEqual(len(summary["all_subset_pairs"]), 12)
        self.assertAlmostEqual(summary["primary"]["wide_minus_narrow"], -.1)
        self.assertAlmostEqual(summary["coverage_gate"]["relative_error_reduction"], .2)
        self.assertEqual(summary["coverage_gate"]["favorable_parents"], 24)
        self.assertTrue(summary["coverage_gate"]["promising"])
        self.assertFalse(summary["coverage_gate"]["automatic_confirmation"])

    def test_one_winning_draw_does_not_override_unfavorable_mean(self):
        records = synthetic_records()
        for record in records:
            if record["name"].endswith("_wide"):
                error = .1 if "rep1" in record["name"] else .9
                record["final_parent_errors"] = {p: error for p in record["final_parent_errors"]}
        summary = stage.summarize(records)
        self.assertFalse(summary["coverage_gate"]["promising"])
        self.assertEqual(summary["coverage_gate"]["favorable_parents"], 0)

    def test_overlap_and_missing_results_cannot_create_completed_comparison(self):
        records = synthetic_records()
        with self.assertRaises(ValueError):
            stage.summarize(records[:-1])
        for record in records:
            if record["name"].startswith("fold1_"):
                record["final_parent_errors"] = {str(int(p)-6): v for p,v in record["final_parent_errors"].items()}
        with self.assertRaisesRegex(ValueError, "overlap"):
            stage.summarize(records)

    def test_protocol_rejects_unbounded_tuning_and_test_evaluation(self):
        stage.validate_protocol(stage.PROTOCOL)
        for key, value in [("automatic_confirmation", True), ("total_training_updates", 162000),
                           ("test_evaluations", 1), ("optimization_seed", 2345)]:
            with self.assertRaises(ValueError):
                stage.validate_protocol(dict(stage.PROTOCOL, **{key: value}))


if __name__ == "__main__":
    unittest.main()
