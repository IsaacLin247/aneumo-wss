"""Constructed-batch identity/reindexing controls; real CUDA replay is separate."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from src.abgatr_pooling import NearestRadiusPooling


PATH = Path(__file__).resolve().parents[1] / "benchmarks/parent_followup_20261007/batch_order_diagnostic.py"
SPEC = importlib.util.spec_from_file_location("batch_order_diagnostic", PATH)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def batch():
    generator = torch.Generator().manual_seed(431)
    pos = torch.randn(12, 3, generator=generator)
    return {"feat": torch.randn(12, 6, generator=generator), "xyz": pos.clone(),
            "abgatr_pos": pos, "abgatr_scalars": torch.rand(12, 6, generator=generator),
            "abgatr_vectors": torch.randn(12, 3, 3, generator=generator),
            "interior_mask": torch.arange(12) < 5, "wall_mask": torch.arange(12) >= 5,
            "t_v": torch.randn(12, 3, generator=generator), "t_p": torch.arange(12.),
            "t_wss": torch.arange(12.) * 2, "dist": torch.arange(12.) * .1,
            "n_interior": 5, "n_wall": 7, "Re": 100., "name": "fixture", "scales": (1., 0., 1., 1.)}


class Store(dict):
    __getattr__ = dict.__getitem__


class FakeModel(torch.nn.Module):
    accepts_batch = True
    volume_anchors = 2
    surface_anchors = 3

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))
        self._pooler = NearestRadiusPooling(r=10., max_neighbors=2)

    def _anchors(self, size, count, device):
        return torch.linspace(0, size - 1, min(size, count), device=device).long()

    def forward(self, value):
        positions = value["abgatr_pos"]
        interior, surface = positions[value["interior_mask"]], positions[value["wall_mask"]]
        volume_ids = self._anchors(len(interior), self.volume_anchors, positions.device)
        surface_ids = self._anchors(len(surface), self.surface_anchors, positions.device)
        data = {"volume": Store(pos=interior, anchors_index=volume_ids),
                "surface": Store(pos=surface, anchors_index=surface_ids, scale0_sampling_index=surface_ids)}
        self._pooler(data)
        # Same physical query order must be restored; selected anchor IDs affect output.
        context = interior[volume_ids].mean(0) + surface[surface_ids].mean(0)
        velocity = (positions + context) * self.weight
        return torch.cat((velocity, torch.zeros(len(positions), 2)), dim=1)


class BatchReindexTests(unittest.TestCase):
    def setUp(self):
        self.batch = batch()
        self.shuffle = probe.PERMUTATIONS[2]

    def test_every_node_feature_and_target_reorders_and_inverse_is_exact(self):
        before = probe.diagnostic.fingerprint(self.batch)
        vi, wi = probe.permutations(5, 7, self.shuffle, "both", "cpu")
        changed = probe.reorder_batch(self.batch, vi, wi)
        full = torch.cat((vi, wi + 5))
        for key, value in self.batch.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(changed[key], value[full], rtol=0, atol=0)
        restored = probe.reorder_batch(changed, torch.argsort(vi), torch.argsort(wi))
        self.assertEqual(probe.diagnostic.fingerprint(restored), before)
        self.assertEqual(probe.diagnostic.fingerprint(self.batch), before)

    def test_regions_leave_other_partition_unchanged_and_rng_is_reproducible(self):
        for region in ("surface", "interior", "both"):
            vi, wi = probe.permutations(5, 7, self.shuffle, region, "cpu")
            repeated = probe.permutations(5, 7, self.shuffle, region, "cpu")
            self.assertTrue(torch.equal(vi, repeated[0]) and torch.equal(wi, repeated[1]))
            if region == "surface":
                torch.testing.assert_close(vi, torch.arange(5))
            if region == "interior":
                torch.testing.assert_close(wi, torch.arange(7))
        vi, wi = probe.permutations(13, 13, self.shuffle, "both", "cpu")
        self.assertFalse(torch.equal(vi, wi))  # Independent named RNG streams at equal lengths.

    def test_unknown_pairwise_and_index_fields_rejected_explicitly(self):
        for key, value in (("adjacency", torch.ones(12, 12)), ("supervision_indices", torch.arange(5)),
                           ("edge_index", torch.ones(2, 10)), ("unknown_metadata", 1)):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "Unhandled"):
                probe.reorder_batch(dict(self.batch, **{key: value}), torch.arange(5), torch.arange(7))

    def test_invalid_permutation_and_batch_layout_rejected(self):
        for vi in (torch.zeros(5, dtype=torch.long), torch.arange(4), torch.arange(5.)):
            with self.assertRaises(ValueError):
                probe.reorder_batch(self.batch, vi, torch.arange(7))
        changed = dict(self.batch, interior_mask=self.batch["interior_mask"].flip(0))
        with self.assertRaises(ValueError):
            probe.reorder_batch(changed, torch.arange(5), torch.arange(7))

    def test_remapping_preserves_anchor_order_not_merely_set(self):
        vi, wi = probe.permutations(5, 7, self.shuffle, "both", "cpu")
        for order, ids in ((vi, torch.tensor([4, 0])), (wi, torch.tensor([3, 0, 6]))):
            remapped = probe.remap_anchors(ids, order)
            torch.testing.assert_close(order[remapped], ids, rtol=0, atol=0)

    def test_query_alignment_is_inverse_not_forward_permutation(self):
        pi = np.array([2, 0, 3, 1])
        original = np.arange(12).reshape(4, 3)
        np.testing.assert_array_equal(probe.align_predictions(original[pi], pi), original)
        with self.assertRaises(ValueError):
            probe.align_predictions(original, [0, 0, 2, 3])


class PairedControlTests(unittest.TestCase):
    def setUp(self):
        self.batch = batch()
        self.model = FakeModel().eval()
        self.volume = self.model._anchors(5, 2, "cpu")
        self.surface = self.model._anchors(7, 3, "cpu")
        self.identity = (torch.arange(5), torch.arange(7))

    def test_control_preserves_both_physical_anchor_orders_edges_and_aligned_prediction(self):
        baseline = probe.forward(self.model, self.batch, *self.identity)
        for region in ("surface", "interior", "both"):
            for variant in probe.PERMUTATIONS[1:]:
                vi, wi = probe.permutations(5, 7, variant, region, "cpu")
                changed = probe.reorder_batch(self.batch, vi, wi)
                anchors = (probe.remap_anchors(self.volume, vi), probe.remap_anchors(self.surface, wi))
                actual = probe.forward(self.model, changed, vi, wi, anchors)
                np.testing.assert_allclose(actual[0], baseline[0], atol=1e-6)
                np.testing.assert_array_equal(actual[3], baseline[3])
                for result in probe.anchor_changes(actual[2], baseline[2]).values():
                    self.assertTrue(result["same_ordered_physical_ids"])

    def test_natural_shuffle_changes_anchors_and_predictions_but_control_does_not(self):
        baseline = probe.forward(self.model, self.batch, *self.identity)
        vi, wi = probe.permutations(5, 7, probe.PERMUTATIONS[2], "both", "cpu")
        changed = probe.reorder_batch(self.batch, vi, wi)
        natural = probe.forward(self.model, changed, vi, wi)
        self.assertTrue(any(not value["same_physical_set"] for value in probe.anchor_changes(natural[2], baseline[2]).values()))
        self.assertGreater(probe.diagnostic.relative_disagreement(natural[0], baseline[0]), .01)

    def test_capture_and_override_restore_after_failure(self):
        original_pooler, original_anchors = self.model._pooler, self.model._anchors
        def fail(data):
            raise RuntimeError("failure in scoped pooler")
        self.model._pooler = fail
        with self.assertRaises(RuntimeError):
            probe.forward(self.model, self.batch, *self.identity, (self.volume, self.surface))
        self.assertIs(self.model._pooler, fail)
        self.assertEqual(self.model._anchors, original_anchors)
        self.model._pooler = original_pooler

    def test_capture_plain_parity_and_weights_unchanged(self):
        weights = probe.diagnostic.fingerprint(self.model.state_dict())
        actual = probe.forward(self.model, self.batch, *self.identity)
        plain = probe.forward(self.model, self.batch, *self.identity, capture=False)
        np.testing.assert_array_equal(actual[0], plain)
        self.assertEqual(weights, probe.diagnostic.fingerprint(self.model.state_dict()))


class ProtocolAndGateTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {"schema_version": 1, "kind": "abgatr_batch_order_diagnostic", "case_ids": probe.CASE_IDS,
                         "permutations": probe.PERMUTATIONS, "thresholds": probe.THRESHOLDS,
                         "regions": ["surface", "interior", "both"]}
        self.manifest = {"rows": [{"case_id": case, "partition": "train"} for case in probe.CASE_IDS]}

    def test_exact_prescribed_cases_and_train_only(self):
        self.assertEqual(probe.validate_protocol(self.protocol, self.manifest), self.manifest["rows"])
        for role in ("val", "test"):
            manifest = copy.deepcopy(self.manifest)
            manifest["rows"][0]["partition"] = role
            with self.assertRaises(ValueError):
                probe.validate_protocol(self.protocol, manifest)

    def test_fixed_thresholds_and_permutation_seeds(self):
        for key, value in (("thresholds", {}), ("permutations", []), ("regions", ["surface"]),
                           ("case_ids", probe.CASE_IDS[::-1])):
            with self.assertRaises(ValueError):
                probe.validate_protocol(dict(self.protocol, **{key: value}), self.manifest)

    def cases(self):
        cases = [{"case_id": case, "baseline_checks": {name: 1e-8 for name in (
            "capture_vs_plain", "checkpoint_replay_vs_saved", "identity_repeat_disagreement", "absolute_saved_error_difference")},
            "trials": [{**variant, "region": region,
                "remapped_control": {"graph_vs_baseline": {"physical_edges_changed": False},
                    "anchors_vs_baseline": {key: {"same_ordered_physical_ids": True} for key in ("surface", "volume")},
                    "relative_prediction_disagreement": 1e-7},
                "natural": {"relative_prediction_disagreement": .001, "velocity_error_difference": -.001}}
                for region in ("surface", "interior", "both") for variant in probe.PERMUTATIONS[1:]]}
                 for case in probe.CASE_IDS]
        cases[0]["trials"][0]["natural"]["relative_prediction_disagreement"] = .02
        return cases

    def test_material_natural_with_passing_control_attributes_index_selection(self):
        gate = probe.gate(self.cases(), probe.THRESHOLDS)
        self.assertEqual(gate["status"], "material_index_based_anchor_sensitivity")
        self.assertFalse(gate["normalization_experiment_may_proceed"])

    def test_control_graph_anchor_or_prediction_failure_prevents_attribution(self):
        for mode in ("graph", "anchors", "prediction", "jitter"):
            cases = self.cases()
            control = cases[0]["trials"][0]["remapped_control"]
            if mode == "graph":
                control["graph_vs_baseline"]["physical_edges_changed"] = True
            elif mode == "anchors":
                control["anchors_vs_baseline"]["volume"]["same_ordered_physical_ids"] = False
            elif mode == "prediction":
                control["relative_prediction_disagreement"] = 1.01e-5
            else:
                cases[0]["baseline_checks"]["identity_repeat_disagreement"] = 1.01e-6
            with self.subTest(mode=mode):
                self.assertEqual(probe.gate(cases, probe.THRESHOLDS)["status"], "inconclusive_control_failure")

    def test_material_absolute_error_change_is_two_sided(self):
        cases = self.cases()
        natural = cases[0]["trials"][0]["natural"]
        natural.update(relative_prediction_disagreement=.001, velocity_error_difference=-.01)
        self.assertEqual(probe.gate(cases, probe.THRESHOLDS)["status"], "material_index_based_anchor_sensitivity")
        natural["velocity_error_difference"] = .001
        self.assertTrue(probe.gate(cases, probe.THRESHOLDS)["normalization_experiment_may_proceed"])

    def test_empty_incomplete_duplicate_or_nonfinite_evidence_cannot_pass(self):
        for mode in ("empty", "missing_case", "duplicate_case", "missing_trial", "duplicate_trial", "nonfinite"):
            cases = self.cases()
            if mode == "empty":
                cases = []
            elif mode == "missing_case":
                cases.pop()
            elif mode == "duplicate_case":
                cases[-1]["case_id"] = cases[0]["case_id"]
            elif mode == "missing_trial":
                cases[0]["trials"].pop()
            elif mode == "duplicate_trial":
                cases[0]["trials"][-1] = cases[0]["trials"][0]
            else:
                cases[0]["trials"][0]["natural"]["relative_prediction_disagreement"] = float("nan")
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                probe.gate(cases, probe.THRESHOLDS)


class CompletedQueueProofTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.queue_root = self.root / "queue"
        self.run_dir = self.queue_root / "confirm_seed2345_nearest"
        self.run_dir.mkdir(parents=True)
        (self.run_dir / "best.pt").write_bytes(b"bound frozen checkpoint")
        self.manifest = self.root / "manifest.json"
        self.put(self.manifest, {"rows": []})
        self.cfg = {"seed": 2345, "model": {"pooling_neighbors": "nearest32_radius"},
                    "train": {"targets": "velocity", "field_norm": "global"}}
        self.job = {"name": self.run_dir.name, "seed": 2345, "stage": "confirmation", "lr": .0001,
                    "status": "complete", "exit_code": 0, "command": ["python", "-u", "train.py"],
                    "selection_score": .6, "sampling_sha256": "query-digest"}
        self.result = {"selection_score": .6}
        # Exact seven-file core inventory from the completed October6 nearest comparison.
        payloads = {"protocol.json": {}, "frozen_sources.json": {}, "frozen_input_hashes.json": {},
                    "frozen_manifests.json": {}, "reference.json": {}, "source_changes.json": {},
                    "frozen_job_candidates.json": {self.job["name"]: {"0.0001": {"config": self.cfg,
                        "command": self.job["command"]}}}}
        for filename, value in payloads.items():
            self.put(self.queue_root / filename, value)
        self.put(self.queue_root / "summary.json", {"analysis_status": "complete"})
        self.status = {"status": "complete", "test_evaluations": 0,
                       "jobs": [self.job] + [{"name": f"other_{i}", "status": "complete", "exit_code": 0} for i in range(4)],
                       "summary_sha256": probe.diagnostic.sha(self.queue_root / "summary.json"),
                       "core_sha256": {name: probe.diagnostic.sha(self.queue_root / name) for name in payloads}}
        self.put(self.queue_root / "status.json", self.status)
        self.protocol = {"reference_run": str(self.run_dir), "checkpoint_sha256": probe.diagnostic.sha(self.run_dir / "best.pt"),
                         "manifest_sha256": probe.diagnostic.sha(self.manifest),
                         "completed_queue_status_sha256": probe.diagnostic.sha(self.queue_root / "status.json")}
        self.mock_queue = SimpleNamespace(_source_hashes=lambda repo: {},
            _check_result=lambda *args: (self.result, "query-digest"),
            _artifact_inventory=lambda directory: {"best.pt": probe.diagnostic.sha(directory / "best.pt")})

    def put(self, path, value):
        path.write_text(json.dumps(value))

    def verify(self):
        return probe.verify_completed_run(self.root, self.run_dir, self.manifest, {"rows": []}, self.protocol, self.mock_queue)

    def test_accepts_actual_seven_file_core_including_source_changes(self):
        cfg, result, sources, artifacts = self.verify()
        self.assertEqual(cfg, self.cfg)
        self.assertEqual(result, self.result)
        self.assertIn(str(self.queue_root / "source_changes.json"), artifacts)

    def test_source_changes_core_mutation_and_missing_entry_rejected(self):
        self.put(self.queue_root / "source_changes.json", {"changed": True})
        with self.assertRaisesRegex(ValueError, "core changed"):
            self.verify()
        self.put(self.queue_root / "source_changes.json", {})
        self.status["core_sha256"].pop("source_changes.json")
        self.put(self.queue_root / "status.json", self.status)
        self.protocol["completed_queue_status_sha256"] = probe.diagnostic.sha(self.queue_root / "status.json")
        with self.assertRaisesRegex(ValueError, "core inventory"):
            self.verify()

    def test_checkpoint_and_source_drift_rejected(self):
        self.mock_queue._source_hashes = lambda repo: {"src/changed.py": "different"}
        with self.assertRaisesRegex(ValueError, "intact complete"):
            self.verify()
        self.mock_queue._source_hashes = lambda repo: {}
        (self.run_dir / "best.pt").write_bytes(b"different checkpoint")
        with self.assertRaisesRegex(ValueError, "prescribed"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
