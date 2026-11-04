"""Integrity and scoped intervention tests; these do not claim real CUDA parity."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch


PATH = Path(__file__).resolve().parents[1] / "benchmarks/parent_followup_20261006/nearest_pooling_replay.py"
SPEC = importlib.util.spec_from_file_location("nearest_pooling_replay", PATH)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def thresholds():
    return {"relative_prediction_disagreement": 1e-5, "baseline_jitter": 1e-6}


class ReplayProtocolTests(unittest.TestCase):
    def setUp(self):
        self.original = {"case_ids": ["10"], "permutations": [{"name": "reverse", "kind": "reverse"}],
                         "manifest_sha256": "a", "checkpoint_sha256": "b", "reference_run": "/tmp/reference"}
        self.protocol = dict(self.original, schema_version=1, kind="abgatr_nearest_pooling_replay",
                             thresholds=thresholds(), pooling={"radius": 1., "max_neighbors": 32, "chunk_size": 512})

    def test_exact_identity_and_predeclared_thresholds(self):
        replay.validate_protocol(self.protocol, self.original)
        for key in ("case_ids", "permutations", "manifest_sha256", "checkpoint_sha256", "reference_run"):
            bad = dict(self.protocol, **{key: None})
            with self.subTest(key=key), self.assertRaises(ValueError):
                replay.validate_protocol(bad, self.original)

    def test_no_posthoc_threshold_or_support_adjustment(self):
        for key, value in (("thresholds", {"relative_prediction_disagreement": 1e-4, "baseline_jitter": 1e-6}),
                           ("pooling", {"radius": 0.1, "max_neighbors": 32, "chunk_size": 512})):
            with self.assertRaises(ValueError):
                replay.validate_protocol(dict(self.protocol, **{key: value}), self.original)


class DiagnosticIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.old = self.root / "diagnostic"
        self.old.mkdir()
        self.protocol = {"case_ids": ["10"]}
        replay.diagnostic.write(self.old / "protocol.json", self.protocol)
        self.input = self.root / "best.pt"
        self.input.write_bytes(b"frozen_checkpoint")
        self.sources = {"src/a.py": "source-hash"}
        self.payload = {"schema_version": 1, "status": "complete", "kind": "abgatr_anchor_order_diagnostic",
            "source_sha256": self.sources, "protocol_sha256": replay.diagnostic.sha(self.old / "protocol.json"),
            "optimizer_updates": 0, "field_loads": {"train_case_ids": ["10"], "val": 0, "test": 0},
            "gate": {"status": "material_sensitivity", "normalization_experiment_may_proceed": False},
            "cases": [{"case_id": "10"}], "artifact_sha256": {str(self.input): replay.diagnostic.sha(self.input)},
            "output_artifact_sha256": {"protocol.json": replay.diagnostic.sha(self.old / "protocol.json")}}
        self.save()

    def save(self):
        (self.old / "results.json").write_text(json.dumps(self.payload))
        self.result_sha = replay.diagnostic.sha(self.old / "results.json")

    def verify(self):
        return replay.verify_diagnostic(self.old, self.result_sha, self.sources)

    def test_accepts_complete_material_diagnostic_and_freezes_dependencies(self):
        original, protocol, artifacts = self.verify()
        self.assertEqual(original, self.payload)
        self.assertEqual(protocol, self.protocol)
        self.assertIn(str(self.input), artifacts)
        self.assertIn(str(self.old / "results.json"), artifacts)

    def test_rejects_result_input_and_output_tampering(self):
        for path in (self.old / "results.json", self.input, self.old / "protocol.json"):
            payload = path.read_bytes()
            path.write_bytes(payload + b" ")
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.verify()
            path.write_bytes(payload)

    def test_rejects_scope_status_source_and_missing_fingerprints(self):
        for key, value in (("status", "running"), ("optimizer_updates", 1),
                           ("field_loads", {"train_case_ids": ["10"], "val": 1, "test": 0}),
                           ("source_sha256", {}), ("cases", [{"case_id": "20"}]),
                           ("artifact_sha256", {}), ("gate", {"status": "no_material_sensitivity_detected"})):
            original = copy.deepcopy(self.payload)
            self.payload[key] = value
            self.save()
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify()
            self.payload = original
        self.save()

    def test_rejects_path_escape_even_with_matching_hash(self):
        self.payload["output_artifact_sha256"]["../best.pt"] = replay.diagnostic.sha(self.input)
        self.save()
        with self.assertRaisesRegex(ValueError, "escaped"):
            self.verify()


class Store(dict):
    __getattr__ = dict.__getitem__


class FakeModel(torch.nn.Module):
    accepts_batch = True
    volume_anchors = 2
    surface_anchors = 5

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))
        self._pooler = lambda data: data

    def _anchors(self, size, count, device):
        return torch.linspace(0, size - 1, min(size, count), device=device).long()

    def forward(self, batch):
        self._anchors(2, self.volume_anchors, "cpu")
        anchors = self._anchors(5, self.surface_anchors, "cpu")
        data = {"surface": Store(pos=batch["pos"], anchors_index=anchors, scale0_sampling_index=anchors)}
        result = self._pooler(data)["surface"]
        values = batch["pos"][anchors[result["scale0_pool_target"].long()]]
        value = values.sum(0) * self.weight
        return torch.cat((value.repeat(7, 1), torch.zeros(7, 2)), dim=1)


class ScopedReplayTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel().eval()
        self.original_pooler = self.model._pooler
        self.batch = {"feat": torch.zeros(7, 4), "pos": torch.tensor([[0., 0, 0], [1., 0, 0], [2., 0, 0], [4., 0, 0], [8., 0, 0]]),
                      "scales": (1., 0., 1., 1.), "interior_mask": torch.tensor([True] * 2 + [False] * 5),
                      "wall_mask": torch.tensor([False] * 2 + [True] * 5)}
        self.volume, self.surface = torch.arange(2), torch.arange(5)
        self.pooler = replay.nearest.NearestRadiusPooling(r=10., max_neighbors=2)

    def test_scoped_real_nearest_helper_preserves_graph_under_permutation(self):
        weights = replay.diagnostic.fingerprint(self.model.state_dict())
        inputs = replay.diagnostic.fingerprint(self.batch)
        baseline = replay.execute_forward(self.model, self.batch, self.pooler, self.volume, self.surface)
        reverse = replay.execute_forward(self.model, self.batch, self.pooler, self.volume, self.surface,
                                         {"name": "reverse", "kind": "reverse"})
        np.testing.assert_array_equal(baseline[3], reverse[3])
        np.testing.assert_allclose(baseline[0], reverse[0], atol=1e-6)
        self.assertIs(self.model._pooler, self.original_pooler)
        self.assertEqual(weights, replay.diagnostic.fingerprint(self.model.state_dict()))
        self.assertEqual(inputs, replay.diagnostic.fingerprint(self.batch))

    def test_repaired_plain_forward_matches_capture(self):
        baseline = replay.execute_forward(self.model, self.batch, self.pooler, self.volume, self.surface)
        plain = replay.execute_forward(self.model, self.batch, self.pooler, self.volume, self.surface, capture=False)
        np.testing.assert_array_equal(baseline[0], plain)

    def test_replacement_restored_after_pooler_failure(self):
        def fail(data):
            raise RuntimeError("synthetic pooler failure")
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            replay.execute_forward(self.model, self.batch, fail, self.volume, self.surface,
                                   {"name": "reverse", "kind": "reverse"})
        self.assertIs(self.model._pooler, self.original_pooler)


class GateTests(unittest.TestCase):
    def setUp(self):
        self.cases = [{"case_id": "10", "baseline_checks": {"parity": 1e-8},
                       "permutations": [{"name": "reverse", "relative_prediction_disagreement": 1e-7,
                            "graph_vs_nearest_baseline": {"physical_edges_changed": False}}]}]

    def test_requires_both_exact_edges_and_prediction_covariance(self):
        self.assertTrue(replay.replay_gate(self.cases, thresholds())["new_baseline_training_may_proceed"])
        self.cases[0]["permutations"][0]["graph_vs_nearest_baseline"]["physical_edges_changed"] = True
        self.assertFalse(replay.replay_gate(self.cases, thresholds())["new_baseline_training_may_proceed"])

    def test_any_nonfinite_or_above_threshold_disagreement_fails(self):
        for value in (float("nan"), float("inf"), 1.01e-5):
            self.cases[0]["permutations"][0]["relative_prediction_disagreement"] = value
            with self.subTest(value=value):
                self.assertEqual(replay.replay_gate(self.cases, thresholds())["status"], "failed")

    def test_stricter_repeat_noise_threshold_blocks_even_if_permutations_pass(self):
        self.cases[0]["baseline_checks"]["parity"] = 1.1e-6
        self.assertEqual(replay.replay_gate(self.cases, thresholds())["status"], "failed")


if __name__ == "__main__":
    unittest.main()
