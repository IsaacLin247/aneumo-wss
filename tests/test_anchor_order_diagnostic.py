"""Unit checks for a training-only, frozen-weight diagnostic; no CUDA claims."""
import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch


PATH = Path(__file__).resolve().parents[1] / "benchmarks/parent_followup_20261006/anchor_order_diagnostic.py"
SPEC = importlib.util.spec_from_file_location("anchor_order_diagnostic", PATH)
diagnostic = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(diagnostic)


class Store(dict):
    __getattr__ = dict.__getitem__


def graph(anchors, source, target):
    return {"surface": Store(pos=torch.zeros(5, 3),
        anchors_index=torch.tensor(anchors), scale0_pool_source=torch.tensor(source),
        scale0_pool_target=torch.tensor(target))}


class FakeAdapter:
    volume_anchors = 2
    surface_anchors = 3

    def _anchors(self, size, count, device):
        return torch.linspace(0, size - 1, min(size, count), device=device).long()

    def forward(self, batch):
        return [self._anchors(int(batch[mask].sum()), count, batch[mask].device)
                for mask, count in (("interior_mask", self.volume_anchors), ("wall_mask", self.surface_anchors))]


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {"schema_version": 1, "kind": "abgatr_anchor_order_diagnostic", "case_ids": ["10"],
            "permutations": [{"name": "identity_repeat", "kind": "identity"}, {"name": "reverse", "kind": "reverse"},
                *[{"name": f"shuffle_{i}", "kind": "shuffle", "seed": 100 + i} for i in range(3)]],
            "thresholds": {"relative_prediction_disagreement": 0.01,
                "absolute_velocity_error_difference": 0.01, "baseline_jitter": 0.001}}
        self.manifest = {"rows": [{"case_id": "10", "partition": "train"},
                                   {"case_id": "20", "partition": "val"},
                                   {"case_id": "30", "partition": "test"}]}

    def test_accepts_only_explicit_training_rows(self):
        self.assertEqual(diagnostic.validate_protocol(self.protocol, self.manifest), self.manifest["rows"][:1])
        for ids in (["20"], ["30"], ["10", "10"], ["404"], []):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                diagnostic.validate_protocol(dict(self.protocol, case_ids=ids), self.manifest)

    def test_rejects_case_present_in_two_conditions(self):
        self.manifest["rows"].append(dict(self.manifest["rows"][0]))
        with self.assertRaisesRegex(ValueError, "unique training"):
            diagnostic.validate_protocol(self.protocol, self.manifest)

    def test_rejects_missing_or_duplicate_shuffle_seeds(self):
        for mode in ("missing", "duplicate", "name_collision"):
            value = copy.deepcopy(self.protocol)
            if mode == "missing":
                value["permutations"][-1].pop("seed")
            elif mode == "duplicate":
                value["permutations"][-1]["seed"] = value["permutations"][-2]["seed"]
            else:
                value["permutations"][-1]["name"] = "baseline"
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                diagnostic.validate_protocol(value, self.manifest)

    def test_requires_valid_predeclared_thresholds(self):
        for bad in (None, float("nan"), 0, -1, True, 0.02):
            value = copy.deepcopy(self.protocol)
            value["thresholds"]["baseline_jitter"] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                diagnostic.validate_protocol(value, self.manifest)

    def test_rejects_reordered_protocol(self):
        self.protocol["permutations"][:2] = self.protocol["permutations"][:2][::-1]
        with self.assertRaises(ValueError):
            diagnostic.validate_protocol(self.protocol, self.manifest)


class InterventionTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeAdapter()
        self.batch = {"interior_mask": torch.tensor([True] * 4 + [False] * 5),
                      "wall_mask": torch.tensor([False] * 4 + [True] * 5)}
        self.volume, self.surface = self.model.forward(self.batch)

    def test_permutations_preserve_sets_and_are_seeded(self):
        for variant in ({"kind": "identity"}, {"kind": "reverse"}, {"kind": "shuffle", "seed": 23}):
            first = diagnostic.permuted_indices(self.surface, variant)
            torch.testing.assert_close(first.sort().values, self.surface)
            torch.testing.assert_close(first, diagnostic.permuted_indices(self.surface, variant))

    def test_scope_changes_only_surface_order_and_restores(self):
        original_method = self.model._anchors
        with diagnostic.anchor_override(self.model, self.batch, self.volume, self.surface.flip(0)) as calls:
            volume, surface = self.model.forward(self.batch)
        torch.testing.assert_close(volume, self.volume)
        torch.testing.assert_close(surface, self.surface.flip(0))
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.model._anchors, original_method)

    def test_scope_restores_even_on_forward_failure(self):
        original_method = self.model._anchors
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            with diagnostic.anchor_override(self.model, self.batch, self.volume, self.surface):
                raise RuntimeError("synthetic failure")
        self.assertEqual(self.model._anchors, original_method)

    def test_detects_missing_extra_and_reordered_anchor_calls(self):
        with self.assertRaisesRegex(RuntimeError, "exactly"):
            with diagnostic.anchor_override(self.model, self.batch, self.volume, self.surface):
                pass
        with self.assertRaisesRegex(RuntimeError, "extra"):
            with diagnostic.anchor_override(self.model, self.batch, self.volume, self.surface):
                self.model.forward(self.batch)
                self.model._anchors(4, 2, "cpu")
        with self.assertRaisesRegex(RuntimeError, "order"):
            with diagnostic.anchor_override(self.model, self.batch, self.volume, self.surface):
                self.model._anchors(5, 3, "cpu")

    def test_input_fingerprint_detects_values_order_and_dtype(self):
        baseline = diagnostic.fingerprint(self.batch)
        changed = copy.deepcopy(self.batch)
        changed["wall_mask"] = changed["wall_mask"].flip(0)
        self.assertNotEqual(baseline, diagnostic.fingerprint(changed))
        self.assertNotEqual(diagnostic.fingerprint(torch.tensor([1.])), diagnostic.fingerprint(torch.tensor([1.], dtype=torch.float64)))
        self.assertEqual(baseline, diagnostic.fingerprint(copy.deepcopy(self.batch)))


class GraphAndGateTests(unittest.TestCase):
    def test_physical_edge_comparison_removes_anchor_slot_permutation(self):
        base = diagnostic.capture_graph(graph([0, 2, 4], [0, 1, 2], [0, 1, 2]), 32)
        permuted = diagnostic.capture_graph(graph([4, 2, 0], [0, 1, 2], [2, 1, 0]), 32)
        self.assertNotEqual(base[0]["anchor_order_sha256"], permuted[0]["anchor_order_sha256"])
        self.assertEqual(base[0]["anchor_set_sha256"], permuted[0]["anchor_set_sha256"])
        self.assertEqual(diagnostic.compare_graph(permuted[2], base[2]),
            {"edge_jaccard": 1., "fraction_baseline_edges_lost": 0., "physical_edges_changed": False})

    def test_capture_records_actual_dead_anchors_and_cap_counts(self):
        summary, arrays, codes = diagnostic.capture_graph(graph([0, 2, 4], [0, 0, 1], [0, 1, 0]), 2)
        self.assertEqual(summary["dead_anchors"], 1)
        self.assertEqual(summary["surface_points_at_cap"], 1)
        self.assertEqual(summary["surface_points_without_edges"], 3)
        np.testing.assert_array_equal(arrays["edge_target_anchor_wall_ids"], [0, 2, 0])

    def test_pool_capture_delegates_exactly_once_without_mutation(self):
        data = graph([0, 2, 4], [0], [0])
        seen = []
        def original(argument):
            seen.append(argument)
            return argument
        capture = diagnostic.PoolCapture(original, 32)
        self.assertIs(capture(data), data)
        self.assertEqual(len(seen), 1)
        self.assertEqual(len(capture.records), 1)

    def test_rejects_out_of_bounds_duplicate_or_overcap_graph(self):
        for data, cap in ((graph([0, 2, 4], [5], [0]), 32),
                          (graph([0, 2, 4], [1], [3]), 32),
                          (graph([0, 2, 4], [1, 1], [0, 0]), 32),
                          (graph([0, 2, 4], [1, 1], [0, 1]), 1)):
            with self.subTest(data=data), self.assertRaises(ValueError):
                diagnostic.capture_graph(data, cap)

    def test_actual_physical_edge_change_is_not_hidden(self):
        base = diagnostic.capture_graph(graph([0, 2, 4], [0, 1], [0, 1]), 32)
        changed = diagnostic.capture_graph(graph([4, 2, 0], [0, 1], [0, 1]), 32)
        compare = diagnostic.compare_graph(changed[2], base[2])
        self.assertTrue(compare["physical_edges_changed"])
        self.assertEqual(compare["fraction_baseline_edges_lost"], 0.5)

    def test_gate_material_signal_and_baseline_failure(self):
        thresholds = {"relative_prediction_disagreement": 0.01,
                      "absolute_velocity_error_difference": 0.01, "baseline_jitter": 0.001}
        cases = [{"case_id": "10", "baseline_checks": {"capture_vs_unpatched": 0.00001},
                  "permutations": [{"name": "reverse", "relative_prediction_disagreement": 0.02,
                                    "velocity_error_difference": 0.0}]}]
        result = diagnostic.sensitivity_gate(cases, thresholds)
        self.assertEqual(result["status"], "material_sensitivity")
        self.assertFalse(result["normalization_experiment_may_proceed"])
        cases[0]["baseline_checks"]["capture_vs_unpatched"] = 0.002
        self.assertEqual(diagnostic.sensitivity_gate(cases, thresholds)["status"], "inconclusive_baseline_jitter")

    def test_absolute_error_change_is_two_sided(self):
        thresholds = {"relative_prediction_disagreement": 0.01,
                      "absolute_velocity_error_difference": 0.01, "baseline_jitter": 0.001}
        cases = [{"case_id": "10", "baseline_checks": {"parity": 0.},
                  "permutations": [{"name": "reverse", "relative_prediction_disagreement": 0.,
                                    "velocity_error_difference": -0.02}]}]
        self.assertEqual(diagnostic.sensitivity_gate(cases, thresholds)["status"], "material_sensitivity")
        cases[0]["permutations"][0]["velocity_error_difference"] = 0.001
        self.assertTrue(diagnostic.sensitivity_gate(cases, thresholds)["normalization_experiment_may_proceed"])

    def test_relative_disagreement_uses_prediction_reference_not_truth(self):
        self.assertAlmostEqual(diagnostic.relative_disagreement(np.array([1.1, 0]), np.array([1., 0])), 0.1)
        for value, reference in (([1.], [0.]), ([float("nan")], [1.])):
            with self.assertRaises(ValueError):
                diagnostic.relative_disagreement(value, reference)


if __name__ == "__main__":
    unittest.main()
