"""Physical alignment and fail-closed evidence for the geometry-anchor replay."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from benchmarks.parent_followup_20261008 import geometry_anchor_replay as replay
from src.abgatr_anchors import geometry_fps_indices
from src.abgatr_pooling import NearestRadiusPooling


class Store(dict):
    __getattr__ = dict.__getitem__


def batch():
    generator = torch.Generator().manual_seed(782)
    pos = torch.randn(21, 3, generator=generator)
    vectors = torch.randn(21, 3, 3, generator=generator)
    scalars = torch.rand(21, 6, generator=generator)
    features = torch.cat((pos, scalars[:, :5], vectors.reshape(21, 9), scalars[:, :1]), dim=1)
    return {"feat": features, "xyz": pos.clone(), "abgatr_pos": pos,
            "abgatr_scalars": scalars, "abgatr_vectors": vectors,
            "interior_mask": torch.arange(21) < 10, "wall_mask": torch.arange(21) >= 10,
            "t_v": torch.randn(21, 3, generator=generator), "t_p": torch.arange(21.),
            "t_wss": torch.arange(21.), "dist": torch.ones(21),
            "n_interior": 10, "n_wall": 11, "Re": 100., "name": "fixture", "scales": (1., 0., 1., 1.)}


class GeometryModel(torch.nn.Module):
    accepts_batch = True
    volume_anchors = 3
    surface_anchors = 4

    def __init__(self):
        super().__init__()
        self._pooler = NearestRadiusPooling(r=10., max_neighbors=2)

    def forward(self, value):
        pos = value["abgatr_pos"]
        volume, wall = pos[value["interior_mask"]], pos[value["wall_mask"]]
        vi, wi = geometry_fps_indices(volume, self.volume_anchors), geometry_fps_indices(wall, self.surface_anchors)
        data = {"volume": Store(pos=volume, anchors_index=vi),
                "surface": Store(pos=wall, anchors_index=wi, scale0_sampling_index=wi)}
        self._pooler(data)
        context = volume[vi].mean(0) + wall[wi].mean(0)
        velocity = pos + context + value["abgatr_vectors"].sum(dim=1)
        return torch.cat((velocity, torch.zeros(len(pos), 2)), dim=1)


def protocol():
    return {"schema_version": 1, "kind": "abgatr_geometry_anchor_replay", "case_ids": replay.CASE_IDS,
            "regions": replay.REGIONS, "permutations": replay.PERMUTATIONS, "rotations": replay.ROTATIONS,
            "thresholds": replay.THRESHOLDS, "eval_anchor_policy": "geometry_fps", "raw_rebuild": True,
            "require_exact_physical_anchor_order": True, "require_exact_graph_edges": True}


def passing_cases():
    record = {"relative_prediction_disagreement": 1e-8,
              "graph_vs_baseline": {"physical_edges_changed": False},
              "anchors_vs_baseline": {key: {"same_ordered_physical_ids": True} for key in ("surface", "volume")}}
    return [{"case_id": case, "baseline_checks": {key: 1e-8 for key in replay.BASELINE_CHECKS},
             **{scope: [{**expected, **copy.deepcopy(record)} for expected in identities]
                for scope, identities in replay.expected_trials().items()}} for case in replay.CASE_IDS]


class PhysicalTransformTests(unittest.TestCase):
    def setUp(self):
        self.value = batch()
        self.model = GeometryModel().eval()
        self.identity = torch.arange(10), torch.arange(11)

    def test_permutations_preserve_ordered_physical_anchors_graph_and_queries(self):
        baseline = replay.probe.forward(self.model, self.value, *self.identity)
        for region in replay.REGIONS:
            for variant in replay.PERMUTATIONS[1:]:
                order = replay.probe.permutations(10, 11, variant, region, "cpu")
                changed = replay.probe.reorder_batch(self.value, *order)
                actual = replay.probe.forward(self.model, changed, *order)
                np.testing.assert_allclose(actual[0], baseline[0], rtol=1e-6, atol=1e-6)
                np.testing.assert_array_equal(actual[3], baseline[3])
                self.assertTrue(all(item["same_ordered_physical_ids"] for item in replay.probe.anchor_changes(actual[2], baseline[2]).values()))

    def test_all_vectors_rotate_and_inverse_prediction_recovers_physics(self):
        before = replay.diagnostic.fingerprint(self.value)
        baseline = replay.probe.forward(self.model, self.value, *self.identity)
        for item in replay.ROTATIONS:
            rotation = torch.tensor(item["matrix"], dtype=torch.float32)
            changed = replay.rotate_batch(self.value, item["matrix"])
            for key in ("xyz", "abgatr_pos", "abgatr_vectors", "t_v"):
                torch.testing.assert_close(changed[key], self.value[key] @ rotation.T)
            for key in ("abgatr_scalars", "dist", "t_wss", "t_p"):
                torch.testing.assert_close(changed[key], self.value[key], rtol=0, atol=0)
            torch.testing.assert_close(changed["feat"][:, -10:-1].reshape(-1, 3, 3), changed["abgatr_vectors"])
            actual = replay.probe.forward(self.model, changed, *self.identity)
            recovered = actual[0].astype(np.float64) @ np.array(item["matrix"])
            np.testing.assert_allclose(recovered, baseline[0], rtol=2e-6, atol=2e-6)
            np.testing.assert_array_equal(actual[3], baseline[3])
            self.assertTrue(all(v["same_ordered_physical_ids"] for v in replay.probe.anchor_changes(actual[2], baseline[2]).values()))
        self.assertEqual(replay.diagnostic.fingerprint(self.value), before)

    def test_raw_region_rows_and_labels_reorder_together_without_input_mutation(self):
        sample = {key: np.arange(n * 7, dtype=np.float32).reshape(n, 7) for key, n in
                  (("interior", 10), ("wall", 11), ("inlet", 4), ("outlet", 6))}
        sample.update(wall_wss=np.arange(11), eig_interior=np.arange(30).reshape(10, 3),
                      eig_wall=np.arange(33).reshape(11, 3), name="fixture", Re=100., m=.001, case=1)
        before = replay.diagnostic.fingerprint(sample)
        for variant in replay.PERMUTATIONS[1:]:
            changed, order = replay.reorder_raw_sample(sample, variant)
            for key in ("interior", "wall", "inlet", "outlet"):
                np.testing.assert_array_equal(changed[key], sample[key][order[key]])
            np.testing.assert_array_equal(changed["wall_wss"], sample["wall_wss"][order["wall"]])
            np.testing.assert_array_equal(changed["eig_interior"], sample["eig_interior"][order["interior"]])
        self.assertEqual(replay.diagnostic.fingerprint(sample), before)
        with self.assertRaises(ValueError):
            replay.reorder_raw_sample(dict(sample, unknown_indices=np.arange(3)), replay.PERMUTATIONS[1])

    def test_rotating_wrong_generic_feature_contract_is_rejected(self):
        changed = copy.deepcopy(self.value)
        changed["feat"][0, -2] += 1
        with self.assertRaises(ValueError):
            replay.rotate_batch(changed, replay.ROTATIONS[0]["matrix"])


class GateTests(unittest.TestCase):
    def test_declared_protocol_is_train_only_and_fixed(self):
        manifest = {"rows": [{"case_id": case, "partition": "train"} for case in replay.CASE_IDS]}
        replay.validate_protocol(protocol(), manifest)
        for key, value in (("rotations", []), ("regions", ["both"]), ("raw_rebuild", False)):
            with self.assertRaises(ValueError):
                replay.validate_protocol(dict(protocol(), **{key: value}), manifest)
        manifest["rows"][0]["partition"] = "test"
        with self.assertRaises(ValueError):
            replay.validate_protocol(protocol(), manifest)

    def test_only_complete_passing_three_scope_evidence_accepts_training(self):
        self.assertTrue(replay.gate(passing_cases())["passed"])
        for cases in ([], passing_cases()[:-1], passing_cases()[::-1]):
            with self.assertRaises(ValueError):
                replay.gate(cases)
        cases = passing_cases()
        cases[0]["rotations"].pop()
        with self.assertRaises(ValueError):
            replay.gate(cases)

    def test_each_scope_rejects_edges_anchors_error_or_nonfinite_prediction(self):
        for scope in replay.KINDS:
            for defect in ("edges", "anchors", "prediction", "ambiguous"):
                cases = passing_cases()
                item = cases[0][scope][0]
                if defect == "edges":
                    item["graph_vs_baseline"]["physical_edges_changed"] = True
                elif defect == "anchors":
                    item["anchors_vs_baseline"]["volume"]["same_ordered_physical_ids"] = False
                elif defect == "prediction":
                    item["relative_prediction_disagreement"] = float("nan")
                else:
                    item["error"] = "AmbiguousAnchorSelection: tied maximizers"
                with self.subTest(scope=scope, defect=defect):
                    self.assertFalse(replay.gate(cases)["passed"])
        cases = passing_cases()
        cases[0]["candidate_error"] = "AmbiguousAnchorSelection: seed tied"
        self.assertFalse(replay.gate(cases)["passed"])

    def test_scope_thresholds_are_separate_and_no_unknown_anchor_mapping_passes(self):
        cases = passing_cases()
        cases[0]["rotations"][0]["relative_prediction_disagreement"] = 2e-5
        self.assertTrue(replay.gate(cases)["passed"])
        cases[0]["batch_permutations"][0]["relative_prediction_disagreement"] = 2e-5
        self.assertFalse(replay.gate(cases)["passed"])
        cases[0]["batch_permutations"][0]["anchors_vs_baseline"] = {}
        with self.assertRaises(ValueError):
            replay.gate(cases)

    def test_source_changes_allow_only_geometry_anchor_candidate(self):
        before = {"src/abgatr_adapter.py": "old", "src/dataset.py": "fixed"}
        after = {**before, "src/abgatr_adapter.py": "new", "src/abgatr_anchors.py": "selector"}
        replay._source_changes(before, after)
        with self.assertRaises(ValueError):
            replay._source_changes(before, dict(after, **{"src/dataset.py": "changed"}))

    def test_cli_failed_gate_has_nonzero_exit(self):
        arguments = [item for flag in ("repo-root", "reference-repo", "run-dir", "manifest", "protocol", "output-dir")
                     for item in ("--" + flag, "/unused")]
        with patch.object(replay, "run", return_value={"passed": False}):
            self.assertEqual(replay.main(arguments), 1)
        with patch.object(replay, "run", return_value={"passed": True}):
            self.assertEqual(replay.main(arguments), 0)


class ProofBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = {"rows": [{"case_id": case, "partition": "train"} for case in replay.CASE_IDS]}
        self.manifest_path = self.root / "manifest.json"
        self.write(self.manifest_path, self.manifest)
        self.run_dir = self.root / "historical"
        self.protocol = {**protocol(), "reference_run": str(self.run_dir), "manifest_sha256": replay.diagnostic.sha(self.manifest_path)}
        self.write(self.root / "protocol.json", self.protocol)
        helpers = (Path(replay.__file__).resolve(), replay.PROBE_PATH.resolve(), replay.probe.HELPER_PATH.resolve())
        self.sources = {"src/fixture.py": "source-sha"}
        cases = passing_cases()
        self.result = {"schema_version": 1, "kind": self.protocol["kind"], "status": "complete", "passed": True,
                       "test_evaluations": 0, "optimizer_updates": 0,
                       "field_loads": {"train_case_ids": replay.CASE_IDS, "val": 0, "test": 0},
                       "source_sha256": self.sources, "thresholds": replay.THRESHOLDS, "cases": cases,
                       "gate": replay.gate(cases), "protocol_sha256": replay.diagnostic.sha(self.root / "protocol.json"),
                       "artifact_sha256": {str(path): replay.diagnostic.sha(path) for path in helpers},
                       "output_artifact_sha256": {"protocol.json": replay.diagnostic.sha(self.root / "protocol.json")}}
        self.path = self.root / "results.json"

    def write(self, path, value):
        path.write_text(json.dumps(value, indent=2) + "\n")

    def validate(self):
        self.write(self.path, self.result)
        return replay.validate_result_for_training(self.path, self.sources, self.manifest,
                    reference_run=self.run_dir, manifest_path=self.manifest_path)

    def test_bound_complete_evidence_and_transitive_helper_hashes(self):
        bindings = self.validate()
        self.assertIn(str(Path(replay.__file__).resolve()), bindings)
        self.assertIn(str(replay.PROBE_PATH.resolve()), bindings)
        self.assertIn(str(self.path), bindings)

    def test_wrong_source_test_load_or_changed_gate_rejected(self):
        for mutate in (lambda: self.result.update(source_sha256={}),
                       lambda: self.result["field_loads"].update(test=1),
                       lambda: self.result["cases"][0]["rotations"][0].update(relative_prediction_disagreement=.1)):
            original = copy.deepcopy(self.result)
            mutate()
            with self.assertRaises(ValueError):
                self.validate()
            self.result = original

    def test_omitted_or_changed_helper_and_escaping_artifact_rejected(self):
        helper = str(Path(replay.__file__).resolve())
        self.result["artifact_sha256"][helper] = "wrong"
        with self.assertRaises(ValueError):
            self.validate()
        self.result["artifact_sha256"][helper] = replay.diagnostic.sha(helper)
        self.result["output_artifact_sha256"]["../outside"] = "wrong"
        with self.assertRaises(ValueError):
            self.validate()


if __name__ == "__main__":
    unittest.main()
