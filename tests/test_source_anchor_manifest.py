"""Scientific contracts for cached physical anchors and their data plumbing."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.abgatr_anchor_manifest import (
    SourceAnchorCache, build_anchor_record, map_anchor_ids,
    validate_anchor_record, source_id_fps_provenance,
)
from src.abgatr_adapter import _load_upstream
from src.augment import augment_sample
from src.dataset import Normalizer, build_tensors, load_sample
from src.models import build_model
from src.train_gen import prepare_training_batch
from tests.test_abgatr_anchor_policy import configuration, rotation
from tests.test_dataset_features import vascular_sample


class SourceAnchorRecordTests(unittest.TestCase):
    def setUp(self):
        self.points = np.array([[0., 0., 3.], [-1., 0., 0.],
                                [1. + 1e-12, 0., 0.], [0., 0., 0.]])
        self.ids = np.array([90, 10, 20, 30])

    def record(self, count=3):
        return build_anchor_record(self.points, self.ids, count, region="volume")

    def test_near_tie_uses_persistent_identity_and_permutation_keeps_hashes(self):
        record = self.record()
        self.assertEqual(record["selected_source_ids"], [90, 10, 20])
        self.assertGreater(record["tie_steps"], 0)
        permutation = np.array([2, 0, 3, 1])
        reordered = build_anchor_record(self.points[permutation], self.ids[permutation],
                                        3, region="volume")
        self.assertEqual(reordered, record)
        indices = map_anchor_ids(self.ids[permutation], record)
        np.testing.assert_array_equal(self.ids[permutation][indices], [90, 10, 20])

    def test_exact_symmetry_duplicate_coordinates_and_zero_radius_are_defined(self):
        for points in (np.array([[-1., 0., 0.], [1., 0., 0.]]),
                       np.ones((2, 3)), np.zeros((2, 3))):
            record = build_anchor_record(points, np.array([8, 2]), 10, region="surface")
            self.assertEqual(record["selected_source_ids"], [2, 8])
            self.assertEqual(record["selected_count"], 2)
            self.assertEqual(record["requested_count"], 10)

    def test_serialized_record_rejects_corruption_geometry_changes_and_truncation(self):
        record = json.loads(json.dumps(self.record()))
        validate_anchor_record(record, self.points, self.ids)
        changed = copy.deepcopy(record)
        changed["selected_source_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "checksum"):
            map_anchor_ids(self.ids, changed)
        with self.assertRaisesRegex(ValueError, "canonical geometry"):
            validate_anchor_record(record, self.points * 1.01, self.ids)
        with self.assertRaisesRegex(ValueError, "source-ID set"):
            map_anchor_ids(self.ids[:3], record)
        with self.assertRaisesRegex(ValueError, "source-ID set"):
            map_anchor_ids(self.ids + 1000, record)

    def test_cache_reuses_same_physical_cloud_and_returned_records_cannot_poison_it(self):
        cache = SourceAnchorCache()
        expected = cache.get(self.points, self.ids, 3, region="volume")
        with patch("src.abgatr_anchor_manifest._build", side_effect=AssertionError("recomputed")):
            actual = cache.get(self.points[::-1], self.ids[::-1], 3, region="volume")
            self.assertEqual(actual, expected)
            actual["selected_source_ids"][0] = 123456
            self.assertEqual(cache.get(self.points, self.ids, 3, region="volume"), expected)

    def test_selector_does_not_mutate_inputs_or_consume_rng(self):
        before_points, before_ids = self.points.copy(), self.ids.copy()
        torch_state, numpy_state = torch.get_rng_state().clone(), np.random.get_state()
        self.record()
        np.testing.assert_array_equal(self.points, before_points)
        np.testing.assert_array_equal(self.ids, before_ids)
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))
        after = np.random.get_state()
        np.testing.assert_array_equal(numpy_state[1], after[1])
        self.assertEqual(numpy_state[2:], after[2:])

    def test_invalid_identity_and_coordinates_fail(self):
        for ids in ([1, 1, 2, 3], [-1, 2, 3, 4], [1., 2., 3., 4.], [1, 2]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                build_anchor_record(self.points, np.asarray(ids), 3, region="volume")
        for count in (0, -1, True, 1.5):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.record(count)
        for points in (np.full((4, 3), np.nan), self.points.astype(int), self.points * 1e200):
            with self.assertRaises(ValueError):
                build_anchor_record(points, self.ids, 3, region="volume")


class SourceIdentityDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "1_m0.001.npz"
        sample = vascular_sample()
        self.fields = {k: v for k, v in sample.items() if k != "name"}
        self.fields["idx_interior"] = np.arange(20, dtype=np.int64) * 7 + 10
        self.fields["idx_wall"] = np.arange(12, dtype=np.int64) * 3 + 1
        np.savez(self.path, **self.fields)
        self.sample = load_sample(self.path)
        self.norm = Normalizer().fit([self.sample])

    def test_loader_retains_source_ids_and_immutable_original_coordinates(self):
        for region in ("interior", "wall"):
            np.testing.assert_array_equal(self.sample[f"{region}_source_ids"], self.fields[f"idx_{region}"])
            np.testing.assert_array_equal(self.sample[f"{region}_canonical_xyz"], self.fields[region][:, :3])
            with self.assertRaises(ValueError):
                self.sample[f"{region}_canonical_xyz"].setflags(write=True)
        self.sample["interior"][:, :3] += 100
        np.testing.assert_array_equal(self.sample["interior_canonical_xyz"], self.fields["interior"][:, :3])

    def test_legacy_files_keep_legacy_policy_contract_without_invented_volume_ids(self):
        del self.fields["idx_interior"]
        np.savez(self.path, **self.fields)
        sample = load_sample(self.path)
        self.assertNotIn("interior_source_ids", sample)
        batch = build_tensors(sample, self.norm, use_boundary=True, frame="center")
        self.assertNotIn("abgatr_source_ids", batch)

    def test_absent_wall_index_uses_verified_full_wall_row_identity(self):
        del self.fields["idx_wall"]
        np.savez(self.path, **self.fields)
        np.testing.assert_array_equal(load_sample(self.path)["wall_source_ids"], np.arange(12))

    def test_invalid_stored_source_ids_fail(self):
        for ids in (np.arange(19), np.ones(20, dtype=int), np.arange(20.) + .5):
            np.savez(self.path, **dict(self.fields, idx_interior=ids))
            with self.assertRaisesRegex(ValueError, "source IDs"):
                load_sample(self.path)

    def test_rotation_and_subsampling_preserve_canonical_reference_and_alignment(self):
        for enabled in (False, True):
            result = augment_sample(self.sample, {"enabled": enabled, "rotate": True,
                "reflect": False, "n_sensors": 7}, np.random.default_rng(7))
            original_rows = (result["interior_source_ids"] - 10) // 7
            np.testing.assert_array_equal(result["interior_canonical_xyz"],
                                          self.sample["interior_canonical_xyz"][original_rows])
            np.testing.assert_array_equal(result["wall_canonical_xyz"], self.sample["wall_canonical_xyz"])
            self.assertEqual(len(result["interior"]), 7)
            build_tensors(result, self.norm, use_boundary=True, frame="center")

    def test_context_training_subsampling_preserves_metadata_without_changing_features(self):
        cfg = {"device": "cpu", "model": {"kind": "abgatr", "use_boundary": True, "frame": "center"},
               "train": {"targets": "velocity", "input_context": "sampled", "centroid_mode": "sampled",
                         "geometry_cache": False}, "augment": {"enabled": False, "n_sensors": 7}}
        batch, indices = prepare_training_batch(self.sample, self.norm, cfg, np.random.default_rng(10))
        np.testing.assert_array_equal(batch["abgatr_source_ids"][:7].numpy(),
                                      self.sample["interior_source_ids"][indices])
        bare = {k: v for k, v in self.sample.items() if not k.endswith(("_source_ids", "_canonical_xyz"))}
        old_batch, old_indices = prepare_training_batch(bare, self.norm, cfg, np.random.default_rng(10))
        np.testing.assert_array_equal(indices, old_indices)
        for key in ("feat", "abgatr_pos", "abgatr_scalars", "abgatr_vectors", "t_v"):
            torch.testing.assert_close(batch[key], old_batch[key], rtol=0, atol=0)


class SourceAnchorUpstreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _load_upstream()
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))

    def setUp(self):
        from scripts.check_abgatr import synthetic_batch
        self.batch = synthetic_batch()
        self.batch["abgatr_source_ids"] = torch.arange(len(self.batch["abgatr_pos"]), dtype=torch.int64)
        self.batch["abgatr_canonical_xyz"] = self.batch["abgatr_pos"].clone().double()
        self.model = build_model(configuration("source_id_fps_v1"), in_dim=6)

    def test_eval_uses_same_cached_ids_under_permutation_and_rigid_rotation(self):
        self.model.eval()
        state = torch.get_rng_state().clone()
        with torch.no_grad():
            expected = self.model(self.batch)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        permutation = torch.arange(len(expected) - 1, -1, -1)
        permuted = {k: v[permutation] for k, v in self.batch.items()}
        rotated = dict(self.batch)
        matrix = rotation(torch.float32)
        rotated["abgatr_pos"] = self.batch["abgatr_pos"] @ matrix.T
        rotated["abgatr_vectors"] = self.batch["abgatr_vectors"] @ matrix.T
        with torch.no_grad():
            actual = self.model(permuted)
            rotated_prediction = self.model(rotated)
        torch.testing.assert_close(actual, expected[permutation], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(rotated_prediction[:, :3], expected[:, :3] @ matrix.T,
                                   rtol=2e-4, atol=2e-5)
        self.assertEqual(self.model.provenance()["evaluation_anchor_policy"], source_id_fps_provenance())

    def test_train_outputs_gradients_rng_and_state_dict_are_unchanged(self):
        old = build_model(configuration("geometry_fps"), in_dim=6).train()
        self.model.load_state_dict(old.state_dict(), strict=True)
        self.model.train()
        state = torch.get_rng_state().clone()
        expected = old(self.batch)
        expected.square().mean().backward()
        expected_rng = torch.get_rng_state().clone()
        torch.set_rng_state(state)
        with patch.object(self.model, "_source_id_anchors", side_effect=AssertionError("evaluation in train")):
            actual = self.model(self.batch)
        actual.square().mean().backward()
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(set(old.state_dict()), set(self.model.state_dict()))
        for (_, lhs), (_, rhs) in zip(old.named_parameters(), self.model.named_parameters()):
            if lhs.grad is None:
                self.assertIsNone(rhs.grad)
            else:
                torch.testing.assert_close(lhs.grad, rhs.grad, rtol=0, atol=0)

    def test_supplied_records_verified_and_missing_metadata_refused(self):
        self.model.eval()
        records = {}
        for region, mask_name, count in (("volume", "interior_mask", self.model.volume_anchors),
                                          ("surface", "wall_mask", self.model.surface_anchors)):
            mask = self.batch[mask_name]
            records[region] = build_anchor_record(self.batch["abgatr_canonical_xyz"][mask].numpy(),
                self.batch["abgatr_source_ids"][mask].numpy(), count, region=region)
        supplied = dict(self.batch, abgatr_anchor_records=records)
        with torch.no_grad():
            torch.testing.assert_close(self.model(supplied), self.model(self.batch), rtol=0, atol=0)
        bad = dict(self.batch)
        del bad["abgatr_source_ids"]
        with self.assertRaisesRegex(ValueError, "row-aligned"):
            self.model(bad)
        records["volume"]["selected_source_ids"].reverse()
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.model(supplied)


if __name__ == "__main__":
    unittest.main()
