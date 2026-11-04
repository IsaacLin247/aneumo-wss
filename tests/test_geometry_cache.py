"""Caching must preserve point order, normalization, targets and centering policy."""
import copy
from dataclasses import fields
import unittest
from unittest import mock

import numpy as np
import torch

from src.dataset import Normalizer, build_tensors
from src.geometry_cache import GeometryFeatureCache


def vessel(dtype=np.float32):
    rng = np.random.default_rng(315)
    sample = {"case": 1, "name": "1_m0.001", "m": 0.001, "Re": 120.}
    for name, n, shift in (("interior", 73, [0.01, 0.02, 0.03]),
                           ("wall", 29, [0.012, 0.018, 0.033]),
                           ("inlet", 17, [0.005, 0.01, 0.02]),
                           ("outlet", 19, [0.02, 0.03, 0.05])):
        data = rng.normal(size=(n, 7)).astype(dtype)
        data[:, :3] = data[:, :3] * 0.003 + np.asarray(shift, dtype=dtype)
        sample[name] = data
    sample["wall_wss"] = rng.uniform(0.1, 3., 29).astype(dtype)
    return sample


def subset(sample, indices):
    return dict(sample, interior=sample["interior"][indices])


class GeometryCacheTests(unittest.TestCase):
    def setUp(self):
        self.sample = vessel()
        self.norm = Normalizer().fit([self.sample])
        self.indices = np.random.default_rng(41).choice(73, 23, replace=False)

    def assert_batches_equal(self, left, right):
        self.assertEqual(left.keys(), right.keys())
        for key in left:
            if isinstance(left[key], torch.Tensor):
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
            else:
                self.assertEqual(left[key], right[key], key)

    def test_exact_cached_uncached_parity_for_random_indices_and_dtypes(self):
        for dtype in (np.float32, np.float64):
            original = vessel(dtype)
            norm = Normalizer().fit([original])
            cache = GeometryFeatureCache()
            for indices in (None, self.indices, self.indices[::-1], self.indices.astype(np.uint64)):
                sample = original if indices is None else subset(original, indices)
                features = cache.get(original, indices)
                for frame in ("global", "center", "centerscale"):
                    for field_norm in ("global", "persample"):
                        with self.subTest(dtype=dtype, sampled=indices is not None,
                                          frame=frame, field_norm=field_norm):
                            kwargs = dict(use_boundary=True, use_sdf=True, need_dist=True,
                                          frame=frame, field_norm=field_norm)
                            self.assert_batches_equal(
                                build_tensors(sample, norm, **kwargs),
                                build_tensors(sample, norm, geometry_features=features, **kwargs))

    def test_explicit_current_center_preserves_default_float32_arithmetic(self):
        selected = subset(self.sample, self.indices)
        center = selected["interior"][:, :3].mean(0)
        self.assertEqual(center.dtype, np.dtype(np.float32))
        for use_boundary in (False, True):
            default = build_tensors(selected, self.norm, frame="center", use_boundary=use_boundary)
            explicit = build_tensors(selected, self.norm, frame="center", use_boundary=use_boundary,
                                     coordinate_center=center)
            self.assert_batches_equal(default, explicit)
            self.assert_batches_equal(default, build_tensors(
                selected, self.norm, frame="center", use_boundary=use_boundary,
                coordinate_center=center.tolist()))

    def test_fixed_center_full_features_gather_to_identical_sampled_features(self):
        cache = GeometryFeatureCache()
        center = self.sample["interior"][:, :3].mean(0)
        kwargs = dict(frame="center", use_boundary=True, use_sdf=True, coordinate_center=center)
        full = build_tensors(self.sample, self.norm, geometry_features=cache.get(self.sample), **kwargs)
        selected = subset(self.sample, self.indices)
        gathered = build_tensors(selected, self.norm,
                                 geometry_features=cache.get(self.sample, self.indices), **kwargs)
        row_indices = np.concatenate([self.indices, np.arange(73, 102)])
        for key in ("feat", "xyz", "interior_mask", "wall_mask", "t_v", "t_p", "t_wss",
                    "dist", "abgatr_pos", "abgatr_scalars", "abgatr_vectors"):
            torch.testing.assert_close(full[key][row_indices], gathered[key], rtol=0, atol=0)
        dynamic = build_tensors(selected, self.norm, frame="center", use_boundary=True)
        self.assertFalse(torch.equal(dynamic["abgatr_pos"], gathered["abgatr_pos"]))
        # The cache itself must not freeze whichever center was used first.
        dynamic_cached = build_tensors(selected, self.norm, frame="center", use_boundary=True,
                                       geometry_features=cache.get(self.sample, self.indices))
        self.assert_batches_equal(dynamic, dynamic_cached)

    def test_unknown_targets_do_not_invalidate_or_enter_cached_features(self):
        cache = GeometryFeatureCache()
        features = cache.get(self.sample)
        changed = copy.deepcopy(self.sample)
        for name in ("interior", "wall", "outlet"):
            changed[name][:, 3:] += 57.
        changed["inlet"][:, 3] += 33.
        changed["wall_wss"] *= 21.
        self.assertIs(cache.get(changed), features)
        before = build_tensors(self.sample, self.norm, use_boundary=True, geometry_features=features)
        after = build_tensors(changed, self.norm, use_boundary=True, geometry_features=features)
        for key in ("feat", "abgatr_pos", "abgatr_scalars", "abgatr_vectors", "dist"):
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
        for key in ("t_v", "t_p", "t_wss"):
            self.assertFalse(torch.equal(before[key], after[key]))
        self.assertEqual({f.name for f in fields(features)}, {
            "signature", "wall_distance", "inlet_distance", "outlet_distance",
            "inlet_delta", "outlet_delta", "inlet_velocity"})

    def test_geometry_and_prescribed_bc_changes_reject_cache_and_payload(self):
        for mutation in ("interior", "wall", "inlet", "outlet", "velocity", "m", "Re"):
            with self.subTest(mutation=mutation):
                cache = GeometryFeatureCache()
                features = cache.get(self.sample)
                changed = copy.deepcopy(self.sample)
                if mutation in ("m", "Re"):
                    changed[mutation] *= 1.1
                elif mutation == "velocity":
                    changed["inlet"][2, 4] += 0.1
                else:
                    changed[mutation][1, 0] += 0.001
                with self.assertRaisesRegex(ValueError, "Stale geometry cache"):
                    cache.get(changed)
                with self.assertRaisesRegex(ValueError, "Stale geometry features"):
                    build_tensors(changed, self.norm, use_boundary=True, geometry_features=features)
                # An explicit new cache can represent the intentionally changed inputs.
                rebuilt = GeometryFeatureCache().get(changed)
                self.assert_batches_equal(
                    build_tensors(changed, self.norm, use_boundary=True),
                    build_tensors(changed, self.norm, use_boundary=True, geometry_features=rebuilt))

    def test_same_shape_wrong_sample_order_is_rejected(self):
        features = GeometryFeatureCache().get(self.sample, self.indices)
        changed_order = subset(self.sample, self.indices[::-1])
        with self.assertRaisesRegex(ValueError, "point order"):
            build_tensors(changed_order, self.norm, geometry_features=features)
        changed = subset(self.sample, self.indices)
        changed["wall"] = self.sample["wall"][::-1]
        with self.assertRaisesRegex(ValueError, "point order"):
            build_tensors(changed, self.norm, geometry_features=features)

    def test_cached_arrays_are_immutable_and_output_mutation_cannot_poison_cache(self):
        cache = GeometryFeatureCache()
        features = cache.get(self.sample)
        for field in fields(features):
            value = getattr(features, field.name)
            if isinstance(value, np.ndarray):
                with self.assertRaises(ValueError):
                    value.setflags(write=True)
        first = build_tensors(self.sample, self.norm, use_boundary=True, geometry_features=features)
        first["dist"].fill_(123.)
        first["feat"].fill_(321.)
        fresh = build_tensors(self.sample, self.norm, use_boundary=True, geometry_features=features)
        self.assert_batches_equal(fresh, build_tensors(self.sample, self.norm, use_boundary=True))

    def test_repeat_gather_and_tensor_build_do_not_rebuild_kdtrees(self):
        cache = GeometryFeatureCache()
        cache.get(self.sample)
        with mock.patch("src.geometry_cache.cKDTree", side_effect=AssertionError("cache miss")), \
                mock.patch("scipy.spatial.cKDTree", side_effect=AssertionError("uncached path")):
            for indices in (None, self.indices, self.indices[::-1]):
                selected = self.sample if indices is None else subset(self.sample, indices)
                features = cache.get(self.sample, indices)
                build_tensors(selected, self.norm, use_boundary=True, geometry_features=features)

    def test_normalization_is_applied_after_caching(self):
        features = GeometryFeatureCache().get(self.sample, self.indices)
        other_norm = copy.deepcopy(self.norm)
        other_norm.coord_scale *= 2.3
        other_norm.v_sd *= 0.7
        selected = subset(self.sample, self.indices)
        self.assert_batches_equal(
            build_tensors(selected, other_norm, use_boundary=True, frame="center"),
            build_tensors(selected, other_norm, use_boundary=True, frame="center",
                          geometry_features=features))

    def test_invalid_centers_indices_and_payloads_fail(self):
        for center in ([1., 2.], [[1., 2., 3.]], [0., np.nan, 0.], [0., np.inf, 0.],
                       ["1", "2", "3"], [1j, 0., 0.], [True, False, True]):
            with self.subTest(center=center), self.assertRaises(ValueError):
                build_tensors(self.sample, self.norm, coordinate_center=center)
        cache = GeometryFeatureCache()
        for indices in ([], [1, 1], [-1], [73], [0.5], [True], [[1, 2]]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                cache.get(self.sample, indices)
        with self.assertRaises(TypeError):
            build_tensors(self.sample, self.norm, geometry_features={})


if __name__ == "__main__":
    unittest.main()
