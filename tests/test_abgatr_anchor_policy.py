"""Contracts for geometry-only evaluation anchors and the unchanged train path."""

import copy
import math
import unittest
from unittest.mock import patch

import torch

from src.abgatr_adapter import ABGATrAdapter, _load_upstream
from src.abgatr_anchors import (
    AMBIGUITY_RTOL, AmbiguousAnchorSelection,
    geometry_fps_indices, geometry_fps_provenance,
)
from src.models import build_model


def configuration(policy=None):
    model = {"kind": "abgatr", "d_model": 8, "blocks": "s",
             "num_surface_blocks": 1, "num_volume_blocks": 1,
             "surface_anchors": 4, "volume_anchors": 4,
             "pooling_radius": 10., "pooling_neighbors": "nearest32_radius"}
    if policy is not None:
        model["eval_anchor_policy"] = policy
    return {"model": model, "train": {"targets": "velocity"}}


def positions(dtype=torch.float64, device="cpu"):
    generator = torch.Generator().manual_seed(71391)
    return torch.randn(103, 3, generator=generator, dtype=dtype).to(device)


def rotation(dtype=torch.float64, device="cpu"):
    axis = torch.tensor([1., 2., 3.], dtype=dtype, device=device)
    axis /= axis.norm()
    x, y, z = axis
    zero = x * 0
    skew = torch.stack((torch.stack((zero, -z, y)),
                        torch.stack((z, zero, -x)),
                        torch.stack((-y, x, zero))))
    return (math.cos(.71) * torch.eye(3, dtype=dtype, device=device)
            + (1 - math.cos(.71)) * torch.outer(axis, axis) + math.sin(.71) * skew)


class GeometryFPSTests(unittest.TestCase):
    def test_ordered_physical_anchors_unchanged_under_permutation(self):
        points = positions()
        expected = geometry_fps_indices(points, 32)
        generator = torch.Generator().manual_seed(999)
        for permutation in (torch.arange(len(points) - 1, -1, -1),
                            torch.randperm(len(points), generator=generator),
                            torch.randperm(len(points), generator=generator)):
            actual = geometry_fps_indices(points[permutation], 32)
            self.assertTrue(torch.equal(permutation[actual], expected))
        self.assertEqual(len(expected.unique()), 32)
        self.assertEqual(expected.dtype, torch.long)

    def test_rigid_motion_and_uniform_scale_on_separated_clouds(self):
        for dtype in (torch.float32, torch.float64):
            points = positions(dtype)
            expected = geometry_fps_indices(points, 32)
            for transformed in (points @ rotation(dtype).T,
                                points + points.new_tensor([2., -3., 4.]),
                                points * 3.7, points * 1e-5):
                self.assertTrue(torch.equal(geometry_fps_indices(transformed, 32), expected))

    def test_centroid_sum_is_stable_under_cancellation_and_permutation(self):
        # fsum preserves small contributions even after much larger partial sums.
        points = torch.tensor([[1e8, 0., 0.], [-1e8, 0., 0.],
                               [100., 20., 3.], [150., -31., 5.],
                               [250., 40., 7.], [350., 10., 11.]], dtype=torch.float64)
        expected = geometry_fps_indices(points, 3)
        for permutation in (torch.tensor([5, 4, 3, 2, 1, 0]),
                            torch.tensor([2, 0, 3, 1, 5, 4])):
            self.assertTrue(torch.equal(permutation[geometry_fps_indices(points[permutation], 3)], expected))

    def test_no_rng_no_mutation_no_autograd(self):
        points = positions().requires_grad_()
        before = points.detach().clone()
        state = torch.get_rng_state().clone()
        selected = geometry_fps_indices(points, 15)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(before, points))
        self.assertFalse(selected.requires_grad)
        self.assertIsNone(points.grad)

    def test_requested_count_clamps_to_cloud_size_with_unique_order(self):
        points = positions()[:5]
        result = geometry_fps_indices(points, 500)
        self.assertEqual(result.sort().values.tolist(), list(range(5)))
        self.assertEqual(geometry_fps_indices(points[:1], 3).tolist(), [0])

    def test_seed_and_later_symmetry_fail_without_row_tiebreaks(self):
        symmetric = torch.tensor([[-1., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
        with self.assertRaisesRegex(AmbiguousAnchorSelection, "step 0"):
            geometry_fps_indices(symmetric, 1)
        later = torch.tensor([[0., 0., 3.], [-1., 0., 0.], [1., 0., 0.]], dtype=torch.float64)
        self.assertEqual(geometry_fps_indices(later, 1).tolist(), [0])
        with self.assertRaisesRegex(AmbiguousAnchorSelection, "step 1"):
            geometry_fps_indices(later, 2)

    def test_near_tie_rejected_at_fixed_tolerance(self):
        nearly_symmetric = torch.tensor([[0., 0., 3.], [-1., 0., 0.],
                                        [1. + 1e-12, 0., 0.]], dtype=torch.float64)
        with self.assertRaisesRegex(AmbiguousAnchorSelection, "step 1"):
            geometry_fps_indices(nearly_symmetric, 2)
        self.assertEqual(AMBIGUITY_RTOL, 1e-10)
        self.assertEqual(geometry_fps_provenance()["ambiguity_rtol_squared_cloud_radius"], 1e-10)

    def test_duplicates_and_zero_radius_rejected(self):
        with self.assertRaises(AmbiguousAnchorSelection):
            geometry_fps_indices(torch.ones(5, 3), 3)
        duplicates = torch.tensor([[0., 0., 4.], [1., 0., 0.],
                                   [1., 0., 0.], [-2., 0., 0.]], dtype=torch.float64)
        with self.assertRaises(AmbiguousAnchorSelection):
            geometry_fps_indices(duplicates, len(duplicates))

    def test_invalid_geometry_and_count_fail(self):
        for value in (torch.zeros(0, 3), torch.zeros(4, 2), torch.zeros(4, 3, dtype=torch.long),
                      torch.full((3, 3), float("nan")), torch.full((3, 3), float("inf"))):
            with self.assertRaises(ValueError):
                geometry_fps_indices(value, 1)
        for count in (True, 0, -1, 1.5):
            with self.assertRaises(ValueError):
                geometry_fps_indices(positions(), count)

    def test_distance_and_centroid_overflow_fail(self):
        with self.assertRaisesRegex(ValueError, "overflow"):
            geometry_fps_indices(torch.tensor([[1e200, 0., 0.], [-1e200, 0., 0.]], dtype=torch.float64), 1)
        with self.assertRaisesRegex(ValueError, "overflow"):
            geometry_fps_indices(torch.full((4, 3), 1e308, dtype=torch.float64), 1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_matches_cpu_and_preserves_cuda_rng(self):
        points = positions(torch.float32)
        expected = geometry_fps_indices(points, 32)
        cuda_points = points.cuda()
        state = torch.cuda.get_rng_state().clone()
        result = geometry_fps_indices(cuda_points, 32)
        self.assertEqual(result.device.type, "cuda")
        self.assertTrue(torch.equal(result.cpu(), expected))
        self.assertTrue(torch.equal(state, torch.cuda.get_rng_state()))
        perm = torch.randperm(len(points), generator=torch.Generator().manual_seed(7)).cuda()
        self.assertTrue(torch.equal(perm[geometry_fps_indices(cuda_points[perm], 32)], result))


class AnchorPolicyConfigurationTests(unittest.TestCase):
    def test_model_config_passes_only_explicit_option(self):
        for policy in (None, "eval_indices", "geometry_fps"):
            cfg = configuration(policy)
            before = copy.deepcopy(cfg)
            with patch("src.abgatr_adapter.ABGATrAdapter") as constructor:
                build_model(cfg, in_dim=6)
            if policy is None:
                self.assertNotIn("eval_anchor_policy", constructor.call_args.kwargs)
            else:
                self.assertEqual(constructor.call_args.kwargs["eval_anchor_policy"], policy)
            self.assertEqual(cfg, before)

    def test_invalid_or_incompatible_policy_fails_before_import(self):
        with patch("src.abgatr_adapter._load_upstream") as loader:
            for options in ({"eval_anchor_policy": "fps"},
                            {"eval_anchor_policy": "geometry_fps"},
                            {"eval_anchor_policy": "geometry_fps", "pooling_mode": "cross_attention"}):
                with self.assertRaisesRegex(ValueError, "eval_anchor_policy"):
                    ABGATrAdapter(**options)
            loader.assert_not_called()


class RealAnchorPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _load_upstream()
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))

    def setUp(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)

    def test_default_provenance_and_eval_path_unchanged(self):
        from scripts.check_abgatr import synthetic_batch
        baseline = build_model(configuration(), in_dim=6).eval()
        explicit = build_model(configuration("eval_indices"), in_dim=6).eval()
        explicit.load_state_dict(baseline.state_dict(), strict=True)
        self.assertEqual(baseline.provenance(), explicit.provenance())
        self.assertNotIn("eval_anchor_policy", baseline.provenance())
        self.assertNotIn("evaluation_anchor_policy", baseline.provenance())
        with patch.object(explicit, "_evaluation_anchors", side_effect=AssertionError("new path used")):
            with torch.no_grad():
                torch.testing.assert_close(explicit(synthetic_batch()), baseline(synthetic_batch()), rtol=0, atol=0)

    def test_train_forward_backward_and_rng_identical(self):
        from scripts.check_abgatr import synthetic_batch
        old = build_model(configuration(), in_dim=6).train()
        new = build_model(configuration("geometry_fps"), in_dim=6).train()
        new.load_state_dict(old.state_dict(), strict=True)
        batch = synthetic_batch()
        start = torch.get_rng_state().clone()
        expected = old(batch)
        expected.square().mean().backward()
        expected_rng = torch.get_rng_state().clone()
        torch.set_rng_state(start)
        with patch.object(new, "_evaluation_anchors", side_effect=AssertionError("eval selector used in train")):
            actual = new(batch)
        actual.square().mean().backward()
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for (_, lhs), (_, rhs) in zip(old.named_parameters(), new.named_parameters()):
            if lhs.grad is None:
                self.assertIsNone(rhs.grad)
            else:
                torch.testing.assert_close(lhs.grad, rhs.grad, rtol=0, atol=0)

    def test_eval_permutation_rotation_and_provenance(self):
        from scripts.check_abgatr import synthetic_batch
        model = build_model(configuration("geometry_fps"), in_dim=6).eval()
        batch = synthetic_batch()
        self.assertEqual(model.provenance()["evaluation_anchor_policy"], geometry_fps_provenance())
        self.assertEqual(model.provenance()["eval_anchor_policy"], "geometry_fps")
        state = torch.get_rng_state().clone()
        with torch.no_grad():
            expected = model(batch)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        permutation = torch.arange(len(batch["abgatr_pos"]) - 1, -1, -1)
        permuted = {key: value[permutation] for key, value in batch.items()}
        rotate = rotation(torch.float32)
        rotated = dict(batch)
        rotated["abgatr_pos"] = batch["abgatr_pos"] @ rotate.T
        rotated["abgatr_vectors"] = batch["abgatr_vectors"] @ rotate.T
        with torch.no_grad():
            permuted_prediction = model(permuted)
            rotated_prediction = model(rotated)
        torch.testing.assert_close(permuted_prediction, expected[permutation], rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(rotated_prediction[:, :3], expected[:, :3] @ rotate.T, rtol=2e-4, atol=2e-5)


if __name__ == "__main__":
    unittest.main()
