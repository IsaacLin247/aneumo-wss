"""Physical graph contracts for the separately declared pooling intervention."""

import unittest
from unittest.mock import patch

import torch

from src import abgatr_pooling as candidate


def physical_pairs(pos, anchors, source, target):
    """Compare physical identities rather than order-dependent edge slots."""
    return {(tuple(pos[s].tolist()), tuple(pos[anchors[t]].tolist()))
            for s, t in zip(source.tolist(), target.tolist())}


class NearestRadiusPoolingTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(413)
        self.pos = torch.rand((97, 3), generator=generator, dtype=torch.float64)
        self.anchors = torch.arange(0, 80, 2)

    def test_nearest_support_matches_independent_scalar_reference(self):
        source, target = candidate.nearest_radius_edges(self.pos, self.anchors, 0.7,
                                                       max_neighbors=5, chunk_size=11)
        expected = set()
        for s, point in enumerate(self.pos.tolist()):
            distances = [sum((a - b) ** 2 for a, b in zip(point, self.pos[t].tolist()))
                         for t in self.anchors.tolist()]
            cutoff = sorted(distances)[4]
            expected.update((s, t) for t, distance in enumerate(distances)
                            if distance < 0.7**2 and distance <= cutoff)
        self.assertEqual(set(zip(source.tolist(), target.tolist())), expected)
        self.assertEqual(source.dtype, torch.int64)
        self.assertEqual(target.dtype, torch.int64)

    def test_anchor_reversal_preserves_physical_edges_and_remaps_slots(self):
        before = candidate.nearest_radius_edges(self.pos, self.anchors, 2.0)
        permutation = torch.arange(len(self.anchors) - 1, -1, -1)
        after = candidate.nearest_radius_edges(self.pos, self.anchors[permutation], 2.0)
        self.assertEqual(set(zip(before[0].tolist(), before[1].tolist())),
                         set(zip(after[0].tolist(), permutation[after[1]].tolist())))
        self.assertEqual(physical_pairs(self.pos, self.anchors, *before),
                         physical_pairs(self.pos, self.anchors[permutation], *after))

    def test_wall_permutation_preserves_same_physical_anchor_set(self):
        before = candidate.nearest_radius_edges(self.pos, self.anchors, 0.55)
        permutation = torch.randperm(len(self.pos), generator=torch.Generator().manual_seed(4))
        inverse = torch.argsort(permutation)
        remapped_anchors = inverse[self.anchors]
        after = candidate.nearest_radius_edges(self.pos[permutation], remapped_anchors, 0.55)
        self.assertEqual(set(zip(before[0].tolist(), before[1].tolist())),
                         set(zip(permutation[after[0]].tolist(), after[1].tolist())))
        self.assertEqual(physical_pairs(self.pos, self.anchors, *before),
                         physical_pairs(self.pos[permutation], remapped_anchors, *after))

    def test_cutoff_ties_are_all_retained_under_anchor_permutation(self):
        pos = torch.tensor([[0., 0., 0.], [1., 0., 0.], [-1., 0., 0.],
                            [0., 1., 0.], [0., -1., 0.], [3., 0., 0.]])
        anchors = torch.arange(1, 6)
        before = candidate.nearest_radius_edges(pos, anchors, 4., max_neighbors=2)
        permutation = torch.tensor([4, 2, 0, 3, 1])
        after = candidate.nearest_radius_edges(pos, anchors[permutation], 4., max_neighbors=2)
        self.assertEqual(set(before[1][before[0] == 0].tolist()), {0, 1, 2, 3})
        self.assertEqual(set(zip(before[0].tolist(), before[1].tolist())),
                         set(zip(after[0].tolist(), permutation[after[1]].tolist())))

    def test_distinct_ids_with_coincident_positions_keep_all_ties(self):
        pos = torch.zeros((40, 3))
        source, target = candidate.nearest_radius_edges(pos, torch.arange(40), 1., chunk_size=7)
        self.assertEqual(len(source), 1600)
        self.assertTrue(torch.equal(torch.bincount(source), torch.full((40,), 40)))
        self.assertTrue(torch.equal(torch.bincount(target), torch.full((40,), 40)))

    def test_strict_radius_boundary_and_empty_neighborhood(self):
        pos = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0.5, 0., 0.], [2., 0., 0.]])
        source, target = candidate.nearest_radius_edges(pos, torch.tensor([0]), 1.)
        self.assertEqual(source.tolist(), [0, 2])
        self.assertEqual(target.tolist(), [0, 0])

    def test_fewer_anchors_than_cap_and_self_message_coverage(self):
        anchors = torch.tensor([2, 70, 9])
        source, target = candidate.nearest_radius_edges(self.pos, anchors, 2.)
        self.assertEqual(len(source), len(self.pos) * 3)
        self.assertTrue(all((int(s), t) in set(zip(source.tolist(), target.tolist()))
                            for t, s in enumerate(anchors)))

    def test_chunk_bounds_no_gradient_and_input_immutability(self):
        pos = self.pos.clone().requires_grad_()
        previous_pos, previous_anchors = pos.detach().clone(), self.anchors.clone()
        calls = []
        actual = candidate._squared_distances

        def observe(points, anchors):
            calls.append((len(points), len(anchors)))
            self.assertFalse(torch.is_grad_enabled())
            self.assertEqual(points.dtype, torch.float64)
            self.assertLessEqual(len(points), 7)
            distances = actual(points, anchors)
            self.assertIsNone(distances.grad_fn)
            return distances

        with patch.object(candidate, "_squared_distances", side_effect=observe):
            small = candidate.nearest_radius_edges(pos, self.anchors, 2., chunk_size=7)
        large = candidate.nearest_radius_edges(pos, self.anchors, 2., chunk_size=1000)
        self.assertEqual(sum(size for size, _ in calls), len(pos))
        self.assertEqual(max(size * anchors for size, anchors in calls), 7 * len(self.anchors))
        self.assertTrue(torch.equal(small[0], large[0]))
        self.assertTrue(torch.equal(small[1], large[1]))
        self.assertLessEqual(len(small[0]), len(pos) * 32)  # This fixture has no cutoff ties.
        self.assertTrue(torch.equal(pos.detach(), previous_pos))
        self.assertTrue(torch.equal(self.anchors, previous_anchors))

    def test_wrapper_keys_orientation_dtype_and_metadata(self):
        pos = torch.tensor([[0., 0., 0.], [10., 0., 0.], [0.25, 0., 0.]])
        data = {"surface": {"pos": pos, "scale0_sampling_index": torch.tensor([1, 0])},
                "untouched": object()}
        pooler = candidate.NearestRadiusPooling("surface", "scale0_sampling_index", 1.)
        self.assertIs(pooler(data), data)
        self.assertEqual(data["surface"]["scale0_pool_source"].tolist(), [0, 1, 2])
        self.assertEqual(data["surface"]["scale0_pool_target"].tolist(), [1, 0, 1])
        self.assertEqual(data["surface"]["scale0_pool_source"].dtype, torch.int32)
        self.assertEqual(data["surface"]["scale0_pool_target"].dtype, torch.int32)
        self.assertEqual(pooler.provenance()["policy"], candidate.POLICY)
        self.assertEqual(pooler.provenance()["max_neighbors_before_ties"], 32)

    def test_invalid_parameters_rejected(self):
        for radius in (0, -1, float("nan"), float("inf"), True, "1", 1e-300, 1e300):
            with self.subTest(radius=radius), self.assertRaisesRegex(ValueError, "radius"):
                candidate.nearest_radius_edges(self.pos, self.anchors, radius)
        for key in ("max_neighbors", "chunk_size"):
            for value in (0, -1, 2.5, True):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    candidate.nearest_radius_edges(self.pos, self.anchors, 1., **{key: value})
        with self.assertRaisesRegex(ValueError, "chunk_size"):
            candidate.NearestRadiusPooling(chunk_size=0)
        for key in ("hetero_key", "index_key"):
            with self.assertRaisesRegex(ValueError, key):
                candidate.NearestRadiusPooling(**{key: ""})

    def test_invalid_geometry_and_anchor_ids_rejected(self):
        for pos in (torch.zeros((0, 3)), torch.zeros((4, 2)), torch.zeros((4, 3), dtype=torch.long),
                    torch.full((4, 3), float("nan")), torch.full((4, 3), float("inf"))):
            with self.subTest(shape=pos.shape), self.assertRaisesRegex(ValueError, "pos"):
                candidate.nearest_radius_edges(pos, torch.tensor([0]), 1.)
        for anchors in (torch.tensor([], dtype=torch.long), torch.tensor([1, 1]),
                        torch.tensor([-1]), torch.tensor([len(self.pos)]), torch.tensor([1.]),
                        torch.tensor([True]), torch.tensor([[1, 2]])):
            with self.subTest(anchors=anchors), self.assertRaisesRegex(ValueError, "anchor_index"):
                candidate.nearest_radius_edges(self.pos, anchors, 1.)

    def test_finite_but_overflowing_distances_rejected(self):
        pos = torch.tensor([[-1e308, 0., 0.], [1e308, 0., 0.]], dtype=torch.float64)
        with self.assertRaisesRegex(ValueError, "overflow"):
            candidate.nearest_radius_edges(pos, torch.tensor([0]), 1.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_matches_cpu_membership_and_anchor_permutation(self):
        pos, anchors = self.pos.cuda(), self.anchors.cuda()
        expected = candidate.nearest_radius_edges(self.pos, self.anchors, 0.55, chunk_size=11)
        actual = candidate.nearest_radius_edges(pos, anchors, 0.55, chunk_size=11)
        self.assertTrue(all(torch.equal(a.cpu(), b) for a, b in zip(actual, expected)))
        permutation = torch.arange(len(anchors) - 1, -1, -1, device="cuda")
        permuted = candidate.nearest_radius_edges(pos, anchors[permutation], 0.55, chunk_size=11)
        self.assertEqual(set(zip(actual[0].tolist(), actual[1].tolist())),
                         set(zip(permuted[0].tolist(), permutation[permuted[1]].tolist())))
        with self.assertRaisesRegex(ValueError, "device"):
            candidate.nearest_radius_edges(pos, self.anchors, 1.)


if __name__ == "__main__":
    unittest.main()
