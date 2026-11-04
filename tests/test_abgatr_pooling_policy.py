"""Explicit configuration and real-model contracts for optional nearest pooling."""

import copy
import unittest
from unittest.mock import patch

import torch

from src.abgatr_adapter import ABGATrAdapter, _load_upstream
from src.abgatr_pooling import NearestRadiusPooling
from src.models import build_model


def configuration(policy=None):
    model = {"kind": "abgatr", "d_model": 8, "blocks": "s",
             "num_surface_blocks": 1, "num_volume_blocks": 1,
             "surface_anchors": 4, "volume_anchors": 4, "pooling_radius": 10.}
    if policy is not None:
        model["pooling_neighbors"] = policy
    return {"model": model, "train": {"targets": "velocity"}}


class PoolingPolicyConfigurationTests(unittest.TestCase):
    def test_config_option_reaches_adapter_and_default_is_not_inserted(self):
        for policy in (None, "upstream", "nearest32_radius"):
            cfg = configuration(policy)
            before = copy.deepcopy(cfg)
            with patch("src.abgatr_adapter.ABGATrAdapter") as constructor:
                build_model(cfg, in_dim=6)
            kwargs = constructor.call_args.kwargs
            if policy is None:
                self.assertNotIn("pooling_neighbors", kwargs)
            else:
                self.assertEqual(kwargs["pooling_neighbors"], policy)
            self.assertEqual(cfg, before)

    def test_invalid_and_unused_policies_fail_before_loading_upstream(self):
        with patch("src.abgatr_adapter._load_upstream") as loader:
            for options in ({"pooling_neighbors": "nearest"},
                            {"pooling_neighbors": "nearest32_radius", "pooling_mode": "cross_attention"}):
                with self.assertRaisesRegex(ValueError, "pooling_neighbors"):
                    ABGATrAdapter(**options)
            loader.assert_not_called()


class RealPoolingPolicyTests(unittest.TestCase):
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

    def test_default_pooler_and_provenance_preserved(self):
        default = build_model(configuration(), in_dim=6)
        explicit = build_model(configuration("upstream"), in_dim=6)
        _, upstream_pooler, _, _ = _load_upstream()
        self.assertIsInstance(default._pooler, upstream_pooler)
        self.assertIsInstance(explicit._pooler, upstream_pooler)
        self.assertEqual(default.provenance(), explicit.provenance())
        self.assertNotIn("pooling_neighbors", default.provenance())
        self.assertNotIn("pooling_neighbor_policy", default.provenance())

    def test_new_policy_graph_prediction_and_backward_below_cap(self):
        from scripts.check_abgatr import synthetic_batch
        batch = synthetic_batch()
        torch.manual_seed(819)
        baseline = build_model(configuration(), in_dim=6).eval()
        corrected = build_model(configuration("nearest32_radius"), in_dim=6).eval()
        corrected.load_state_dict(baseline.state_dict(), strict=True)
        self.assertIsInstance(corrected._pooler, NearestRadiusPooling)
        self.assertEqual(corrected.provenance()["pooling_neighbors"], "nearest32_radius")
        self.assertEqual(corrected.provenance()["pooling_neighbor_policy"], corrected._pooler.provenance())
        surface_pos = batch["abgatr_pos"][batch["wall_mask"]]
        anchors = corrected._anchors(len(surface_pos), corrected.surface_anchors, surface_pos.device)
        data_cls, _, _, _ = _load_upstream()
        edges = []
        for model in (baseline, corrected):
            data = data_cls({"surface": {"pos": surface_pos, "scale0_sampling_index": anchors}})
            pooled = model._pooler(data)["surface"]
            edges.append(set(zip(pooled["scale0_pool_source"].tolist(),
                                 pooled["scale0_pool_target"].tolist())))
        self.assertEqual(edges[0], edges[1])
        with torch.no_grad():
            expected = baseline(batch)
        actual = corrected(batch)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertTrue(torch.isfinite(actual).all())
        (actual[batch["interior_mask"], :3] - 0.1).square().mean().backward()
        gradients = [p.grad for p in corrected.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(value).all() for value in gradients))
        self.assertTrue(any(torch.count_nonzero(value) for value in gradients))


if __name__ == "__main__":
    unittest.main()
