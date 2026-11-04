"""Real upstream tests skip only when optional dependencies are absent."""
import unittest
from unittest.mock import patch

import torch

from src.abgatr_adapter import ABGATrAdapter, _load_upstream, _cpu_attention


class AdapterContractTests(unittest.TestCase):
    def test_velocity_only_rejects_other_tasks_before_import(self):
        with self.assertRaisesRegex(ValueError, "velocity"):
            ABGATrAdapter(task="wss")

    def test_missing_optional_dependency_has_actionable_error(self):
        import builtins
        real_import = builtins.__import__

        def missing(name, *args, **kwargs):
            if name.startswith("abgatr"):
                raise ModuleNotFoundError("simulated optional package absence")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", missing):
            with self.assertRaisesRegex(ImportError, "requirements-abgatr.txt"):
                _load_upstream()

    def test_dense_attention_patch_restores_after_exception(self):
        from types import SimpleNamespace
        sentinel = object()
        attention = SimpleNamespace(scaled_dot_product_attention=sentinel)
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with _cpu_attention(attention, enabled=True):
                self.assertIsNot(attention.scaled_dot_product_attention, sentinel)
                raise RuntimeError("test failure")
        self.assertIs(attention.scaled_dot_product_attention, sentinel)


class UpstreamIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _load_upstream()
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))
        torch.set_num_threads(1)

    def test_real_forward_backward_and_rotation(self):
        from scripts.check_abgatr import check
        result = check("cpu")
        self.assertEqual(result["status"], "passed")

    def test_predictions_do_not_read_targets(self):
        from scripts.check_abgatr import synthetic_batch
        torch.manual_seed(8)
        model = ABGATrAdapter(d_model=8, num_attn_heads=4, blocks="s",
                             num_surface_blocks=1, num_volume_blocks=1,
                             surface_anchors=4, volume_anchors=4, pooling_radius=10.).eval()
        batch = synthetic_batch()
        with torch.no_grad():
            before = model(batch)
            batch.update(t_v=torch.full((36, 3), float("nan")),
                         t_p=torch.full((36,), float("nan")),
                         t_wss=torch.full((36,), float("nan")))
            after = model(batch)
        torch.testing.assert_close(after, before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
