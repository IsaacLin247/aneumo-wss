import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from src.cpu_attention import bounded_cpu_sdpa


class CPUAttentionTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(913)
        self.q = torch.randn(2, 4, 17, 8, generator=generator, dtype=torch.float64)
        self.k = torch.randn(2, 4, 13, 8, generator=generator, dtype=torch.float64)
        self.v = torch.randn(2, 4, 13, 6, generator=generator, dtype=torch.float64)

    def assert_equivalent(self, mask):
        q, k, v = [x.clone().requires_grad_() for x in (self.q, self.k, self.v)]
        reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        reference.square().sum().backward()
        gradients = [x.grad.clone() for x in (q, k, v)]
        q, k, v = [x.clone().requires_grad_() for x in (self.q, self.k, self.v)]
        before = torch.random.get_rng_state().clone()
        actual = bounded_cpu_sdpa(q, k, v, mask, max_query_key_elements=39)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
        actual.square().sum().backward()
        for tensor, gradient in zip((q, k, v), gradients):
            torch.testing.assert_close(tensor.grad, gradient, rtol=1e-11, atol=1e-11)

    def test_unmasked_outputs_and_gradients(self):
        self.assert_equivalent(None)

    def test_additive_mask_and_fully_masked_rows(self):
        mask = torch.zeros(17, 13, dtype=torch.float64)
        mask[:5, 8:] = -float("inf")
        mask[9, :] = -float("inf")
        self.assert_equivalent(mask)

    def test_boolean_and_broadcast_masks(self):
        mask = torch.ones(2, 1, 17, 13, dtype=torch.bool)
        mask[:, :, :4, 8:] = False
        self.assert_equivalent(mask)
        self.assert_equivalent(mask[:, :, :1, :])

    def test_materialized_bias_and_guard_before_allocation(self):
        class Bias:
            def materialize(self, shape, dtype, device):
                return torch.zeros(shape, dtype=dtype, device=device)
        result = bounded_cpu_sdpa(self.q, self.k, self.v, Bias(), max_query_key_elements=39)
        torch.testing.assert_close(result, F.scaled_dot_product_attention(self.q, self.k, self.v))
        with patch.object(Bias, "materialize", side_effect=AssertionError("must not allocate")):
            with self.assertRaisesRegex(RuntimeError, "dense-mask"):
                bounded_cpu_sdpa(self.q, self.k, self.v, Bias(), max_dense_mask_elements=100)

    def test_small_calls_preserve_single_call_and_invalid_bounds_fail(self):
        original = F.scaled_dot_product_attention
        with patch.object(F, "scaled_dot_product_attention", wraps=original) as call:
            bounded_cpu_sdpa(self.q, self.k, self.v)
            self.assertEqual(call.call_count, 1)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                bounded_cpu_sdpa(self.q, self.k, self.v, max_query_key_elements=bad)


if __name__ == "__main__":
    unittest.main()
