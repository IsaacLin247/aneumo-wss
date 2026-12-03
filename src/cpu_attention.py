"""Memory-bounded CPU execution of the existing scaled-dot-product attention.

Only query rows are partitioned: each query still attends to every permitted
key. No approximation, point subsampling, or change to the model's receptive
field is introduced. The separate mask-size bound protects against accidental
quadratic full-cloud masks. Numerical CPU/CUDA differences still need replay
checks when comparing historical CUDA-trained checkpoints.
"""
import torch
from torch.nn import functional as F


MAX_QUERY_KEY_ELEMENTS = 8_000_000
MAX_DENSE_MASK_ELEMENTS = 64_000_000


def bounded_cpu_sdpa(query, key, value, attn_mask=None, *,
                     max_query_key_elements=MAX_QUERY_KEY_ELEMENTS,
                     max_dense_mask_elements=MAX_DENSE_MASK_ELEMENTS):
    """Evaluate exact SDPA, chunking query rows above the declared size bound.

    This matches the upstream adapter's four-argument attention interface:
    dropout is zero and the scale is PyTorch's default. Small calls retain the
    original single-call path. Tensor masks may broadcast over query rows;
    xFormers bias objects are materialized only below the explicit mask bound.
    Query chunking preserves autograd, does not consume RNG, and bounds each
    query-key rectangle (not the entire model's memory footprint).
    """
    for name, bound in (("max_query_key_elements", max_query_key_elements),
                        ("max_dense_mask_elements", max_dense_mask_elements)):
        if isinstance(bound, bool) or not isinstance(bound, int) or bound < 1:
            raise ValueError(f"{name} must be a positive integer")
    if query.device.type != "cpu" or key.device.type != "cpu" or value.device.type != "cpu":
        raise ValueError("bounded_cpu_sdpa is for CPU tensors only")
    if min(query.ndim, key.ndim, value.ndim) < 2:
        raise ValueError("attention tensors must include sequence and feature dimensions")
    nq, nk = query.shape[-2], key.shape[-2]
    if nq < 1 or nk < 1 or value.shape[-2] != nk:
        raise ValueError("attention sequences must be nonempty and key/value lengths must match")
    if nk > max_query_key_elements:
        raise RuntimeError("A single query exceeds the CPU attention size bound")
    if attn_mask is not None and not isinstance(attn_mask, torch.Tensor):
        if nq * nk > max_dense_mask_elements:
            raise RuntimeError("CPU attention bias exceeds the dense-mask size bound")
        attn_mask = attn_mask.materialize((nq, nk), dtype=query.dtype, device=query.device)
    if attn_mask is not None:
        if attn_mask.ndim < 2 or attn_mask.shape[-2] not in (1, nq):
            raise ValueError("attention mask query axis must be singleton or match queries")
        if attn_mask.shape[-1] not in (1, nk):
            raise ValueError("attention mask key axis must be singleton or match keys")
        if attn_mask.numel() > max_dense_mask_elements:
            raise RuntimeError("CPU tensor attention mask exceeds the size bound")
    if nq * nk <= max_query_key_elements:
        return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)
    chunk_rows = max(1, max_query_key_elements // nk)
    pieces = []
    for start in range(0, nq, chunk_rows):
        stop = min(nq, start + chunk_rows)
        mask = attn_mask
        if mask is not None and mask.shape[-2] != 1:
            mask = mask[..., start:stop, :]
        pieces.append(F.scaled_dot_product_attention(
            query[..., start:stop, :], key, value, attn_mask=mask,
        ))
    return torch.cat(pieces, dim=-2)


def cpu_attention_provenance():
    return {
        "implementation": "torch_sdpa_query_chunks_v1",
        "max_query_key_elements": MAX_QUERY_KEY_ELEMENTS,
        "max_dense_mask_elements": MAX_DENSE_MASK_ELEMENTS,
        "query_partition_only": True,
        "all_keys_retained": True,
        "dropout": 0.0,
        "rng_consumption": False,
        "scope": "CPU execution; mathematical operation unchanged; numerical replay required",
    }
