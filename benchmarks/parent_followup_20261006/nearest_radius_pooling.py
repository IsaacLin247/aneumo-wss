"""Candidate support-selection intervention for the pinned AB-GATr pooler.

This module is deliberately outside the production adapter. Importing it does
not alter the adapter or installed upstream packages. The old pooler selects at
most 32 in-radius anchors per surface point in implementation-dependent order.
This candidate instead selects the nearest anchors, including every exact tie
at the cutoff. It changes the physical message graph and requires a new baseline.

Permutation covariance here is conditional on holding the physical anchor set
fixed. It does not make an index-based anchor-selection policy mesh invariant.
"""

import math
import numbers

import torch


POLICY = "nearest_radius_with_exact_cutoff_ties"


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_parameters(radius, max_neighbors, chunk_size):
    if (isinstance(radius, bool) or not isinstance(radius, numbers.Real)
            or not math.isfinite(radius) or radius <= 0):
        raise ValueError("radius must be positive and finite")
    squared = float(radius) * float(radius)
    if squared == 0 or not math.isfinite(squared):
        raise ValueError("radius squared must be positive and finite in float64")
    _positive_integer(max_neighbors, "max_neighbors")
    _positive_integer(chunk_size, "chunk_size")


def _squared_distances(points, anchors):
    """Direct subtraction, with float64 geometry and no matrix-product shortcut."""
    return (points[:, None, :] - anchors[None, :, :]).square().sum(dim=-1)


@torch.no_grad()
def nearest_radius_edges(pos, anchor_index, radius, *, max_neighbors=32, chunk_size=512):
    """Return ``(surface_source, anchor_slot_target)`` as device-local int64.

    For each surface point, retain up to ``max_neighbors`` nearest anchors that
    lie strictly inside ``radius``, plus all exact ties at the distance cutoff.
    Distances are computed in float64 from the supplied positions. Radius squared
    must remain positive and finite in that representation. Input tensors are
    not modified, and geometry selection does not participate in autograd.

    Distance workspaces have at most ``chunk_size * n_anchors`` pairs. Ties can
    make the output exceed ``max_neighbors * n_surface`` edges, up to the full
    Cartesian product for coincident points; chunking does not bound that output.
    Edge ordering may change under permutation, while physical edge membership
    does not. Floating aggregation downstream need not be bitwise identical.
    """
    _validate_parameters(radius, max_neighbors, chunk_size)
    if (not isinstance(pos, torch.Tensor) or pos.ndim != 2 or pos.shape[1] != 3
            or len(pos) == 0 or not pos.is_floating_point()):
        raise ValueError("pos must be a nonempty floating tensor of shape (N, 3)")
    if not torch.isfinite(pos).all():
        raise ValueError("pos must contain only finite coordinates")
    integer_dtypes = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
    if (not isinstance(anchor_index, torch.Tensor) or anchor_index.ndim != 1
            or anchor_index.numel() == 0 or anchor_index.dtype not in integer_dtypes):
        raise ValueError("anchor_index must be a nonempty one-dimensional integer tensor")
    if anchor_index.device != pos.device:
        raise ValueError("pos and anchor_index must share one device")
    index = anchor_index.to(dtype=torch.long)
    if (index < 0).any() or (index >= len(pos)).any():
        raise ValueError("anchor_index contains an out-of-range surface row")
    if index.unique().numel() != index.numel():
        raise ValueError("anchor_index must contain unique surface row IDs")

    positions = pos.detach().to(dtype=torch.float64)
    anchors = positions[index]
    count = min(max_neighbors, len(index))
    radius_squared = float(radius) * float(radius)
    sources, targets = [], []
    for start in range(0, len(pos), chunk_size):
        distances = _squared_distances(positions[start:start + chunk_size], anchors)
        if not torch.isfinite(distances).all():
            raise ValueError("squared coordinate distances overflow float64")
        cutoff = distances.topk(count, largest=False, dim=1).values[:, -1:]
        keep = (distances < radius_squared) & (distances <= cutoff)
        source, target = keep.nonzero(as_tuple=True)
        sources.append(source + start)
        targets.append(target)
    return torch.cat(sources), torch.cat(targets)


class NearestRadiusPooling:
    """Explicit replacement for upstream ``GetRadiusPooling`` in a new arm.

    The API mirrors its hetero/index/radius arguments. The wrapper preserves the
    upstream edge key names and int32 storage; upstream converts them to int64
    for message passing. No adapter is patched automatically.
    """

    def __init__(self, hetero_key="surface", index_key="scale0_sampling_index", r=1.0,
                 *, max_neighbors=32, chunk_size=512):
        _validate_parameters(r, max_neighbors, chunk_size)
        if not isinstance(hetero_key, str) or not hetero_key:
            raise ValueError("hetero_key must be a nonempty string")
        if not isinstance(index_key, str) or not index_key:
            raise ValueError("index_key must be a nonempty string")
        self.hetero_key, self.index_key, self.r = hetero_key, index_key, float(r)
        self.max_neighbors, self.chunk_size = max_neighbors, chunk_size

    def __call__(self, data):
        store = data[self.hetero_key]
        source, target = nearest_radius_edges(
            store["pos"], store[self.index_key], self.r,
            max_neighbors=self.max_neighbors, chunk_size=self.chunk_size,
        )
        if len(store["pos"]) > torch.iinfo(torch.int32).max:
            raise ValueError("surface rows exceed upstream int32 edge storage")
        store["scale0_pool_source"] = source.int()
        store["scale0_pool_target"] = target.int()
        return data

    def provenance(self):
        return {"policy": POLICY, "radius": self.r,
                "max_neighbors_before_ties": self.max_neighbors,
                "cutoff_ties": "include_all_exact_squared_distance_ties",
                "radius_boundary": "strictly_inside",
                "distance_dtype": "float64", "chunk_size": self.chunk_size,
                "gradient_through_geometry": False}
