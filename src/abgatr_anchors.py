"""Optional geometry-based evaluation anchors for the AB-GATr adapter.

This is deterministic farthest-point sampling, seeded by the point farthest
from an accurately summed centroid. It uses neither row IDs nor a preferred
coordinate axis to break ties. A unique rigid-motion-covariant point choice is
impossible for some symmetric clouds, so ambiguous choices raise explicitly.

Permutation independence applies to unchanged floating coordinates. Rigid
motion covariance additionally requires the same numerically separated
maximizers after the transform; rounding a rotated float32 cloud can violate
that condition. The selector does not assert invariance to different meshes,
sampling densities, truncated context, or changes to physical point locations.
"""

import math

import torch


AMBIGUITY_RTOL = 1e-10


class AmbiguousAnchorSelection(ValueError):
    """A geometry-only choice cannot resolve a tied or nearly tied FPS step."""


def geometry_fps_provenance():
    return {
        "policy": "geometry_fps",
        "seed": "unique_farthest_from_centroid",
        "centroid": "componentwise_cpu_math_fsum_float64",
        "selection": "unique_maximum_minimum_squared_distance",
        "distance_dtype": "float64",
        "tie_policy": "reject_ambiguous_maximizers_no_index_or_axis_tiebreak",
        "ambiguity_rtol_squared_cloud_radius": AMBIGUITY_RTOL,
        "rng_consumption": False,
        "gradient_through_geometry": False,
        "scope": "evaluation_only_training_randperm_unchanged",
        "rigid_motion_covariance": "conditional_on_numerically_separated_maximizers",
    }


@torch.no_grad()
def geometry_fps_indices(pos, count):
    """Select ordered, device-local int64 indices using only ``pos``.

The requested number is clamped to N, as in the legacy adapter. Distances use
direct float64 subtraction. Work is O(N * count) and storage is O(N); positions
are copied once to CPU for an accurately summed, order-independent centroid.
No random generator or target fields are accessed and inputs are not modified.

At each selection step, the two largest unselected scores must differ by more
than ``AMBIGUITY_RTOL * squared_cloud_radius``. Degenerate or ambiguous clouds
raise instead of silently choosing a point based on its row or coordinate axes.
The fixed tolerance guards numerical ambiguity in float64 distance evaluation;
it does not certify stability under arbitrary rounded coordinate transforms.
"""
    if (not isinstance(pos, torch.Tensor) or pos.ndim != 2 or pos.shape[1] != 3
            or len(pos) == 0 or not pos.is_floating_point()):
        raise ValueError("pos must be a nonempty floating tensor of shape (N, 3)")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("count must be a positive integer")
    if not torch.isfinite(pos).all():
        raise ValueError("pos must contain only finite coordinates")
    count = min(count, len(pos))
    if len(pos) == 1:
        return torch.zeros(1, dtype=torch.long, device=pos.device)

    points = pos.detach().to(dtype=torch.float64)
    # fsum tracks partial sums rather than accumulating in input row order.
    # It also avoids defining a geometric starting point by a Cartesian axis.
    rows = points.cpu().tolist()
    try:
        centroid = points.new_tensor([
            math.fsum(row[axis] for row in rows) / len(rows) for axis in range(3)
        ])
    except OverflowError as exc:
        raise ValueError("centroid sum overflows float64") from exc
    scores = (points - centroid).square().sum(dim=-1)
    if not torch.isfinite(scores).all():
        raise ValueError("squared coordinate distances overflow float64")
    radius_squared = float(scores.max())
    if radius_squared <= 0:
        raise AmbiguousAnchorSelection("Cloud has zero representable squared radius")
    tolerance = AMBIGUITY_RTOL * radius_squared
    selected = torch.empty(count, dtype=torch.long, device=pos.device)
    remaining = torch.ones(len(pos), dtype=torch.bool, device=pos.device)
    nearest_squared = torch.full_like(scores, float("inf"))
    for step in range(count):
        available = scores.masked_fill(~remaining, -float("inf"))
        if int(len(pos) - step) == 1:
            index = available.argmax()
        else:
            top = available.topk(2, largest=True, sorted=True)
            margin = float(top.values[0] - top.values[1])
            if margin <= tolerance:
                raise AmbiguousAnchorSelection(
                    f"Ambiguous geometry FPS step {step}: maximum score gap {margin:.17g} "
                    f"<= {tolerance:.17g} (relative tolerance {AMBIGUITY_RTOL:.17g}); "
                    "no row-index or coordinate-axis tie breaking is allowed"
                )
            index = top.indices[0]
        selected[step] = index
        remaining[index] = False
        if step + 1 < count:
            distance_squared = (points - points[index]).square().sum(dim=-1)
            if not torch.isfinite(distance_squared).all():
                raise ValueError("squared coordinate distances overflow float64")
            torch.minimum(nearest_squared, distance_squared, out=nearest_squared)
            scores = nearest_squared
    return selected
