"""Versioned physical anchor identities for a fixed, verified source point cloud.

Select once on canonical unnormalized coordinates, then map source IDs into the
current row order. Canonical coordinates and IDs must travel with their points
through permutations; rigid transformations change physical coordinates only.
This is a same-source-mesh contract, not an intrinsic selector for arbitrary
remeshing or vertex renumbering. No solution fields or random state are used.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np


POLICY = "source_id_fps_v1"
TIE_RTOL = 1e-10


def source_id_fps_provenance():
    return {
        "policy": POLICY,
        "coordinates": "canonical_unnormalized_source_coordinates",
        "canonical_order": "ascending_persistent_source_id",
        "seed": "farthest_from_componentwise_math_fsum_centroid",
        "selection": "maximum_minimum_squared_distance",
        "tie_policy": "smallest_source_id_within_rtol_times_initial_squared_radius_of_maximum",
        "tie_rtol": TIE_RTOL,
        "distance_dtype": "cpu_float64",
        "cache": "canonical_geometry_hash_region_requested_count",
        "rng_consumption": False,
        "gradient_through_geometry": False,
        "scope": "same_source_mesh_ids_preserved_under_permutation_and_rigid_transform",
        "training_anchors": "unchanged_uniform_random_point_indices",
        "remeshing_invariance": False,
    }


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _array_hash(array, dtype):
    array = np.asarray(array, dtype=dtype)
    return hashlib.sha256(np.asarray(array.shape, dtype="<i8").tobytes()
                          + array.tobytes(order="C")).hexdigest()


def _ids(source_ids):
    ids = np.asarray(source_ids)
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or (ids < 0).any() or (ids > np.iinfo(np.int64).max).any()
            or len(np.unique(ids)) != len(ids)):
        raise ValueError("Source IDs must be nonempty unique nonnegative int64-compatible integers")
    return ids.astype(np.int64, copy=False)


def _canonical(canonical_xyz, source_ids, region):
    if region not in ("volume", "surface"):
        raise ValueError("Anchor region must be volume or surface")
    ids = _ids(source_ids)
    points = np.asarray(canonical_xyz)
    if (points.shape != (len(ids), 3) or points.dtype.kind != "f"
            or not np.isfinite(points).all()):
        raise ValueError("Canonical coordinates must be finite floating (N,3), aligned with IDs")
    order = np.argsort(ids, kind="stable")
    ids = ids[order]
    points = points[order].astype(np.float64)
    if not np.isfinite(points).all():
        raise ValueError("Canonical coordinates overflow float64")
    identity = {
        "region": region, "n_points": len(ids),
        "canonical_source_ids_sha256": _array_hash(ids, "<i8"),
        "canonical_coordinates_sha256": _array_hash(points, "<f8"),
    }
    identity["canonical_geometry_sha256"] = _json_hash(identity)
    return points, ids, identity


def _count(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError("Anchor count must be a positive integer")
    return int(value)


def _build(points, ids, identity, count):
    count = _count(count)
    try:
        centroid = np.asarray([math.fsum(points[:, axis]) / len(points)
                               for axis in range(3)])
    except OverflowError as exc:
        raise ValueError("Canonical centroid overflows float64") from exc
    with np.errstate(over="ignore", invalid="ignore"):
        scores = np.square(points - centroid).sum(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Canonical squared distances overflow float64")
    radius_squared = float(scores.max())
    tolerance = TIE_RTOL * radius_squared
    remaining = np.ones(len(ids), dtype=bool)
    nearest = np.full(len(ids), np.inf)
    chosen, tie_steps = [], 0
    for step in range(min(count, len(ids))):
        maximum = float(scores[remaining].max())
        # The array is sorted by persistent ID, so the first eligible candidate
        # is stable even for exact symmetries, duplicate positions or zero radius.
        candidates = np.flatnonzero(remaining & (scores >= maximum - tolerance))
        index = int(candidates[0])
        tie_steps += int(len(candidates) > 1)
        chosen.append(int(ids[index]))
        remaining[index] = False
        if step + 1 < min(count, len(ids)):
            with np.errstate(over="ignore", invalid="ignore"):
                distances = np.square(points - points[index]).sum(axis=1)
            if not np.isfinite(distances).all():
                raise ValueError("Canonical squared distances overflow float64")
            np.minimum(nearest, distances, out=nearest)
            scores = nearest
    record = {
        "schema_version": 1, "kind": "abgatr_source_anchor_record",
        "policy": POLICY, "policy_provenance": source_id_fps_provenance(),
        **identity, "requested_count": count, "selected_count": len(chosen),
        "selected_source_ids": chosen,
        "selected_source_ids_sha256": _array_hash(chosen, "<i8"),
        "initial_squared_radius": radius_squared,
        "tie_tolerance_squared_distance": tolerance, "tie_steps": tie_steps,
    }
    record["record_sha256"] = _json_hash(record)
    return record


def build_anchor_record(canonical_xyz, source_ids, count, *, region):
    """Build JSON-serializable evidence, without changing inputs or RNG state."""
    points, ids, identity = _canonical(canonical_xyz, source_ids, region)
    return _build(points, ids, identity, count)


def _verify_record(record):
    if (not isinstance(record, dict) or record.get("schema_version") != 1
            or record.get("kind") != "abgatr_source_anchor_record"
            or record.get("policy") != POLICY
            or record.get("policy_provenance") != source_id_fps_provenance()):
        raise ValueError("Unsupported source-anchor record or policy")
    unsigned = {key: value for key, value in record.items() if key != "record_sha256"}
    if record.get("record_sha256") != _json_hash(unsigned):
        raise ValueError("Source-anchor record checksum mismatch")
    chosen = _ids(record.get("selected_source_ids"))
    requested = _count(record.get("requested_count"))
    n_points = _count(record.get("n_points"))
    if (record.get("selected_count") != len(chosen)
            or len(chosen) != min(requested, n_points)
            or record.get("selected_source_ids_sha256") != _array_hash(chosen, "<i8")):
        raise ValueError("Invalid selected source-anchor IDs or count")
    return chosen


def map_anchor_ids(current_source_ids, record):
    """Map frozen physical anchors into rows; reject changed/truncated ID sets.

The record's enclosing experiment manifest must bind its expected checksum.
This checksum detects corruption; it does not authenticate a record's author.
"""
    chosen = _verify_record(record)
    ids = _ids(current_source_ids)
    order = np.argsort(ids, kind="stable")
    ordered_ids = ids[order]
    if (len(ids) != record["n_points"]
            or _array_hash(ordered_ids, "<i8") != record["canonical_source_ids_sha256"]):
        raise ValueError("Current source-ID set differs from the canonical anchor cloud")
    locations = np.searchsorted(ordered_ids, chosen)
    if (locations >= len(ids)).any() or not np.array_equal(ordered_ids[locations], chosen):
        raise ValueError("Selected source-anchor IDs are missing from the current cloud")
    return order[locations].astype(np.int64)


def validate_anchor_record(record, canonical_xyz, source_ids):
    """Verify record integrity and canonical geometry binding; return the record."""
    _verify_record(record)
    _, _, identity = _canonical(canonical_xyz, source_ids, record.get("region"))
    if any(record.get(key) != value for key, value in identity.items()):
        raise ValueError("Source-anchor record differs from canonical geometry")
    map_anchor_ids(source_ids, record)
    return record


class SourceAnchorCache:
    """In-memory JSON cache keyed by geometry/IDs, region and requested count.

Records returned to callers are independent copies. Persistence is explicit:
save the returned JSON in the experiment's hash-bound anchor manifest, and use
validate_anchor_record before supplying it to a later evaluation.
"""

    def __init__(self):
        self._records = {}

    def get(self, canonical_xyz, source_ids, count, *, region):
        points, ids, identity = _canonical(canonical_xyz, source_ids, region)
        count = _count(count)
        key = (identity["canonical_geometry_sha256"], count)
        if key not in self._records:
            self._records[key] = json.dumps(_build(points, ids, identity, count),
                                            sort_keys=True, allow_nan=False)
        return json.loads(self._records[key])
