"""Checked, geometry-only features for unchanged point clouds and inlet BCs.

Cache physical quantities before normalization. A selection is always original
interior indices followed by every wall point, in the original wall order.
Coordinates are not centered here: the caller's sampled/full centroid remains
an explicit part of the input protocol. Unknown solution fields are never read.
"""
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.spatial import cKDTree


def _inputs(sample):
    arrays = {}
    for region in ("interior", "wall", "inlet", "outlet"):
        values = np.asarray(sample[region])
        if values.ndim != 2 or not len(values) or values.shape[1] < 3:
            raise ValueError(f"Invalid {region} geometry for feature cache")
        coords = values[:, :3]
        if not np.issubdtype(coords.dtype, np.floating) or not np.isfinite(coords).all():
            raise ValueError(f"Invalid {region} coordinates for feature cache")
        arrays[region] = coords
    inlet = np.asarray(sample["inlet"])
    if inlet.shape[1] < 7 or not np.isfinite(inlet[:, 4:7]).all():
        raise ValueError("Invalid prescribed inlet velocity for feature cache")
    arrays["inlet_velocity"] = inlet[:, 4:7]
    conditions = np.asarray([sample["m"], sample["Re"]], dtype=np.float64)
    if not np.isfinite(conditions).all() or (conditions <= 0).any():
        raise ValueError("Invalid boundary conditions for feature cache")
    arrays["conditions"] = conditions
    return arrays


def _signature(inputs):
    digest = hashlib.sha256()
    for name, array in inputs.items():
        digest.update(name.encode())
        digest.update(array.dtype.str.encode())
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _immutable(array):
    """Bytes-backed arrays cannot be made writable with setflags(write=True)."""
    array = np.asarray(array)
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class GeometryFeatures:
    """Unnormalized physical features, bound to selected geometry and inlet BCs."""
    signature: str
    wall_distance: np.ndarray
    inlet_distance: np.ndarray
    outlet_distance: np.ndarray
    inlet_delta: np.ndarray
    outlet_delta: np.ndarray
    inlet_velocity: np.ndarray

    def validate(self, sample):
        if _signature(_inputs(sample)) != self.signature:
            raise ValueError("Stale geometry features: geometry, point order or inlet BC changed")
        return self


class GeometryFeatureCache:
    """Lazy per-sample cache; reject mutations instead of silently reusing data.

Use get(original_full_sample, indices) for a sampled interior cloud. The cache
does not sample or consume random numbers. A sample name identifies an entry;
unnamed samples use object identity. To intentionally change geometry or BCs,
construct a new cache. Copies with the same name and unchanged inputs are valid.
"""

    def __init__(self):
        self._entries = {}

    def get(self, sample, indices=None):
        inputs = _inputs(sample)
        signature = _signature(inputs)
        key = ("name", str(sample["name"])) if "name" in sample else ("id", id(sample))
        entry = self._entries.get(key)
        if entry is not None and entry[0] != signature:
            raise ValueError("Stale geometry cache: original geometry or inlet BC changed")
        ni = len(inputs["interior"])
        if indices is not None:
            indices = np.asarray(indices)
            if (indices.ndim != 1 or not len(indices)
                    or not np.issubdtype(indices.dtype, np.integer)
                    or (indices < 0).any() or (indices >= ni).any()
                    or len(np.unique(indices)) != len(indices)):
                raise ValueError("Interior indices must be nonempty, unique integers within the original cloud")
            indices = indices.astype(np.intp, copy=False)
        if entry is None:
            xyz = np.concatenate([inputs["interior"], inputs["wall"]])
            features = GeometryFeatures(
                signature=signature,
                # Match the uncached path's precision and operation order.
                wall_distance=_immutable(cKDTree(inputs["wall"]).query(xyz)[0].astype(np.float32)),
                inlet_distance=_immutable(cKDTree(inputs["inlet"]).query(xyz)[0]),
                outlet_distance=_immutable(cKDTree(inputs["outlet"]).query(xyz)[0]),
                inlet_delta=_immutable(xyz - inputs["inlet"].mean(0)),
                outlet_delta=_immutable(xyz - inputs["outlet"].mean(0)),
                inlet_velocity=_immutable(inputs["inlet_velocity"].mean(0)),
            )
            entry = (signature, features)
            self._entries[key] = entry
        features = entry[1]
        if indices is None:
            return features
        selected = np.concatenate([indices, np.arange(ni, ni + len(inputs["wall"]))])
        selected_inputs = dict(inputs, interior=inputs["interior"][indices])
        return GeometryFeatures(
            signature=_signature(selected_inputs),
            wall_distance=_immutable(features.wall_distance[selected]),
            inlet_distance=_immutable(features.inlet_distance[selected]),
            outlet_distance=_immutable(features.outlet_distance[selected]),
            inlet_delta=_immutable(features.inlet_delta[selected]),
            outlet_delta=_immutable(features.outlet_delta[selected]),
            inlet_velocity=features.inlet_velocity,
        )
