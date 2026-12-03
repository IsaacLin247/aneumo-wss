"""Optional adapter to the actual, pinned upstream AB-GATr implementation.

This is a velocity benchmark adapter, not a reproduction of the paper's Aneumo
experiment. Our boundary distances and vector features differ from its geodesic
distances and surface normals. Geometry must already be centered and scaled by
one isotropic, training-fitted length scale; velocity uses one scalar scale.

No target fields are read here. Scalars stay scalars, and geometric vectors use
the upstream projective geometric algebra embedding and vector decoder.
"""
from contextlib import contextmanager
from importlib import metadata
import json
import math
from typing import Mapping
from unittest.mock import patch

import torch
from torch import nn


UPSTREAM_COMMIT = "49acb32083d3389e57dde0f7f82703366c4cba27"
UPSTREAM_URL = "https://github.com/PatRyg99/abgatr"
PINNED_REVISIONS = {
    "abgatr": UPSTREAM_COMMIT,
    "gatr": "6afc26f26b8fcf51136ae8c1d264a36e14b6e497",
    "lab_gatr": "43379fddb7583d5a8527fc3e104b7c11f8f0afb9",
}


def _load_upstream():
    try:
        from abgatr.data import HeteroData, GetRadiusPooling
        from abgatr.models import ABGATr
        import gatr.primitives.attention as attention
    except (ImportError, OSError) as exc:
        raise ImportError(
            "AB-GATr is an optional upstream dependency. Use a separate Python "
            "3.11 environment with the torch 2.5.1/PyG stack documented in "
            "requirements-abgatr.txt, then run scripts/check_abgatr.py. "
            f"Required AB-GATr revision: {UPSTREAM_COMMIT}. "
            f"Original import error: {exc}"
        ) from exc
    # pip VCS installs expose the immutable revision in PEP 610 metadata.
    # Refuse a different revision instead of silently changing the baseline.
    for package, revision in PINNED_REVISIONS.items():
        try:
            direct_url = metadata.distribution(package).read_text("direct_url.json")
            installed = json.loads(direct_url or "{}").get("vcs_info", {}).get("commit_id")
        except metadata.PackageNotFoundError:
            installed = None
        if installed != revision:
            raise RuntimeError(
                f"Cannot verify the {package} source revision. Install the pinned VCS "
                f"requirement in requirements-abgatr.txt; expected {revision}, "
                f"found {installed!r}. Editable/unversioned source is not accepted."
            )
    return HeteroData, GetRadiusPooling, ABGATr, attention


@contextmanager
def _cpu_attention(attention, enabled):
    """Use the same attention with bounded query chunks on CPU.

Upstream dispatches its xFormers mask to CUDA-only kernels. Materializing that
mask below an explicit size bound preserves the operation and allows PyTorch's
CPU SDPA implementation. Large calls partition query rows without dropping keys.
The patch is scoped to this forward pass, restored even when it raises, and
never changes source files. CPU checks must not run concurrently in threads.
"""
    if not enabled:
        yield
        return

    from .cpu_attention import bounded_cpu_sdpa

    with patch.object(attention, "scaled_dot_product_attention", bounded_cpu_sdpa):
        yield


class ABGATrAdapter(nn.Module):
    """One cloud at a time: structured batch -> N x (velocity, zero, zero).

Required batch keys are ``abgatr_pos`` (N,3), ``abgatr_scalars`` (N,F),
``abgatr_vectors`` (N,K,3), and complementary boolean ``interior_mask`` /
``wall_mask``. No Cartesian vector components may enter scalar features.
Pressure and WSS columns are placeholders and must never be scored/trained.
"""
    accepts_batch = True
    supports_coordinate_gradients = False  # Upstream GAEmbedding.embed uses no_grad.
    task = "velocity"

    def __init__(self, num_scalars=6, num_vectors=3, *, d_model=16,
                 num_attn_heads=4, blocks="scscscscs", num_surface_blocks=2,
                 num_volume_blocks=2, surface_anchors=5000, volume_anchors=5000,
                 pooling_radius=1.0, pooling_mode="message_passing", dropout=0.0,
                 task="velocity", cpu_dense_attention=True, pooling_neighbors="upstream",
                 eval_anchor_policy="eval_indices"):
        super().__init__()
        if task != "velocity":
            raise ValueError("The AB-GATr adapter supports task='velocity' only.")
        if num_attn_heads != 4:
            raise ValueError("The pinned upstream scalar RoPE implementation requires 4 attention heads.")
        if not isinstance(d_model, int) or d_model < 4 or d_model % 4:
            raise ValueError("d_model must be a positive multiple of 4, at least 4.")
        if pooling_mode not in {"message_passing", "cross_attention"}:
            raise ValueError("Unsupported AB-GATr pooling_mode.")
        if pooling_neighbors not in {"upstream", "nearest32_radius"}:
            raise ValueError("Unsupported AB-GATr pooling_neighbors policy.")
        if pooling_neighbors != "upstream" and pooling_mode != "message_passing":
            raise ValueError("pooling_neighbors applies only to message_passing pooling.")
        if eval_anchor_policy not in {"eval_indices", "geometry_fps", "source_id_fps_v1"}:
            raise ValueError("Unsupported AB-GATr eval_anchor_policy.")
        if eval_anchor_policy in {"geometry_fps", "source_id_fps_v1"} and pooling_neighbors != "nearest32_radius":
            raise ValueError("eval_anchor_policy requires pooling_neighbors='nearest32_radius'.")
        if not isinstance(num_scalars, int) or num_scalars < 1:
            raise ValueError("num_scalars must be a positive integer.")
        if d_model < num_scalars:
            raise ValueError("d_model must be at least num_scalars for upstream scalar RoPE.")
        if not isinstance(num_vectors, int) or num_vectors < 0:
            raise ValueError("num_vectors must be a nonnegative integer.")
        if not blocks or set(blocks) - {"s", "c"}:
            raise ValueError("blocks must be a nonempty sequence of 's' and 'c'.")
        for name, value in (("surface_anchors", surface_anchors),
                            ("volume_anchors", volume_anchors)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not math.isfinite(pooling_radius) or pooling_radius <= 0:
            raise ValueError("pooling_radius must be positive and finite.")
        HeteroData, GetRadiusPooling, ABGATr, attention = _load_upstream()
        self._data_cls, self._attention = HeteroData, attention
        self.num_scalars, self.num_vectors = num_scalars, num_vectors
        self.surface_anchors, self.volume_anchors = surface_anchors, volume_anchors
        self.cpu_dense_attention = cpu_dense_attention
        self.pooling_mode, self.pooling_radius = pooling_mode, pooling_radius
        self.pooling_neighbors = pooling_neighbors
        self.eval_anchor_policy = eval_anchor_policy
        if eval_anchor_policy == "source_id_fps_v1":
            from .abgatr_anchor_manifest import SourceAnchorCache
            self._source_anchor_cache = SourceAnchorCache()
        if pooling_neighbors == "upstream":
            self._pooler = GetRadiusPooling("surface", "scale0_sampling_index", r=pooling_radius)
        else:
            from .abgatr_pooling import NearestRadiusPooling
            self._pooler = NearestRadiusPooling(
                "surface", "scale0_sampling_index", r=pooling_radius,
                max_neighbors=32, chunk_size=512,
            )
        self.upstream = ABGATr(
            num_surface_input_channels=num_vectors + 1,
            num_volume_input_channels=num_vectors + 1,
            num_surface_input_scalars=num_scalars,
            num_volume_input_scalars=num_scalars,
            num_surface_output_channels=1, num_volume_output_channels=1,
            d_model=d_model, num_attn_heads=num_attn_heads, blocks=blocks,
            num_surface_blocks=num_surface_blocks, num_volume_blocks=num_volume_blocks,
            dropout_probability=dropout, pooling_mode=pooling_mode,
        )

    def provenance(self):
        result = {"implementation": UPSTREAM_URL, "commit": UPSTREAM_COMMIT,
                "dependency_revisions": dict(PINNED_REVISIONS),
                "dependency_versions": {name: metadata.version(name) for name in
                                        ("torch", "numpy", "scipy", "xformers", "gatr",
                                         "lab_gatr", "torch-geometric", "opt_einsum")},
                "task": self.task, "paper_experiment_reproduction": False,
                "pooling_mode": self.pooling_mode,
                "pooling_radius_normalized": self.pooling_radius,
                "cpu_dense_attention": self.cpu_dense_attention,
                "evaluation_anchors": "deterministic evenly spaced point indices",
                "training_anchors": "uniform random point indices"}
        # Keep existing default provenance byte-for-byte compatible at the data
        # level, while recording the separately declared support intervention.
        if self.pooling_neighbors != "upstream":
            result["pooling_neighbors"] = self.pooling_neighbors
            result["pooling_neighbor_policy"] = self._pooler.provenance()
        if self.eval_anchor_policy == "geometry_fps":
            from .abgatr_anchors import geometry_fps_provenance
            result["evaluation_anchors"] = "deterministic geometry-only farthest-point sampling"
            result["eval_anchor_policy"] = self.eval_anchor_policy
            result["evaluation_anchor_policy"] = geometry_fps_provenance()
        elif self.eval_anchor_policy == "source_id_fps_v1":
            from .abgatr_anchor_manifest import source_id_fps_provenance
            result["evaluation_anchors"] = "cached canonical-source FPS mapped by persistent source IDs"
            result["eval_anchor_policy"] = self.eval_anchor_policy
            result["evaluation_anchor_policy"] = source_id_fps_provenance()
        return result

    def _validate_batch(self, batch):
        if not isinstance(batch, Mapping):
            raise TypeError("AB-GATr needs the structured batch, not batch['feat'].")
        required = ("abgatr_pos", "abgatr_scalars", "abgatr_vectors",
                    "interior_mask", "wall_mask")
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"Missing AB-GATr fields {missing}; enable boundary features.")
        pos, scalars, vectors, interior, wall = (batch[key] for key in required)
        if not all(isinstance(x, torch.Tensor) for x in (pos, scalars, vectors, interior, wall)):
            raise TypeError("All AB-GATr batch fields must be tensors.")
        n = len(pos)
        if pos.shape != (n, 3) or scalars.shape != (n, self.num_scalars):
            raise ValueError("AB-GATr position/scalar feature dimensions are incorrect.")
        if vectors.shape != (n, self.num_vectors, 3):
            raise ValueError("AB-GATr vector feature dimensions are incorrect.")
        for mask in (interior, wall):
            if mask.dtype != torch.bool or mask.shape != (n,):
                raise ValueError("AB-GATr masks must be boolean vectors of length N.")
        if any(x.device != pos.device for x in (scalars, vectors, interior, wall)):
            raise ValueError("AB-GATr batch fields must share one device.")
        if not interior.any() or not wall.any() or not torch.equal(interior, ~wall):
            raise ValueError("AB-GATr needs nonempty, complementary interior/wall masks.")
        if any(not x.is_floating_point() or not torch.isfinite(x).all()
               for x in (pos, scalars, vectors)):
            raise ValueError("AB-GATr geometry/features must be finite floating tensors.")
        if (scalars < 0).any():
            raise ValueError("Upstream scalar sine/cosine encoding requires nonnegative features.")
        return pos, scalars, vectors, interior, wall

    def _anchors(self, size, count, device):
        count = min(size, count)
        if self.training:
            return torch.randperm(size, device=device)[:count]
        return torch.linspace(0, size - 1, count, device=device).long()

    def _evaluation_anchors(self, pos, count):
        """Geometry-only selection, kept separate from the legacy RNG path."""
        from .abgatr_anchors import geometry_fps_indices
        return geometry_fps_indices(pos, count)

    def _source_id_anchors(self, batch, mask, count, region, device):
        from .abgatr_anchor_manifest import map_anchor_ids, validate_anchor_record
        ids, canonical = batch.get("abgatr_source_ids"), batch.get("abgatr_canonical_xyz")
        if (not isinstance(ids, torch.Tensor) or ids.dtype != torch.int64
                or ids.shape != mask.shape or ids.device != mask.device
                or not isinstance(canonical, torch.Tensor)
                or canonical.shape != (len(mask), 3) or canonical.device != mask.device
                or not canonical.is_floating_point()):
            raise ValueError("source_id_fps_v1 requires row-aligned source IDs and canonical coordinates")
        region_ids = ids[mask].detach().cpu().numpy()
        region_xyz = canonical[mask].detach().cpu().numpy()
        supplied = batch.get("abgatr_anchor_records")
        if supplied is not None:
            if not isinstance(supplied, Mapping) or region not in supplied:
                raise ValueError("External anchor records must include both volume and surface")
            record = validate_anchor_record(supplied[region], region_xyz, region_ids)
            if record["region"] != region or record["requested_count"] != count:
                raise ValueError("External anchor region/count differs from model configuration")
        else:
            record = self._source_anchor_cache.get(region_xyz, region_ids, count, region=region)
        return torch.as_tensor(map_anchor_ids(region_ids, record), dtype=torch.long, device=device)

    def forward(self, batch):
        pos, scalars, vectors, interior, wall = self._validate_batch(batch)
        stores = {}
        for name, mask, count in (("volume", interior, self.volume_anchors),
                                   ("surface", wall, self.surface_anchors)):
            size = int(mask.sum())
            if not self.training and self.eval_anchor_policy == "geometry_fps":
                anchors = self._evaluation_anchors(pos[mask], count)
            elif not self.training and self.eval_anchor_policy == "source_id_fps_v1":
                anchors = self._source_id_anchors(batch, mask, count, name, pos.device)
            else:
                anchors = self._anchors(size, count, pos.device)
            stores[name] = {"pos": pos[mask], "x": scalars[mask],
                            "x_vecs": vectors[mask],
                            "batch": torch.zeros(size, dtype=torch.long, device=pos.device),
                            "anchors_index": anchors,
                            "query_index": torch.arange(size, device=pos.device)}
        stores["surface"]["scale0_sampling_index"] = stores["surface"]["anchors_index"]
        data = self._data_cls(stores)
        if self.pooling_mode == "message_passing":
            data = self._pooler(data)
        with _cpu_attention(self._attention,
                            enabled=pos.device.type == "cpu" and self.cpu_dense_attention):
            _, _, volume_query_vecs, _, _, _, _, _ = self.upstream(data)
        velocity = pos.new_zeros((len(pos), 3))
        velocity[interior] = volume_query_vecs[:, 0, :]
        return torch.cat((velocity, pos.new_zeros((len(pos), 2))), dim=-1)
