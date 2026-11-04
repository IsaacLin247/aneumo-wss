"""Data-driven models (Phase C): Transolver (primary) + DeepONet (baseline), one
dispatcher. Both map per-node input features -> per-node output (v1,v2,v3,p,wss).

Transolver: Wu et al., ICML 2024 (thuml/Transolver). Physics-Attention on irregular
meshes — points are softly assigned to `slice_num` learnable slices via a
temperature-softmax; each slice is a weight-normalized average of point features (a
physics-aware token); multi-head attention runs among the tokens; results are broadcast
back to points by the same slice weights. Linear in #points, mesh-agnostic.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=32, slice_num=32, dropout=0.0):
        super().__init__()
        inner = heads * dim_head
        self.heads, self.dim_head, self.scale = heads, dim_head, dim_head ** -0.5
        self.temperature = nn.Parameter(torch.ones(1, heads, 1, 1) * 0.5)
        self.in_x = nn.Linear(dim, inner)
        self.in_fx = nn.Linear(dim, inner)
        self.in_slice = nn.Linear(dim_head, slice_num)
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x):                                 # x: (B, N, C)
        B, N, _ = x.shape
        H, D = self.heads, self.dim_head
        fx = self.in_fx(x).view(B, N, H, D).transpose(1, 2)   # (B,H,N,D)
        xm = self.in_x(x).view(B, N, H, D).transpose(1, 2)
        w = F.softmax(self.in_slice(xm) / self.temperature.clamp_min(0.1), dim=-1)  # (B,H,N,G)
        wsum = w.sum(2)                                        # (B,H,G)
        tok = torch.einsum("bhnd,bhng->bhgd", fx, w) / (wsum[..., None] + 1e-5)  # (B,H,G,D)
        q, k, v = self.to_q(tok), self.to_k(tok), self.to_v(tok)
        attn = F.softmax((q @ k.transpose(-1, -2)) * self.scale, dim=-1)
        out = attn @ v                                        # (B,H,G,D)
        out = torch.einsum("bhgd,bhng->bhnd", out, w)         # deslice -> (B,H,N,D)
        return self.to_out(out.transpose(1, 2).reshape(B, N, H * D))


class Block(nn.Module):
    def __init__(self, dim, heads, dim_head, slice_num, mlp_ratio=2, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = PhysicsAttention(dim, heads, dim_head, slice_num, dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * mlp_ratio), nn.GELU(),
                                 nn.Linear(dim * mlp_ratio, dim))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class FourierFeatures(nn.Module):
    """Random Fourier positional encoding of the first `enc_dims` input channels
    (coordinates): gamma(x)=[cos(2 pi B x), sin(2 pi B x)], B~N(0,sigma^2) fixed.
    Attacks spectral bias so the net can fit high-frequency spatial fields — the biggest
    single fitting lever in the sibling PINN-AAA project."""

    def __init__(self, enc_dims=3, n_freq=64, sigma=2.0):
        super().__init__()
        self.enc_dims = enc_dims
        self.register_buffer("B", torch.randn(enc_dims, n_freq) * sigma)
        self.out_dim = 2 * n_freq

    def forward(self, feat):                    # feat (N, in_dim); encode first enc_dims
        proj = 2.0 * torch.pi * feat[:, :self.enc_dims] @ self.B
        return torch.cat([torch.cos(proj), torch.sin(proj), feat[:, self.enc_dims:]], -1)


class Transolver(nn.Module):
    def __init__(self, in_dim, out_dim=5, hidden=256, heads=8, layers=5,
                 slice_num=32, mlp_ratio=2, dropout=0.0, fourier=None):
        super().__init__()
        dim_head = hidden // heads
        if fourier and fourier.get("enabled"):
            self.pe = FourierFeatures(3, fourier.get("n_freq", 64), fourier.get("sigma", 2.0))
            embed_in = self.pe.out_dim + (in_dim - 3)   # PE(coords) + (sdf?, cond)
        else:
            self.pe = None
            embed_in = in_dim
        self.embed = nn.Sequential(nn.Linear(embed_in, hidden * 2), nn.GELU(),
                                   nn.Linear(hidden * 2, hidden))
        self.blocks = nn.ModuleList(
            Block(hidden, heads, dim_head, slice_num, mlp_ratio, dropout)
            for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, out_dim))
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, feat):                 # feat: (N, in_dim) single cloud
        if self.pe is not None:
            feat = self.pe(feat)
        x = self.embed(feat).unsqueeze(0)    # (1, N, hidden)
        for b in self.blocks:
            x = b(x)
        return self.head(x).squeeze(0)       # (N, out_dim)


class DeepONet(nn.Module):
    """Baseline (their Eq. 22a spirit): trunk over coords x branch over the global
    conditioning scalar, low-rank per output channel. Deliberately geometry-blind at the
    point level — the capacity limit the mentor expects Transolver to beat."""

    def __init__(self, in_dim, out_dim=5, p=128, trunk_hidden=256, trunk_layers=4,
                 branch_hidden=100, branch_layers=3):
        super().__init__()
        self.out_dim, self.p = out_dim, p
        self.coord_dim = in_dim - 1           # last feature is the conditioning scalar
        tl = [nn.Linear(self.coord_dim, trunk_hidden), nn.GELU()]
        for _ in range(trunk_layers - 1):
            tl += [nn.Linear(trunk_hidden, trunk_hidden), nn.GELU()]
        tl += [nn.Linear(trunk_hidden, p * out_dim)]
        self.trunk = nn.Sequential(*tl)
        bl = [nn.Linear(1, branch_hidden), nn.GELU()]
        for _ in range(branch_layers - 1):
            bl += [nn.Linear(branch_hidden, branch_hidden), nn.GELU()]
        bl += [nn.Linear(branch_hidden, p * out_dim)]
        self.branch = nn.Sequential(*bl)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, feat):
        coords, cond = feat[:, :self.coord_dim], feat[:, -1:]
        t = self.trunk(coords).view(-1, self.out_dim, self.p)
        b = self.branch(cond[:1]).view(self.out_dim, self.p)      # global condition
        return (t * b[None]).sum(-1) + self.bias


def build_model(cfg, in_dim):
    m = cfg["model"]
    if m["kind"] == "transolver":
        return Transolver(in_dim, out_dim=m.get("out_dim", 5),
                          hidden=m.get("hidden", 256), heads=m.get("heads", 8),
                          layers=m.get("layers", 5), slice_num=m.get("slice_num", 32),
                          mlp_ratio=m.get("mlp_ratio", 2), dropout=m.get("dropout", 0.0),
                          fourier=m.get("fourier"))
    if m["kind"] == "deeponet":
        return DeepONet(in_dim, out_dim=m.get("out_dim", 5), p=m.get("p", 128),
                        trunk_hidden=m.get("trunk_hidden", 256),
                        trunk_layers=m.get("trunk_layers", 4),
                        branch_hidden=m.get("branch_hidden", 100),
                        branch_layers=m.get("branch_layers", 3))
    if m["kind"] == "abgatr":
        from .abgatr_adapter import ABGATrAdapter
        options = {k: m[k] for k in (
            "num_scalars", "num_vectors", "d_model", "num_attn_heads", "blocks",
            "num_surface_blocks", "num_volume_blocks", "surface_anchors", "volume_anchors",
            "pooling_radius", "pooling_mode", "pooling_neighbors", "dropout", "cpu_dense_attention",
            "eval_anchor_policy",
        ) if k in m}
        return ABGATrAdapter(task=cfg.get("train", {}).get("targets", "velocity"), **options)
    raise ValueError(m["kind"])


def forward_model(model, batch):
    """Preserve tensor-only baselines while supporting geometric batch adapters."""
    return model(batch) if getattr(model, "accepts_batch", False) else model(batch["feat"])


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
