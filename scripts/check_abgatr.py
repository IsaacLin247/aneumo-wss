#!/usr/bin/env python3
"""Small forward/backward and rotation check of the real upstream AB-GATr.

Run inside the optional environment: python scripts/check_abgatr.py --device cpu
This is synthetic wiring validation, not a trained accuracy result.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.abgatr_adapter import ABGATrAdapter


def synthetic_batch(device="cpu"):
    generator = torch.Generator().manual_seed(1701)
    pos = torch.randn(36, 3, generator=generator, dtype=torch.float32)
    pos -= pos.mean(dim=0)
    wall = torch.arange(len(pos)) >= 24
    vectors = torch.stack((pos - pos.new_tensor([0., 0., -2.]),
                           pos - pos.new_tensor([0., 0., 2.]),
                           pos.new_tensor([0.1, 0.2, 1.]).expand_as(pos)), dim=1)
    scalars = torch.stack((wall.float(), torch.where(wall, 0., 0.5),
                          vectors[:, 0].norm(dim=-1), vectors[:, 1].norm(dim=-1),
                          torch.ones(len(pos)), torch.ones(len(pos))), dim=1)
    return {"abgatr_pos": pos.to(device), "abgatr_scalars": scalars.to(device),
            "abgatr_vectors": vectors.to(device), "interior_mask": (~wall).to(device),
            "wall_mask": wall.to(device)}


def check(device="cpu", pooling_mode="message_passing"):
    torch.manual_seed(1701)
    torch.set_num_threads(1)
    model = ABGATrAdapter(d_model=8, num_attn_heads=4, blocks="scs",
                         num_surface_blocks=1, num_volume_blocks=1,
                         surface_anchors=8, volume_anchors=8, pooling_radius=10.,
                         pooling_mode=pooling_mode).to(device)
    batch = synthetic_batch(device)
    model.eval()  # Fixed anchors allow a paired equivariance check.
    pred = model(batch)
    if pred.shape != (36, 5) or not torch.isfinite(pred).all():
        raise AssertionError("Upstream forward produced invalid output.")
    if torch.count_nonzero(pred[:, 3:]) or torch.count_nonzero(pred[batch["wall_mask"], :3]):
        raise AssertionError("Velocity-only adapter produced unsupported fields.")
    loss = (pred[batch["interior_mask"], :3] - 0.1).square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise AssertionError("Upstream backward produced missing/nonfinite gradients.")
    if not any(torch.count_nonzero(g) for g in grads):
        raise AssertionError("No nonzero gradient reached the upstream model.")
    angle = torch.tensor(0.71, device=device)
    c, s = angle.cos(), angle.sin()
    axis = torch.tensor([1., 2., 3.], device=device)
    axis = axis / axis.norm()
    x, y, z = axis
    zero = x * 0
    skew = torch.stack((torch.stack((zero, -z, y)),
                        torch.stack((z, zero, -x)),
                        torch.stack((-y, x, zero))))
    rotation = c * torch.eye(3, device=device) + (1 - c) * torch.outer(axis, axis) + s * skew
    rotated = dict(batch)
    rotated["abgatr_pos"] = batch["abgatr_pos"] @ rotation.T
    rotated["abgatr_vectors"] = batch["abgatr_vectors"] @ rotation.T
    with torch.no_grad():
        rotated_prediction = model(rotated)[:, :3]
    expected = pred[:, :3].detach() @ rotation.T
    discrepancy = float(torch.linalg.vector_norm(rotated_prediction - expected)
                        / torch.linalg.vector_norm(expected).clamp_min(1e-8))
    torch.testing.assert_close(rotated_prediction, expected, rtol=2e-4, atol=2e-5)
    return {"status": "passed", "validation": "synthetic forward/backward/rotation",
            "device": device, "torch": torch.__version__, "output_shape": list(pred.shape),
            "rotation_relative_discrepancy": discrepancy,
            "parameters_with_grad": len(grads), "loss": float(loss.detach()),
            "provenance": model.provenance()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pooling-mode", default="message_passing",
                        choices=["message_passing", "cross_attention"])
    args = parser.parse_args()
    try:
        result = check(args.device, args.pooling_mode)
    except (ImportError, OSError, RuntimeError, AssertionError, ValueError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
