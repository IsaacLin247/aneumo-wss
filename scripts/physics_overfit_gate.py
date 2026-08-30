"""Physics overfit gate (Phase F3).

Mentor-mandated gate before scaling the physics track: on a SINGLE geometry, can the model
simultaneously (a) fit the CFD data and (b) reduce its own steady-NS residual toward the
ground-truth floor measured in F2? This validates that the differentiable LSQ residual path
(src/physics.ns_residual_torch on precomputed stencils) actually trains the network, not just
that it runs.

Reports, at each eval: data rel-L2 (vel/p/wss); the MODEL's non-dimensional NS residual on the
resolved-interior collocation set; and the GROUND-TRUTH residual on the same set (the floor).
PASS if the model fits the data (vel < gate) AND its residual is not materially worse than the
GT floor (the physics term is respected, not fighting the data).
"""
import argparse, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.dataset import load_sample, list_samples, Normalizer, build_tensors  # noqa: E402
from src.train_gen import train_generalization, _phys_stencils, _sample_UD    # noqa: E402
from src.physics import ns_residual_np                                        # noqa: E402
from src.models import build_model                                            # noqa: E402


def gt_residual_nd(sample, phys_cfg):
    """Ground-truth non-dimensional NS residual on the collocation set (the floor)."""
    st = _phys_stencils(sample, phys_cfg, "cpu", {})
    I = sample["interior"]
    mom, cont = ns_residual_np(I[:, 4:7], I[:, 3], st["idx"].numpy(),
                               st["Wg"].numpy(), st["Wl"].numpy(), nu=st["nu"])
    return (np.median(np.linalg.norm(mom, axis=1)) / st["accel"],
            np.median(np.abs(cont)) / st["strain"])


def model_residual_nd(model, sample, norm, phys_cfg, device, use_sdf, frame, field_norm):
    """The trained model's non-dimensional NS residual on the same collocation set."""
    model.eval()
    with torch.no_grad():
        batch = build_tensors(sample, norm, device=device, use_sdf=use_sdf, frame=frame,
                              field_norm=field_norm)
        out = model(batch["feat"]).cpu().numpy()
    im = batch["interior_mask"].cpu().numpy()
    vs, poff, ps, ws = batch["scales"]
    v = out[im, :3] * vs
    p = out[im, 3] * ps
    st = _phys_stencils(sample, phys_cfg, "cpu", {})
    mom, cont = ns_residual_np(v, p, st["idx"].numpy(), st["Wg"].numpy(),
                               st["Wl"].numpy(), nu=st["nu"])
    model.train()
    return (np.median(np.linalg.norm(mom, axis=1)) / st["accel"],
            np.median(np.abs(cont)) / st["strain"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=4000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--phys-weight", type=float, default=1.0)
    ap.add_argument("--phys-ncoll", type=int, default=2000)
    ap.add_argument("--n-interior", type=int, default=0, help="subsample interior (0=all)")
    ap.add_argument("--smoke", action="store_true", help="tiny CPU sanity run")
    ap.add_argument("--tag", default="phys_gate")
    args = ap.parse_args()

    if args.smoke:
        args.device, args.iters, args.hidden, args.layers = "cpu", 80, 64, 2
        args.n_interior, args.phys_ncoll = 6000, 800

    s = load_sample(list_samples()[0])
    if args.n_interior:
        sub = np.random.default_rng(0).choice(len(s["interior"]), args.n_interior, replace=False)
        s["interior"] = s["interior"][sub]
    U, D = _sample_UD(s)
    print(f"gate on {s['name']}  Re={s['Re']:.0f} mu={s['m']} U={U:.3f} D={D*1e3:.2f}mm "
          f"interior={len(s['interior'])}")

    phys_cfg = {"weight": args.phys_weight, "cont_weight": 1.0, "dw_min": 6e-4,
                "n_coll": args.phys_ncoll, "k": 32}
    cfg = {"device": args.device, "seed": 0,
           "model": {"kind": "transolver", "hidden": args.hidden, "layers": args.layers,
                     "slice_num": 32 if not args.smoke else 16, "use_sdf": True,
                     "fourier": {"enabled": True, "n_freq": 64 if not args.smoke else 16,
                                 "sigma": 2.0}, "frame": "global"},
           "train": {"iters": args.iters, "lr": 5e-4, "eval_every": max(20, args.iters // 8),
                     "warmup": min(500, args.iters // 8), "grad_clip": 1.0,
                     "field_norm": "persample"},
           "augment": {"enabled": False}, "physics": phys_cfg}

    gt_mom, gt_cont = gt_residual_nd(s, phys_cfg)
    print(f"GROUND-TRUTH residual floor (non-dim): momentum {gt_mom:.4f}  continuity {gt_cont:.4f}\n")

    run_dir = os.path.join(ROOT, "runs", f"gate_{args.tag}")
    model, res = train_generalization(cfg, [s], [s], run_dir)

    norm = Normalizer().fit([s])
    m_mom, m_cont = model_residual_nd(model, s, norm, phys_cfg, args.device, True,
                                      "global", "persample")
    te = res["test"]
    print(f"\n=== GATE RESULT ({s['name']}) ===")
    print(f"data fit:  vel {te['vel']*100:.2f}%   p {te['p']*100:.2f}%   wss {te['wss']*100:.2f}%")
    print(f"NS residual (non-dim, momentum): model {m_mom:.4f}  vs  GT floor {gt_mom:.4f}  "
          f"(ratio {m_mom/gt_mom:.2f})")
    print(f"NS residual (non-dim, continuity): model {m_cont:.4f}  vs  GT floor {gt_cont:.4f}")
    fit_ok = te["vel"] < (0.10 if args.smoke else 0.05)
    phys_ok = m_mom < 2.0 * gt_mom + 0.05
    print(f"\n[gate] data-fit {'PASS' if fit_ok else 'FAIL'} | "
          f"physics-respected {'PASS' if phys_ok else 'FAIL'} "
          f"(model residual within 2x GT floor)")
    sys.exit(0 if (fit_ok and phys_ok) else 1)


if __name__ == "__main__":
    main()
