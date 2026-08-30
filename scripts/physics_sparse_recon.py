"""Physics-constrained reconstruction from sparse data (Phase F4).

The clinical motivation for a physics loss: given only a HANDFUL of interior velocity samples
(e.g. sparse 4D-flow MRI) on a known geometry, reconstruct the DENSE velocity field -- and
hence near-wall gradients / WSS. With few samples the data term is under-determined between
points; the steady-NS residual is the regularizer that should make the interpolation physical.

Experiment (single geometry, isolates the physics effect): supervise velocity on K random
interior points only; the model predicts ALL interior nodes; the NS-residual loss acts on the
resolved-interior collocation (F2/F3). We compare physics-OFF vs physics-ON on the held-out
reconstruction: dense velocity rel-L2 over ALL interior nodes, and the near-wall bin (which
governs WSS). If physics helps, ON beats OFF, and more so as K shrinks.
"""
import argparse, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scipy.spatial import cKDTree                                             # noqa: E402
from src.dataset import load_sample, list_samples, Normalizer, build_tensors, relative_l2  # noqa: E402
from src.train_gen import _phys_stencils, _sample_UD, set_seed               # noqa: E402
from src.physics import ns_residual_torch                                    # noqa: E402
from src.models import build_model                                           # noqa: E402


def run_once(sample, norm, phys_w, K, iters, device, phys_cfg, hidden, layers, seed=0):
    set_seed(seed)
    cfg = {"model": {"kind": "transolver", "hidden": hidden, "layers": layers, "slice_num": 32,
                     "use_sdf": True, "fourier": {"enabled": True, "n_freq": 64, "sigma": 2.0},
                     "frame": "global"}}
    batch = build_tensors(sample, norm, device=device, use_sdf=True, frame="global",
                          field_norm="persample")
    in_dim = batch["feat"].shape[1]
    model = build_model(cfg, in_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4)
    warm = 500
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else
        1e-3 + (1 - 1e-3) * 0.5 * (1 + np.cos(np.pi * min((it - warm) / max(iters - warm, 1), 1))))

    im = batch["interior_mask"]
    ni = int(im.sum())
    tv = batch["t_v"][im]                       # (ni,3) normalized target velocity
    rng = np.random.default_rng(seed)
    sup = torch.as_tensor(rng.choice(ni, min(K, ni), replace=False), device=device)  # supervised idx

    st = _phys_stencils(sample, phys_cfg, device, {})
    vs, poff, ps, ws = batch["scales"]

    for it in range(iters + 1):
        out = model(batch["feat"])
        oi = out[im]                            # (ni, C) interior predictions
        data = ((oi[sup, :3] - tv[sup]) ** 2).sum(1).mean()
        loss = data
        if phys_w > 0:
            v_phys = oi[:, :3] * vs
            p_phys = oi[:, 3] * ps
            mom, cont = ns_residual_torch(v_phys, p_phys, st["idx"], st["Wg"], st["Wl"], nu=st["nu"])
            phys = ((mom / st["accel"]) ** 2).sum(1).mean() + ((cont / st["strain"]) ** 2).mean()
            loss = loss + phys_w * phys
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()

    # dense held-out reconstruction (ALL interior nodes, physical units)
    model.eval()
    with torch.no_grad():
        oi = model(batch["feat"])[im].cpu().numpy()
    v_pred = oi[:, :3] * vs
    v_true = tv.cpu().numpy() * vs
    dense = relative_l2(v_pred.reshape(-1), v_true.reshape(-1))
    # near-wall bin (governs WSS)
    xi = sample["interior"][:, :3]
    dw = cKDTree(sample["wall"][:, :3]).query(xi, k=1)[0]
    nw = dw < np.quantile(dw, 0.25)
    nearwall = relative_l2(v_pred[nw].reshape(-1), v_true[nw].reshape(-1))
    return dense, nearwall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--phys-weight", type=float, default=3.0)
    ap.add_argument("--sensors", type=int, nargs="+", default=[2000, 500, 200])
    ap.add_argument("--sample", type=int, default=0, help="index into working set")
    args = ap.parse_args()

    s = load_sample(list_samples()[args.sample])
    norm = Normalizer().fit([s])
    U, D = _sample_UD(s)
    phys_cfg = {"weight": 0, "cont_weight": 1.0, "dw_min": 6e-4, "n_coll": 2000, "k": 32}
    print(f"F4 sparse reconstruction on {s['name']}  Re={s['Re']:.0f} U={U:.3f} D={D*1e3:.2f}mm "
          f"interior={len(s['interior'])}\n")
    print(f"{'K sensors':>10s} | {'dense vel rel-L2':>26s} | {'near-wall vel rel-L2':>26s}")
    print(f"{'':>10s} | {'phys OFF':>12s} {'phys ON':>12s} | {'phys OFF':>12s} {'phys ON':>12s}")
    for K in args.sensors:
        d_off, nw_off = run_once(s, norm, 0.0, K, args.iters, args.device, phys_cfg,
                                 args.hidden, args.layers)
        d_on, nw_on = run_once(s, norm, args.phys_weight, K, args.iters, args.device, phys_cfg,
                               args.hidden, args.layers)
        star_d = "  <-- physics helps" if d_on < d_off else ""
        print(f"{K:>10d} | {d_off*100:11.2f}% {d_on*100:11.2f}% | "
              f"{nw_off*100:11.2f}% {nw_on*100:11.2f}%{star_d}")


if __name__ == "__main__":
    main()
