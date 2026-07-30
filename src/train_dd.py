"""Data-driven trainer (Phases C/D): Adam + cosine LR, fixed seed, CSV logging,
checkpoints. Loss = MSE on interior (v,p) + wss_weight * MSE on wall WSS, in normalized
space; metrics reported in PHYSICAL units (rel-L2 of |v|, p on interior; WSS on wall).
"""
import csv
import os
import time

import numpy as np
import torch

from .dataset import (Normalizer, build_tensors, list_samples, load_sample,
                      relative_l2)
from .models import build_model, n_params


def set_seed(seed=1234):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _metrics(model, batch, norm):
    model.eval()
    with torch.no_grad():
        out = model(batch["feat"]).cpu().numpy()
    model.train()
    im = batch["interior_mask"].cpu().numpy()
    wm = batch["wall_mask"].cpu().numpy()
    v = out[im, :3] * norm.v_sd
    vt = batch["t_v"].cpu().numpy()[im] * norm.v_sd
    p = out[im, 3] * norm.p_sd + norm.p_mu
    pt = batch["t_p"].cpu().numpy()[im] * norm.p_sd + norm.p_mu
    wss = out[wm, 4] * norm.wss_sd
    wsst = batch["t_wss"].cpu().numpy()[wm] * norm.wss_sd
    return {
        # honest headline: rel-L2 over the full 3-component velocity field (reference
        # Transolver convention); direction-aware, not blind to sign/rotation error.
        "vel": relative_l2(v.reshape(-1), vt.reshape(-1)),
        # magnitude rel-L2 (|v|) kept as a secondary view (brief also asked for it);
        # always <= vel, so never report it alone.
        "vel_mag": relative_l2(np.linalg.norm(v, axis=1), np.linalg.norm(vt, axis=1)),
        "p": relative_l2(p, pt),
        "wss": relative_l2(wss, wsst),
    }


def train(cfg, batches, norm, run_dir, val_batches=None):
    """batches: list of tensor dicts (train). val_batches: optional held-out."""
    os.makedirs(run_dir, exist_ok=True)
    device = cfg.get("device", "cuda")
    set_seed(cfg.get("seed", 1234))
    in_dim = batches[0]["feat"].shape[1]
    model = build_model(cfg, in_dim).to(device)
    npar = n_params(model)
    print(f"[train] {cfg['model']['kind']} params={npar/1e6:.2f}M in_dim={in_dim}")

    t = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"],
                           weight_decay=t.get("weight_decay", 0.0))
    iters = t["iters"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters,
                                                       eta_min=t.get("lr_min", 1e-6))
    wss_w = t.get("wss_weight", 1.0)

    log = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["iter", "loss", "loss_vp", "loss_wss", "lr",
                 "tr_vel", "tr_p", "tr_wss", "va_vel", "va_p", "va_wss", "sec"])
    t0 = time.time()
    best = {}
    for it in range(iters + 1):
        b = batches[it % len(batches)]
        out = model(b["feat"])
        im, wm = b["interior_mask"], b["wall_mask"]
        loss_vp = (((out[im, :3] - b["t_v"][im]) ** 2).mean()
                   + ((out[im, 3] - b["t_p"][im]) ** 2).mean())
        loss_wss = ((out[wm, 4] - b["t_wss"][wm]) ** 2).mean()
        loss = loss_vp + wss_w * loss_wss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step(); sched.step()

        if it % t.get("log_every", 200) == 0 or it == iters:
            trm = _metrics(model, batches[0], norm)
            vam = _metrics(model, val_batches[0], norm) if val_batches else {}
            lw.writerow([it, loss.item(), loss_vp.item(), loss_wss.item(),
                         sched.get_last_lr()[0], trm["vel"], trm["p"], trm["wss"],
                         vam.get("vel", ""), vam.get("p", ""), vam.get("wss", ""),
                         round(time.time() - t0, 1)])
            log.flush()
            print(f"  it {it:>6}: loss {float(loss):.3e} | train vel {trm['vel']:.4f} "
                  f"p {trm['p']:.4f} wss {trm['wss']:.4f}"
                  + (f" | val vel {vam['vel']:.4f} wss {vam['wss']:.4f}" if vam else ""))
            best = trm
        if it > 0 and it % t.get("ckpt_every", 2000) == 0:
            torch.save({"model": model.state_dict(), "it": it, "cfg": cfg,
                        "norm": norm.state()}, os.path.join(run_dir, "ckpt.pt"))
    log.close()
    torch.save({"model": model.state_dict(), "it": iters, "cfg": cfg,
                "norm": norm.state()}, os.path.join(run_dir, "ckpt.pt"))
    return model, {"params": npar, "train_metrics": best,
                   "wall_s": time.time() - t0,
                   "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9
                                    if device == "cuda" else None)}
