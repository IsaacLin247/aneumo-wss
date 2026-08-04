"""Multi-geometry generalization trainer (Phase D2/D3).

Trains over several geometries and evaluates on HELD-OUT geometries. Supports on-the-fly
physically-valid augmentation (src/augment.py). Reports velocity (full-vector rel-L2),
pressure, and WSS rel-L2, plus distance-to-wall-binned velocity error (near-wall accuracy
is the crux for WSS). Adam + cosine LR, fixed seed, CSV logging, checkpoints.
"""
import csv, os, time
import numpy as np
import torch
from scipy.spatial import cKDTree

from .augment import augment_sample
from .dataset import Normalizer, build_tensors, load_sample, relative_l2
from .models import build_model, n_params


def set_seed(seed=1234):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _eval_one(model, sample, norm, device, n_bins=6, use_sdf=False, frame="global",
              field_norm="global"):
    """rel-L2 (vel vector, p, wss) + distance-to-wall binned |v-vtrue| for one sample.
    Inverts each field with the scales build_tensors used, so it is correct for both
    the global and per-sample field normalizations (rel-L2 is scale-invariant per sample,
    but the pressure offset must be restored)."""
    batch = build_tensors(sample, norm, device=device, use_sdf=use_sdf, frame=frame,
                          field_norm=field_norm)
    out = model(batch["feat"]).cpu().numpy()
    im = batch["interior_mask"].cpu().numpy(); wm = batch["wall_mask"].cpu().numpy()
    vs, poff, ps, ws = batch["scales"]
    v = out[im, :3] * vs; vt = batch["t_v"].cpu().numpy()[im] * vs
    p = out[im, 3] * ps + poff
    pt = batch["t_p"].cpu().numpy()[im] * ps + poff
    wss = out[wm, 4] * ws; wsst = batch["t_wss"].cpu().numpy()[wm] * ws
    m = {"vel": relative_l2(v.reshape(-1), vt.reshape(-1)),
         "p": relative_l2(p, pt), "wss": relative_l2(wss, wsst)}
    # distance-to-wall binned velocity error (physical distance to nearest wall node)
    xi = sample["interior"][:, :3]; xw = sample["wall"][:, :3]
    d = cKDTree(xw).query(xi, k=1)[0]
    edges = np.quantile(d, np.linspace(0, 1, n_bins + 1))
    bins = []
    for b in range(n_bins):
        sel = (d >= edges[b]) & (d <= edges[b + 1] if b == n_bins - 1 else d < edges[b + 1])
        bins.append(relative_l2(v[sel].reshape(-1), vt[sel].reshape(-1))
                    if sel.sum() > 10 else float("nan"))
    m["vel_by_dist"] = bins
    m["dist_edges_mm"] = (edges * 1e3).tolist()
    return m


def evaluate(model, samples, norm, device, use_sdf=False, frame="global",
             field_norm="global"):
    model.eval()
    ms = [_eval_one(model, s, norm, device, use_sdf=use_sdf, frame=frame,
                    field_norm=field_norm) for s in samples]
    model.train()
    agg = {k: float(np.mean([mm[k] for mm in ms])) for k in ("vel", "p", "wss")}
    agg["vel_by_dist"] = np.nanmean([mm["vel_by_dist"] for mm in ms], axis=0).tolist()
    agg["dist_edges_mm"] = np.mean([mm["dist_edges_mm"] for mm in ms], axis=0).tolist()
    return agg


def train_generalization(cfg, train_samples, test_samples, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    device = cfg.get("device", "cuda")
    set_seed(cfg.get("seed", 1234))
    norm = Normalizer().fit(train_samples)              # stats from TRAIN only
    use_sdf = cfg["model"].get("use_sdf", False)
    frame = cfg["model"].get("frame", "global")
    field_norm = cfg["train"].get("field_norm", "global")
    nw_alpha = cfg["train"].get("nearwall_weight", 0.0)   # upweight near-wall interior loss
    nw_d0 = cfg["train"].get("nearwall_d0", 3e-4)          # near-wall length scale [m]
    need_dist = nw_alpha > 0
    in_dim = build_tensors(train_samples[0], norm, device="cpu",
                           use_sdf=use_sdf, frame=frame)["feat"].shape[1]
    model = build_model(cfg, in_dim).to(device)
    npar = n_params(model)
    aug = cfg.get("augment", {})
    extras = [f"frame={frame}", f"fnorm={field_norm}"] + (["sdf"] if use_sdf else []) + \
             ([f"nw{nw_alpha}"] if need_dist else [])
    print(f"[gen] {cfg['model']['kind']} {npar/1e6:.2f}M | {len(train_samples)} train / "
          f"{len(test_samples)} test | aug={'on' if aug.get('enabled') else 'off'}"
          f" | {'+'.join(extras)}")

    t = cfg["train"]; iters = t["iters"]
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"],
                           weight_decay=t.get("weight_decay", 0.0))
    # linear warmup -> cosine decay (warmup + gradient clipping stabilize larger models,
    # which otherwise diverge at LR 1e-3 with no warmup).
    warmup = t.get("warmup", 0)
    lr_min_ratio = t.get("lr_min", 1e-6) / t["lr"]
    def lr_mult(it):
        if warmup and it < warmup:
            return (it + 1) / warmup
        prog = min((it - warmup) / max(iters - warmup, 1), 1.0)
        return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + np.cos(np.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    grad_clip = t.get("grad_clip", 0.0)
    wss_w = t.get("wss_weight", 1.0)
    rng = np.random.default_rng(cfg.get("seed", 1234))

    log = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["iter", "loss", "lr", "tr_vel", "tr_p", "tr_wss",
                 "te_vel", "te_p", "te_wss", "sec"])
    t0 = time.time(); best = {}
    order = np.arange(len(train_samples))
    for it in range(iters + 1):
        s = train_samples[order[it % len(order)]]
        if it % len(order) == 0:
            rng.shuffle(order)
        batch = build_tensors(augment_sample(s, aug, rng), norm, device=device,
                              use_sdf=use_sdf, need_dist=need_dist, frame=frame,
                              field_norm=field_norm)
        out = model(batch["feat"])
        im, wm = batch["interior_mask"], batch["wall_mask"]
        ev = ((out[im, :3] - batch["t_v"][im]) ** 2).sum(1) + \
             (out[im, 3] - batch["t_p"][im]) ** 2
        if need_dist:                                    # upweight near-wall interior nodes
            w = 1.0 + nw_alpha * torch.exp(-batch["dist"][im] / nw_d0)
            loss_int = (w * ev).sum() / w.sum()
        else:
            loss_int = ev.mean()
        loss = loss_int + wss_w * ((out[wm, 4] - batch["t_wss"][wm]) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step(); sched.step()

        if it % t.get("eval_every", 2000) == 0 or it == iters:
            tr = evaluate(model, train_samples[:min(6, len(train_samples))], norm, device,
                          use_sdf, frame, field_norm)
            te = evaluate(model, test_samples, norm, device, use_sdf, frame, field_norm)
            lw.writerow([it, loss.item(), sched.get_last_lr()[0],
                         tr["vel"], tr["p"], tr["wss"], te["vel"], te["p"], te["wss"],
                         round(time.time() - t0, 1)])
            log.flush()
            print(f"  it {it:>6}: loss {loss.item():.3e} | TRAIN vel {tr['vel']:.4f} "
                  f"wss {tr['wss']:.4f} | TEST vel {te['vel']:.4f} p {te['p']:.4f} "
                  f"wss {te['wss']:.4f}", flush=True)
            best = {"train": tr, "test": te, "iter": it}
            torch.save({"model": model.state_dict(), "it": it, "cfg": cfg,
                        "norm": norm.state()}, os.path.join(run_dir, "ckpt.pt"))
    log.close()
    return model, {"params": npar, "wall_s": time.time() - t0, **best,
                   "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9
                                    if device == "cuda" else None)}
