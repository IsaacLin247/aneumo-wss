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
from .dataset import Normalizer, build_tensors, load_sample, relative_l2, RHO_BLOOD
from .models import build_model, n_params
from .physics import precompute_stencils, ns_residual_torch


def set_seed(seed=1234):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sample_UD(sample):
    """Per-sample velocity/length scales for non-dimensionalization: U = mean inlet speed,
    D = implied hydraulic diameter from Re = rho U D / mu."""
    U = float(np.linalg.norm(sample["inlet"][:, 4:7], axis=1).mean()) + 1e-9
    D = float(sample["Re"]) * float(sample["m"]) / (RHO_BLOOD * U)
    return U, D


def _phys_stencils(sample, cfg_phys, device, cache):
    """Lazily build + cache per-sample NS-residual stencils as device tensors."""
    key = sample["name"]
    if key not in cache:
        U, D = _sample_UD(sample)
        s = precompute_stencils(sample["interior"][:, :3], sample["wall"][:, :3], U, D,
                                k=cfg_phys.get("k", 32), n_coll=cfg_phys.get("n_coll", 2000),
                                dw_min=cfg_phys.get("dw_min", 6e-4), seed=0)
        cache[key] = {
            "idx": torch.as_tensor(s["idx"], device=device),
            "Wg": torch.as_tensor(s["Wg"], device=device),
            "Wl": torch.as_tensor(s["Wl"], device=device),
            "nu": float(sample["m"]) / RHO_BLOOD,
            "accel": s["accel"], "strain": s["strain"]}
    return cache[key]


@torch.no_grad()
def _eval_one(model, sample, norm, device, n_bins=6, use_sdf=False, frame="global",
              field_norm="global", use_eig=False):
    """rel-L2 (vel vector, p, wss) + distance-to-wall binned |v-vtrue| for one sample.
    Inverts each field with the scales build_tensors used, so it is correct for both
    the global and per-sample field normalizations (rel-L2 is scale-invariant per sample,
    but the pressure offset must be restored)."""
    batch = build_tensors(sample, norm, device=device, use_sdf=use_sdf, frame=frame,
                          field_norm=field_norm, use_eig=use_eig)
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
             field_norm="global", use_eig=False):
    model.eval()
    ms = [_eval_one(model, s, norm, device, use_sdf=use_sdf, frame=frame,
                    field_norm=field_norm, use_eig=use_eig) for s in samples]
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
    use_eig = cfg["model"].get("use_eig", False)
    frame = cfg["model"].get("frame", "global")
    field_norm = cfg["train"].get("field_norm", "global")
    nw_alpha = cfg["train"].get("nearwall_weight", 0.0)   # upweight near-wall interior loss
    nw_d0 = cfg["train"].get("nearwall_d0", 3e-4)          # near-wall length scale [m]
    need_dist = nw_alpha > 0
    in_dim = build_tensors(train_samples[0], norm, device="cpu",
                           use_sdf=use_sdf, frame=frame, use_eig=use_eig)["feat"].shape[1]
    model = build_model(cfg, in_dim).to(device)
    npar = n_params(model)
    aug = cfg.get("augment", {})
    extras = [f"frame={frame}", f"fnorm={field_norm}"] + (["sdf"] if use_sdf else []) + \
             (["eig"] if use_eig else []) + \
             ([f"nw{nw_alpha}"] if need_dist else [])
    print(f"[gen] {cfg['model']['kind']} {npar/1e6:.2f}M | {len(train_samples)} train / "
          f"{len(test_samples)} test | aug={'on' if aug.get('enabled') else 'off'}"
          f" | {'+'.join(extras)}")

    t = cfg["train"]; iters = t["iters"]
    # AdamW (decoupled weight decay) — reduces to Adam when weight_decay=0
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"],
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
    wss_loss_mode = t.get("wss_loss", "mse")   # "mse" | "relweight" (upweight low-shear sac)
    wss_relw0 = t.get("wss_relw0", 0.2)         # relative floor in z-scored WSS units (stability)
    # bf16 autocast roughly halves activation memory (needed on 16GB cards: the h512/6L model
    # at ~43k nodes uses ~26GB in fp32). bf16 needs no GradScaler; eval stays fp32.
    amp = bool(t.get("amp", False)) and device == "cuda"
    if amp:
        print("[gen] bf16 autocast ON")
    # physics (NS-residual) loss on the resolved interior (Phase F3)
    phys_cfg = cfg.get("physics", {})
    phys_w = phys_cfg.get("weight", 0.0)
    phys_cont_w = phys_cfg.get("cont_weight", 1.0)
    phys_cache = {}
    if phys_w > 0 and aug.get("enabled"):
        raise ValueError("physics loss + augmentation unsupported: rotated coords would break "
                         "the stencils precomputed on the original geometry.")
    if phys_w > 0:
        print(f"[gen] physics loss ON: weight={phys_w} cont_weight={phys_cont_w} "
              f"k={phys_cfg.get('k',32)} n_coll={phys_cfg.get('n_coll',2000)} "
              f"dw_min={phys_cfg.get('dw_min',6e-4)*1e3:.2f}mm")

    rng = np.random.default_rng(cfg.get("seed", 1234))

    log = open(os.path.join(run_dir, "log.csv"), "w", newline="")
    lw = csv.writer(log)
    lw.writerow(["iter", "loss", "phys", "lr", "tr_vel", "tr_p", "tr_wss",
                 "te_vel", "te_p", "te_wss", "sec"])
    t0 = time.time(); best = {}
    order = np.arange(len(train_samples))
    for it in range(iters + 1):
        s = train_samples[order[it % len(order)]]
        if it % len(order) == 0:
            rng.shuffle(order)
        batch = build_tensors(augment_sample(s, aug, rng), norm, device=device,
                              use_sdf=use_sdf, need_dist=need_dist, frame=frame,
                              field_norm=field_norm, use_eig=use_eig)
        # autocast only the forward (where the activation memory lives); losses + physics
        # stay fp32 via .float() so stencil/relweight numerics are unchanged.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            out = model(batch["feat"])
        out = out.float()
        im, wm = batch["interior_mask"], batch["wall_mask"]
        ev = ((out[im, :3] - batch["t_v"][im]) ** 2).sum(1) + \
             (out[im, 3] - batch["t_p"][im]) ** 2
        if need_dist:                                    # upweight near-wall interior nodes
            w = 1.0 + nw_alpha * torch.exp(-batch["dist"][im] / nw_d0)
            loss_int = (w * ev).sum() / w.sum()
        else:
            loss_int = ev.mean()
        wss_err = (out[wm, 4] - batch["t_wss"][wm]) ** 2
        if wss_loss_mode == "relweight":
            # upweight low-shear (aneurysm sac) wall nodes: weight ~ 1/(|true|+w0), bounded by w0,
            # so the magnitude-dominated MSE no longer neglects the clinically-critical low-WSS sac
            ww = 1.0 / (batch["t_wss"][wm].abs() + wss_relw0)
            wss_loss = (ww * wss_err).sum() / ww.sum()
        else:
            wss_loss = wss_err.mean()
        loss = loss_int + wss_w * wss_loss

        phys_val = 0.0
        if phys_w > 0:
            st = _phys_stencils(s, phys_cfg, device, phys_cache)
            vs, poff, ps, ws = batch["scales"]
            v_phys = out[im, :3] * vs                     # normalized -> physical (m/s)
            p_phys = out[im, 3] * ps                       # physical kinematic p (offset-free)
            mom, cont = ns_residual_torch(v_phys, p_phys, st["idx"], st["Wg"], st["Wl"],
                                          nu=st["nu"])
            mom_nd = mom / st["accel"]                      # non-dimensionalize (Phase E)
            cont_nd = cont / st["strain"]
            phys = (mom_nd ** 2).sum(1).mean() + phys_cont_w * (cont_nd ** 2).mean()
            loss = loss + phys_w * phys
            phys_val = float(phys.detach())

        opt.zero_grad(set_to_none=True); loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step(); sched.step()

        if it % t.get("eval_every", 2000) == 0 or it == iters:
            tr = evaluate(model, train_samples[:min(6, len(train_samples))], norm, device,
                          use_sdf, frame, field_norm, use_eig)
            te = evaluate(model, test_samples, norm, device, use_sdf, frame, field_norm,
                          use_eig)
            lw.writerow([it, loss.item(), phys_val, sched.get_last_lr()[0],
                         tr["vel"], tr["p"], tr["wss"], te["vel"], te["p"], te["wss"],
                         round(time.time() - t0, 1)])
            log.flush()
            pstr = f" phys {phys_val:.3e}" if phys_w > 0 else ""
            print(f"  it {it:>6}: loss {loss.item():.3e}{pstr} | TRAIN vel {tr['vel']:.4f} "
                  f"wss {tr['wss']:.4f} | TEST vel {te['vel']:.4f} p {te['p']:.4f} "
                  f"wss {te['wss']:.4f}", flush=True)
            best = {"train": tr, "test": te, "iter": it}
            # checkpoint to CKPT_DIR (default run_dir); can be pointed at local disk to avoid
            # a hanging network-volume write killing the run. Never let a failed save abort it.
            # per-run subdir so concurrent/sequential runs sharing CKPT_DIR don't clobber
            ckpt_dir = os.environ.get("CKPT_DIR", run_dir)
            if ckpt_dir != run_dir:
                ckpt_dir = os.path.join(ckpt_dir, os.path.basename(run_dir))
            try:
                os.makedirs(ckpt_dir, exist_ok=True)
                torch.save({"model": model.state_dict(), "it": it, "cfg": cfg,
                            "norm": norm.state()}, os.path.join(ckpt_dir, "ckpt.pt"))
            except Exception as e:
                print(f"  [warn] checkpoint save failed ({e}); continuing", flush=True)
    log.close()
    return model, {"params": npar, "wall_s": time.time() - t0, **best,
                   "peak_vram_gb": (torch.cuda.max_memory_allocated() / 1e9
                                    if device == "cuda" else None)}
