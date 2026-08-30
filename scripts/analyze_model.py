"""Diagnose WHERE a trained model's held-out error concentrates, to guide improvement.

Loads a checkpoint and, per test (and sampled train) geometry x condition, reports:
  - vel / p / WSS rel-L2
  - velocity error vs distance-to-wall bins (near-wall governs WSS)
  - WSS error stratified by WSS magnitude (low-shear sac vs high-shear vessel)
  - correlation of per-sample WSS error with geometry properties (Re, size, #nodes, mean|WSS|)
so we can tell if the ceiling is a few hard geometries, a near-wall failure, a low/high-shear
regime, or a global generalization gap.
"""
import os, sys, json, glob
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scipy.spatial import cKDTree                                              # noqa: E402
from src.dataset import load_sample, Normalizer, build_tensors, relative_l2    # noqa: E402
from src.models import build_model                                            # noqa: E402
WS = os.path.join(ROOT, "working_set")


def restore_norm(state):
    n = Normalizer()
    for k, v in state.items():
        setattr(n, k, np.array(v) if isinstance(v, list) else v)
    return n


@torch.no_grad()
def eval_sample(model, s, norm, dev, use_sdf, frame, fnorm):
    b = build_tensors(s, norm, device=dev, use_sdf=use_sdf, frame=frame, field_norm=fnorm)
    out = model(b["feat"]).cpu().numpy()
    im = b["interior_mask"].cpu().numpy(); wm = b["wall_mask"].cpu().numpy()
    vs, poff, ps, ws = b["scales"]
    v = out[im, :3] * vs; vt = b["t_v"].cpu().numpy()[im] * vs
    wss = out[wm, 4] * ws; wsst = b["t_wss"].cpu().numpy()[wm] * ws
    xi = s["interior"][:, :3]; xw = s["wall"][:, :3]
    dw = cKDTree(xw).query(xi, k=1)[0]
    # near-wall vs far velocity
    nw = dw < np.quantile(dw, 0.25)
    m = {"vel": relative_l2(v.reshape(-1), vt.reshape(-1)),
         "wss": relative_l2(wss, wsst),
         "vel_nearwall": relative_l2(v[nw].reshape(-1), vt[nw].reshape(-1)),
         "wss_med_true": float(np.median(wsst))}
    # WSS error stratified by true-WSS magnitude terciles (sac=low vs vessel=high shear)
    q = np.quantile(wsst, [1/3, 2/3])
    lo, hi = wsst <= q[0], wsst >= q[1]
    m["wss_lowshear"] = relative_l2(wss[lo], wsst[lo])
    m["wss_highshear"] = relative_l2(wss[hi], wsst[hi])
    return m


def main():
    ckpt_path = sys.argv[1] if len(sys.argv) > 1 else "/dev/shm/ckpts/ckpt.pt"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]; norm = restore_norm(ck["norm"])
    use_sdf = cfg["model"].get("use_sdf", False)
    frame = cfg["model"].get("frame", "global")
    fnorm = cfg["train"].get("field_norm", "global")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    split = json.load(open(os.path.join(WS, "split.json")))
    def load(cases):
        out = []
        for c in cases:
            for mm in split["conds"]:
                p = os.path.join(WS, f"{c}_m{mm}.npz")
                if os.path.exists(p):
                    out.append(load_sample(p))
        return out
    test = load(split["test_cases"])
    # in_dim from a built batch
    in_dim = build_tensors(test[0], norm, device="cpu", use_sdf=use_sdf, frame=frame)["feat"].shape[1]
    model = build_model(cfg, in_dim).to(dev); model.load_state_dict(ck["model"]); model.eval()
    print(f"ckpt {ckpt_path} | {cfg['model']['kind']} h{cfg['model'].get('hidden')} "
          f"L{cfg['model'].get('layers')} sdf={use_sdf} frame={frame} fnorm={fnorm} "
          f"| it={ck.get('it')}")

    rows = []
    print(f"\n{'sample':16s} {'Re':>5s} | {'vel':>6s} {'wss':>6s} {'vel_nw':>7s} "
          f"{'wss_lo':>7s} {'wss_hi':>7s}")
    for s in test:
        m = eval_sample(model, s, norm, dev, use_sdf, frame, fnorm)
        m["name"] = s["name"]; m["Re"] = float(s["Re"]); m["m"] = float(s["m"])
        m["diag"] = float(np.linalg.norm(np.ptp(s["interior"][:, :3], axis=0)))
        m["nint"] = len(s["interior"])
        rows.append(m)
        print(f"{s['name']:16s} {m['Re']:5.0f} | {m['vel']*100:5.1f}% {m['wss']*100:5.1f}% "
              f"{m['vel_nearwall']*100:6.1f}% {m['wss_lowshear']*100:6.1f}% {m['wss_highshear']*100:6.1f}%")

    A = {k: np.array([r[k] for r in rows]) for k in
         ("vel", "wss", "vel_nearwall", "wss_lowshear", "wss_highshear", "Re", "m", "diag", "nint")}
    print(f"\n--- test aggregate (n={len(rows)}) ---")
    for k in ("vel", "wss", "vel_nearwall", "wss_lowshear", "wss_highshear"):
        print(f"  {k:14s} mean {A[k].mean()*100:5.1f}%  median {np.median(A[k])*100:5.1f}%  "
              f"min {A[k].min()*100:4.1f}%  max {A[k].max()*100:5.1f}%")
    # which are worst
    order = np.argsort(-A["wss"])
    print("  worst WSS samples:", [f"{rows[i]['name']}({A['wss'][i]*100:.0f}%)" for i in order[:5]])
    # correlations of WSS error with properties
    print("  corr(WSS err, .):", {k: round(float(np.corrcoef(A["wss"], A[k])[0, 1]), 2)
                                    for k in ("Re", "m", "diag", "nint", "wss_lowshear")})
    # per-condition
    print("  by condition m:", {mm: round(float(A["wss"][A["m"] == mm].mean()) * 100, 1)
                                  for mm in sorted(set(A["m"].tolist()))})


if __name__ == "__main__":
    main()
