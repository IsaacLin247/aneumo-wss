"""Re-evaluate a saved overfit checkpoint with the current (honest vector) metrics.
  python scripts/eval_ckpt.py --sample 1_m0.0035 --models transolver deeponet
"""
import argparse, os, sys, json
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.dataset import Normalizer, load_sample, build_tensors  # noqa
from src.train_dd import _metrics  # noqa
from src.models import build_model  # noqa


def eval_run(run_dir, sample_name, device="cuda"):
    ck = torch.load(os.path.join(run_dir, "ckpt.pt"), map_location=device,
                    weights_only=False)
    ns = ck["norm"]
    norm = Normalizer()
    norm.coord_mu = np.array(ns["coord_mu"]); norm.coord_sd = np.array(ns["coord_sd"])
    norm.v_sd = ns["v_sd"]; norm.p_mu = ns["p_mu"]; norm.p_sd = ns["p_sd"]
    norm.wss_sd = ns["wss_sd"]
    sample = load_sample(os.path.join(ROOT, "working_set", f"{sample_name}.npz"))
    batch = build_tensors(sample, norm, device=device)
    model = build_model(ck["cfg"], batch["feat"].shape[1]).to(device)
    model.load_state_dict(ck["model"])
    return _metrics(model, batch, norm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="1_m0.0035")
    ap.add_argument("--models", nargs="+", default=["transolver", "deeponet"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = {}
    for m in args.models:
        rd = os.path.join(ROOT, "runs", f"overfit_{m}_{args.sample}")
        met = eval_run(rd, args.sample, args.device)
        out[m] = {k: round(float(v), 5) for k, v in met.items()}
        print(f"{m}: vel(vector) {out[m]['vel']:.4f}  vel(|v|) {out[m]['vel_mag']:.4f}  "
              f"p {out[m]['p']:.4f}  wss {out[m]['wss']:.4f}")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
