"""Phase D1 — single-sample overfit gate. Train on ONE geometry and drive training
error toward zero. If a model cannot overfit one sample, there is a bug — stop and debug.
Runs Transolver and DeepONet through the identical loader/normalization/metrics.

  python scripts/overfit_gate.py --model transolver --sample 1_m0.0035
  python scripts/overfit_gate.py --model both --iters 8000
"""
import argparse
import json
import os
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.dataset import Normalizer, build_tensors, list_samples, load_sample  # noqa
from src.train_dd import train  # noqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["transolver", "deeponet", "both"],
                    default="both")
    ap.add_argument("--sample", default="1_m0.0035")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    path = os.path.join(ROOT, "working_set", f"{args.sample}.npz")
    if not os.path.exists(path):
        sys.exit(f"no sample {path}; have: "
                 + ", ".join(os.path.basename(p)[:-4] for p in list_samples()))
    sample = load_sample(path)
    norm = Normalizer().fit([sample])           # per-sample normalization (overfit)

    models = ["transolver", "deeponet"] if args.model == "both" else [args.model]
    summary = {}
    for kind in models:
        cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", f"{kind}.yaml")))
        cfg["device"] = args.device
        if args.iters:
            cfg["train"]["iters"] = args.iters
        batch = build_tensors(sample, norm, device=args.device)
        run_dir = os.path.join(ROOT, "runs", f"overfit_{kind}_{args.sample}")
        print(f"\n=== OVERFIT {kind} on {args.sample} "
              f"(Re={sample['Re']:.0f}, {batch['n_interior']} interior + "
              f"{batch['n_wall']} wall) ===")
        _, res = train(cfg, [batch], norm, run_dir)
        summary[kind] = {"params_M": round(res["params"] / 1e6, 2),
                         **res["train_metrics"], "wall_s": round(res["wall_s"], 1),
                         "peak_vram_gb": res.get("peak_vram_gb")}
        json.dump(res, open(os.path.join(run_dir, "result.json"), "w"),
                  indent=2, default=str)

    print("\n=== D1 OVERFIT GATE SUMMARY (train rel-L2) ===")
    print(json.dumps(summary, indent=2))
    for k, v in summary.items():
        ok = v["vel"] < 0.02 and v["wss"] < 0.05
        print(f"  {k}: vel {v['vel']:.4f} (|v| {v.get('vel_mag', float('nan')):.4f}) "
              f"p {v['p']:.4f} wss {v['wss']:.4f} "
              f"({v['params_M']}M) -> {'PASS' if ok else 'CHECK'}")


if __name__ == "__main__":
    main()
