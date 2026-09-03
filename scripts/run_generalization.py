"""Phase D2/D3 — train on train geometries, evaluate on HELD-OUT geometries.
Config-driven; supports the augmentation stack (src/augment.py) via --aug.

  python scripts/run_generalization.py --model transolver --aug --iters 60000 --tag t_aug
  python scripts/run_generalization.py --model transolver --iters 60000 --tag t_base
  python scripts/run_generalization.py --model deeponet --iters 60000 --tag d_base
"""
import argparse, json, os, sys
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.dataset import load_sample                     # noqa
from src.train_gen import train_generalization          # noqa

WS = os.path.join(ROOT, "working_set")


def load_split_samples(n_train_geom=0, split_file=None, with_eig=False):
    """split_file: explicit split path — use it for any experiment whose split matters, so a
    concurrent rebuild of the default split.json can never silently swap the split (this
    happened: a dataset build overwrote split.json between split-write and trainer launch,
    turning a cross-family run into a leaked random split)."""
    split = json.load(open(split_file or os.path.join(WS, "split.json")))
    overlap = set(split["train_cases"]) & set(split["test_cases"])
    assert not overlap, f"split leak: cases in both train and test: {sorted(overlap)}"
    def samples_for(cases):
        out = []
        for c in cases:
            for m in split["conds"]:
                p = os.path.join(WS, f"{c}_m{m}.npz")
                if os.path.exists(p):
                    out.append(load_sample(p, with_eig=with_eig))
        return out
    train_cases = split["train_cases"]
    if n_train_geom:                       # capacity/overfit diagnostic: fit only N shapes
        train_cases = train_cases[:n_train_geom]
        split = dict(split, train_cases=train_cases)
    return split, samples_for(train_cases), samples_for(split["test_cases"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["transolver", "deeponet"], default="transolver")
    ap.add_argument("--aug", action="store_true")
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--n-sensors", type=int, default=0, help="0 = use full interior")
    ap.add_argument("--jitter-frac", type=float, default=0.5)
    ap.add_argument("--sdf", action="store_true", help="add signed-distance-to-wall input feature")
    ap.add_argument("--nearwall", type=float, default=0.0, help="near-wall loss weight alpha")
    ap.add_argument("--n-train-geom", type=int, default=0, help="0=all; N=fit only first N shapes (diagnostic)")
    ap.add_argument("--hidden", type=int, default=0, help="capacity override (0=config)")
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--slices", type=int, default=0)
    ap.add_argument("--frame", choices=["global", "center", "centerscale"], default=None,
                    help="coord frame; default center if --aug else global")
    ap.add_argument("--fourier", type=float, default=0.0, help="Fourier PE sigma (0=off)")
    ap.add_argument("--field-norm", choices=["global", "persample"], default="global",
                    help="persample = per-sample non-dim (v/U, p/U^2, WSS/(rhoU^2/Re))")
    ap.add_argument("--warmup", type=int, default=0, help="LR warmup iters (stabilizes big models)")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=0.0, help="peak LR override (0=config)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="cuda")
    # physics (NS-residual) loss on the resolved interior (Phase F3)
    ap.add_argument("--phys-weight", type=float, default=0.0, help="NS-residual loss weight (0=off)")
    ap.add_argument("--phys-cont-weight", type=float, default=1.0, help="continuity vs momentum")
    ap.add_argument("--phys-dw-min", type=float, default=6e-4, help="min dist-to-wall for collocation [m]")
    ap.add_argument("--phys-ncoll", type=int, default=2000, help="collocation points per sample")
    ap.add_argument("--phys-k", type=int, default=32, help="stencil neighbours")
    # regularization / loss-weighting levers for the generalization gap
    ap.add_argument("--weight-decay", type=float, default=0.0, help="AdamW-style weight decay")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout in Transolver blocks")
    ap.add_argument("--wss-weight", type=float, default=1.0, help="weight on the WSS loss term")
    ap.add_argument("--wss-loss", choices=["mse", "relweight"], default="mse",
                    help="relweight upweights low-shear (sac) wall nodes")
    ap.add_argument("--wss-relw0", type=float, default=0.2, help="relweight floor (z-scored WSS)")
    ap.add_argument("--seed", type=int, default=1234, help="RNG seed (init + data order) for replication")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast forward (16GB cards)")
    ap.add_argument("--split-file", default=None,
                    help="explicit split json (immune to split.json rebuilds)")
    ap.add_argument("--eig", action="store_true",
                    help="invariant local-shape (kNN covariance eigen-ratio) input channels")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", f"{args.model}.yaml")))
    cfg["device"] = args.device
    cfg["seed"] = args.seed
    cfg["train"]["iters"] = args.iters
    cfg["train"]["eval_every"] = max(1000, args.iters // 30)
    cfg["train"]["nearwall_weight"] = args.nearwall
    if args.hidden:  cfg["model"]["hidden"] = args.hidden
    if args.layers:  cfg["model"]["layers"] = args.layers
    if args.slices:  cfg["model"]["slice_num"] = args.slices
    if args.fourier: cfg["model"]["fourier"] = {"enabled": True, "n_freq": 64, "sigma": args.fourier}
    cfg["model"]["use_sdf"] = args.sdf
    cfg["model"]["use_eig"] = args.eig
    cfg["model"]["frame"] = args.frame or ("center" if args.aug else "global")
    cfg["train"]["field_norm"] = args.field_norm
    cfg["train"]["warmup"] = args.warmup
    cfg["train"]["grad_clip"] = args.grad_clip
    cfg["train"]["weight_decay"] = args.weight_decay
    cfg["train"]["wss_weight"] = args.wss_weight
    cfg["train"]["wss_loss"] = args.wss_loss
    cfg["train"]["wss_relw0"] = args.wss_relw0
    cfg["train"]["amp"] = args.amp
    if args.dropout: cfg["model"]["dropout"] = args.dropout
    if args.lr: cfg["train"]["lr"] = args.lr
    cfg["augment"] = {"enabled": bool(args.aug), "rotate": True, "reflect": True,
                      "jitter_frac": args.jitter_frac if args.aug else 0.0,
                      "translate": 0.0, "n_sensors": args.n_sensors}
    if args.phys_weight > 0:
        cfg["physics"] = {"weight": args.phys_weight, "cont_weight": args.phys_cont_weight,
                          "dw_min": args.phys_dw_min, "n_coll": args.phys_ncoll, "k": args.phys_k}

    split, train_s, test_s = load_split_samples(args.n_train_geom, args.split_file, args.eig)
    tag = args.tag or (f"{args.model}" + ("_aug" if args.aug else "_base"))
    run_dir = os.path.join(ROOT, "runs", f"gen_{tag}")
    print(f"=== GENERALIZATION {tag}: train {split['train_cases']} -> "
          f"test {split['test_cases']} ===")
    _, res = train_generalization(cfg, train_s, test_s, run_dir)

    json.dump(res, open(os.path.join(run_dir, "result.json"), "w"),
              indent=2, default=str)
    te = res["test"]
    print(f"\n=== {tag} FINAL (held-out geometries) ===")
    print(f"  test  vel {te['vel']:.4f}  p {te['p']:.4f}  wss {te['wss']:.4f}")
    print(f"  train vel {res['train']['vel']:.4f}  wss {res['train']['wss']:.4f}  "
          f"(gap vel {te['vel']-res['train']['vel']:+.4f})")
    print(f"  vel by distance-to-wall (near->far): "
          f"{[round(x,3) for x in te['vel_by_dist']]}")
    print(f"  dist bin edges mm: {[round(x,3) for x in te['dist_edges_mm']]}")


if __name__ == "__main__":
    main()
