"""Manifest-verified training with validation-selected checkpoints and opt-in final testing.

Historical two-way splits are accepted only by load_split_samples for old evaluators.
New training requires a frozen train/validation/test benchmark manifest.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from decimal import Decimal

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import load_benchmark
from src.constants import RHO_BLOOD, MU_BLOOD, FLUID_PROVENANCE
from src.dataset import load_sample, Normalizer, build_tensors
from src.models import build_model, forward_model
from src.train_gen import train_generalization

WS = str(ROOT / "working_set")


def load_split_samples(n_train_geom=0, split_file=None, with_eig=False):
    """Strict legacy loader for historical evaluators; not used for new training."""
    with open(split_file or os.path.join(WS, "split.json")) as handle:
        split = json.load(handle)
    for key in ("train_cases", "test_cases", "conds"):
        values = [str(x) for x in split[key]]
        if not values or len(set(values)) != len(values):
            raise ValueError(f"Legacy split has empty or duplicate {key}")
    if set(map(str, split["train_cases"])) & set(map(str, split["test_cases"])):
        raise ValueError("Legacy split has overlapping train/test cases")
    def samples_for(cases):
        paths = [Path(WS) / f"{c}_m{m}.npz" for c in cases for m in split["conds"]]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError("Missing listed samples: " + ", ".join(missing))
        return [load_sample(p, with_eig=with_eig) for p in paths]
    train_cases = split["train_cases"][:n_train_geom] if n_train_geom else split["train_cases"]
    return dict(split, train_cases=train_cases), samples_for(train_cases), samples_for(split["test_cases"])


def samples_from_manifest(manifest, partition, with_eig=False, condition=None):
    samples = []
    for row in manifest["rows"]:
        if row["partition"] != partition:
            continue
        if condition is not None and Decimal(row["condition"]) != Decimal(condition):
            continue
        sample = load_sample(row["path"], with_eig=with_eig, expected_sha256=row["sha256"])
        sample.update({key: row.get(key) for key in (
            "parent_id", "group_id", "partition", "ancestry_status", "ancestry_evidence",
        )})
        sample["source_sha256"] = row["sha256"]
        samples.append(sample)
    return samples


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True, help="Frozen three-way benchmark manifest")
    ap.add_argument("--config", help="Optional YAML configuration; model defaults otherwise")
    ap.add_argument("--model", choices=["transolver", "deeponet", "abgatr"], default="transolver")
    ap.add_argument("--targets", choices=["velocity", "all"], default="velocity")
    ap.add_argument("--condition", help="Explicit single flow for a geometry-only pilot, e.g. 0.001")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--iters", type=int, default=60000)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-sensors", type=int, default=4096, help="Training interior points; 0=all")
    ap.add_argument("--input-context", choices=["sampled", "full"],
                    help="Model input cloud; full keeps all geometry and samples only supervised points")
    ap.add_argument("--centroid-mode", choices=["sampled", "fixed"],
                    help="Center on sampled loss points or the complete geometry")
    ap.add_argument("--cache-geometry", action="store_true", help="Cache checked geometry-only features")
    ap.add_argument("--report-last", action="store_true", help="Also report final checkpoint train/validation errors")
    ap.add_argument("--boundary-features", action="store_true")
    ap.add_argument("--aug", action="store_true", help="SO(3) rotations; jitter off by default")
    ap.add_argument("--jitter-frac", type=float, default=0.0)
    ap.add_argument("--sdf", action="store_true", help="Unsigned nearest-wall-vertex distance")
    ap.add_argument("--eig", action="store_true")
    ap.add_argument("--frame", choices=["global", "center", "centerscale"], default="center")
    ap.add_argument("--field-norm", choices=["global", "persample"], default="global")
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--slices", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--fourier", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--nearwall", type=float, default=0.0)
    ap.add_argument("--wss-weight", type=float, default=1.0)
    ap.add_argument("--wss-loss", choices=["mse", "relweight"], default="mse")
    ap.add_argument("--wss-relw0", type=float, default=0.2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--phys-weight", type=float, default=0.0)
    ap.add_argument("--phys-cont-weight", type=float, default=1.0)
    ap.add_argument("--phys-dw-min", type=float, default=6e-4)
    ap.add_argument("--phys-ncoll", type=int, default=2000)
    ap.add_argument("--phys-k", type=int, default=32)
    ap.add_argument("--rho", type=float, default=RHO_BLOOD)
    ap.add_argument("--mu", type=float, default=MU_BLOOD)
    ap.add_argument("--fluid-provenance", default=FLUID_PROVENANCE)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--evaluate-test", action="store_true", help="One final evaluation after model selection")
    ap.add_argument("--tag", help="New run name under runs/; existing directories are refused")
    ap.add_argument("--run-dir", help="Explicit new output directory")
    return ap


def configuration(args):
    with open(args.config or ROOT / "configs" / f"{args.model}.yaml") as handle:
        cfg = yaml.safe_load(handle)
    cfg["model"]["kind"] = args.model
    cfg.update(device=args.device, seed=args.seed)
    m, t = cfg["model"], cfg["train"]
    for name, value in (("hidden", args.hidden), ("layers", args.layers), ("slice_num", args.slices)):
        if value is not None:
            m[name] = value
    m.update(use_sdf=args.sdf, use_eig=args.eig, frame=args.frame, dropout=args.dropout,
             use_boundary=args.boundary_features or args.model == "abgatr")
    if args.fourier:
        m["fourier"] = {"enabled": True, "n_freq": 64, "sigma": args.fourier}
    if args.lr is not None:
        t["lr"] = args.lr
    t.update(targets=args.targets, iters=args.iters, eval_every=args.eval_every,
             log_every=args.log_every, field_norm=args.field_norm, warmup=args.warmup,
             grad_clip=args.grad_clip, weight_decay=args.weight_decay,
             nearwall_weight=args.nearwall, wss_weight=args.wss_weight,
             wss_loss=args.wss_loss, wss_relw0=args.wss_relw0, amp=args.amp)
    context_requested = (args.input_context is not None or args.centroid_mode is not None
                         or args.cache_geometry)
    if context_requested:
        if args.targets != "velocity" or args.frame != "center" or args.aug or args.phys_weight:
            raise ValueError("Context controls require velocity targets, centered coordinates, "
                             "no geometric augmentation and no physics loss")
        t.update(input_context=args.input_context or "sampled",
                 centroid_mode=args.centroid_mode or "sampled",
                 geometry_cache=args.cache_geometry)
    if args.report_last:
        t["report_last"] = True
    cfg["augment"] = {"enabled": args.aug, "rotate": args.aug, "reflect": False,
                      "jitter_frac": args.jitter_frac, "translate": 0.0,
                      "n_sensors": args.n_sensors}
    cfg["fluid"] = {"rho": args.rho, "mu": args.mu, "provenance": args.fluid_provenance}
    cfg["physics"] = {"weight": args.phys_weight, "cont_weight": args.phys_cont_weight,
                      "dw_min": args.phys_dw_min, "n_coll": args.phys_ncoll, "k": args.phys_k}
    if min(args.iters, args.eval_every, args.log_every) <= 0 or args.n_sensors < 0:
        raise ValueError("Iterations/evaluation/log intervals must be positive; sensors nonnegative")
    if not np.isfinite([args.rho, args.mu]).all() or min(args.rho, args.mu) <= 0:
        raise ValueError("rho and mu must be finite and positive")
    if args.rho != RHO_BLOOD or args.mu != MU_BLOOD:
        raise ValueError("Stored Reynolds numbers use legacy fluid constants. Rebuild source metadata "
                         "with independent inlet diameter before overriding rho or mu.")
    nonnegative = [args.phys_weight, args.phys_cont_weight, args.phys_dw_min,
                   args.jitter_frac, args.nearwall, args.grad_clip, args.weight_decay,
                   args.wss_weight]
    if not np.isfinite(nonnegative).all() or min(nonnegative) < 0:
        raise ValueError("Loss weights, tolerances, jitter and regularization must be finite/nonnegative")
    if not np.isfinite(t["lr"]) or t["lr"] <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if args.warmup < 0 or args.warmup > args.iters:
        raise ValueError("Warmup must be between zero and the number of optimizer updates")
    if not np.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError("Dropout must be finite and in [0,1)")
    if args.phys_ncoll <= 0 or args.phys_k <= 0:
        raise ValueError("Physics collocation and neighbor counts must be positive")
    if not np.isfinite(args.wss_relw0) or args.wss_relw0 <= 0:
        raise ValueError("The WSS relative-weight floor must be finite and positive")
    if args.jitter_frac and not args.aug:
        raise ValueError("Nonzero jitter requires --aug; use default zero for rotation-only runs")
    if args.model == "abgatr" and (args.targets != "velocity" or args.sdf or args.eig or args.fourier):
        raise ValueError("AB-GATr supports velocity with its declared boundary features only")
    if args.phys_weight > 0 and (args.targets == "velocity" or args.aug or args.n_sensors):
        raise ValueError("Physics requires --targets all --n-sensors 0 and no augmentation")
    if args.model == "abgatr" and args.frame != "center":
        raise ValueError("AB-GATr uses centered isotropic coordinates; set --frame center")
    from src.train_gen import _context_options
    _context_options(cfg)
    return cfg


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = configuration(args)
    manifest = load_benchmark(args.manifest)
    if args.condition is not None and Decimal(args.condition) not in map(Decimal, manifest["conditions"]):
        raise ValueError(f"Condition {args.condition} is absent from the verified manifest")
    cfg["benchmark"] = {"mode": manifest["mode"], "manifest_path": str(Path(args.manifest).resolve()),
                        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                        "selected_condition": args.condition}
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable here. Use --device cpu for a small diagnostic, or run on a GPU host.")
    train_samples = samples_from_manifest(manifest, "train", args.eig, args.condition)
    val_samples = samples_from_manifest(manifest, "val", args.eig, args.condition)
    if args.preflight:
        norm = Normalizer().fit(train_samples)
        sample = dict(train_samples[0])
        # Exercise the real model/device without implying full-resolution memory readiness.
        for region in ("interior", "wall"):
            idx = np.linspace(0, len(sample[region]) - 1, min(128, len(sample[region])), dtype=int)
            sample[region] = sample[region][idx]
            for suffix in ("source_ids", "canonical_xyz"):
                key = f"{region}_{suffix}"
                if key in sample:
                    sample[key] = sample[key][idx]
            if "eig_" + region in sample:
                sample["eig_" + region] = sample["eig_" + region][idx]
            if region == "wall":
                sample["wall_wss"] = sample["wall_wss"][idx]
        batch = build_tensors(sample, norm, device=args.device,
                              use_sdf=args.sdf, use_eig=args.eig,
                              use_boundary=cfg["model"]["use_boundary"], frame=args.frame,
                              field_norm=args.field_norm, fluid=cfg["fluid"])
        model = build_model(cfg, batch["feat"].shape[1]).to(args.device).eval()
        with torch.no_grad():
            prediction = forward_model(model, batch)
        if prediction.shape != (len(batch["feat"]), 5) or not torch.isfinite(prediction).all():
            raise FloatingPointError("Preflight forward produced malformed/nonfinite output")
        print(json.dumps({"preflight_passed": True, "mode": manifest["mode"],
                          "device": args.device, "forward_nodes": len(batch["feat"]),
                          "scope": "Bounded forward only; full-resolution memory/performance untested",
                          "train_samples": len(train_samples), "val_samples": len(val_samples),
                          "test_evaluation_requested": args.evaluate_test,
                          "parameters": sum(p.numel() for p in model.parameters()),
                          "fluid": cfg["fluid"]}, indent=2))
        return
    if not args.run_dir and not args.tag:
        raise ValueError("Supply --tag or --run-dir; run outputs are never overwritten")
    if args.tag and Path(args.tag).name != args.tag:
        raise ValueError("--tag must be a simple directory name")
    run_dir = Path(args.run_dir) if args.run_dir else ROOT / "runs" / f"gen_{args.tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "loaded_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    loaded_roles = {"train", "val", "test"} if args.evaluate_test else {"train", "val"}
    loaded_rows = [row for row in manifest["rows"] if row["partition"] in loaded_roles and
                   (args.condition is None or Decimal(row["condition"]) == Decimal(args.condition))]
    (run_dir / "loaded_samples.json").write_text(json.dumps(loaded_rows, indent=2) + "\n")
    source_paths = sorted((ROOT / "src").glob("*.py")) + [Path(__file__).resolve()]
    provenance = {"python": platform.python_version(), "torch": torch.__version__,
                  "numpy": np.__version__, "command": sys.argv,
                  "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in source_paths}}
    (run_dir / "source_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    test_samples = samples_from_manifest(manifest, "test", args.eig, args.condition) if args.evaluate_test else None
    _, result = train_generalization(cfg, train_samples, val_samples, str(run_dir), test_samples=test_samples)
    print(json.dumps({"run_dir": str(run_dir),
                      "selection_metric": result["selection_metric"],
                      "selection_score": result["selection_score"],
                      "best_iteration": result["iter"],
                      "test_evaluated": args.evaluate_test}, indent=2))


if __name__ == "__main__":
    main()
