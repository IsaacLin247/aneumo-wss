"""Train with validation selection, reloadable artifacts, and one final test pass."""
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from .augment import augment_sample
from .constants import RHO, MU, FLUID_PROVENANCE
from .dataset import Normalizer, build_tensors, relative_l2
from .geometry_cache import GeometryFeatureCache
from .models import build_model, forward_model, n_params
from .physics import precompute_stencils, ns_residual_torch


def set_seed(seed=1234):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _positive(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


def resolve_fluid(fluid=None):
    """SI constants with explicit provenance; mass flow is never viscosity."""
    fluid = dict(fluid or {})
    rho = _positive(fluid.get("rho", RHO), "fluid.rho [kg/m^3]")
    mu = _positive(fluid.get("mu", MU), "fluid.mu [Pa s]")
    explicit = "rho" in fluid or "mu" in fluid
    provenance = fluid.get("provenance", "user-specified; source unverified" if explicit
                           else FLUID_PROVENANCE)
    return {"rho": rho, "mu": mu, "nu": mu / rho,
            "units": {"rho": "kg/m^3", "mu": "Pa s", "nu": "m^2/s"},
            "provenance": provenance}


def _sample_UD(sample, fluid=None):
    """U [m/s] and D [m], with D = Re*mu/(rho*U); m is mass flow."""
    fluid = resolve_fluid(fluid)
    U = _positive(np.linalg.norm(sample["inlet"][:, 4:7], axis=1).mean(),
                  "mean inlet speed")
    Re = _positive(sample["Re"], "Re")
    return U, Re * fluid["mu"] / (fluid["rho"] * U)


def _phys_stencils(sample, cfg_phys, device, cache, fluid=None):
    """Cache stencils for an unchanged full cloud and explicit fluid constants."""
    fluid = resolve_fluid(fluid)
    key = (sample["name"], fluid["rho"], fluid["mu"], str(device))
    if key not in cache:
        U, D = _sample_UD(sample, fluid)
        st = precompute_stencils(
            sample["interior"][:, :3], sample["wall"][:, :3], U, D,
            k=cfg_phys.get("k", 32), n_coll=cfg_phys.get("n_coll", 2000),
            dw_min=cfg_phys.get("dw_min", 6e-4), seed=0)
        cache[key] = {
            "idx": torch.as_tensor(st["idx"], device=device),
            "Wg": torch.as_tensor(st["Wg"], device=device),
            "Wl": torch.as_tensor(st["Wl"], device=device),
            "nu": fluid["nu"], "accel": st["accel"], "strain": st["strain"]}
    return cache[key]


def _targets(targets):
    if targets not in ("velocity", "all"):
        raise ValueError("train.targets must be 'velocity' or 'all'")
    return targets


def _context_options(cfg):
    """Validate opt-in context controls without changing historical call paths."""
    train = cfg.get("train", {})
    keys = ("input_context", "centroid_mode", "geometry_cache")
    options = {"enabled": any(key in train for key in keys),
               "input_context": train.get("input_context", "sampled"),
               "centroid_mode": train.get("centroid_mode", "sampled"),
               "geometry_cache": train.get("geometry_cache", False)}
    if options["input_context"] not in ("sampled", "full"):
        raise ValueError("train.input_context must be 'sampled' or 'full'")
    if options["centroid_mode"] not in ("sampled", "fixed"):
        raise ValueError("train.centroid_mode must be 'sampled' or 'fixed'")
    if not isinstance(options["geometry_cache"], bool):
        raise ValueError("train.geometry_cache must be boolean")
    if options["enabled"]:
        aug = cfg.get("augment", {})
        if (cfg.get("model", {}).get("frame", "global") != "center"
                or train.get("targets", "all") != "velocity"
                or float(cfg.get("physics", {}).get("weight", 0.0)) != 0.0
                or aug.get("enabled", False)
                or aug.get("rotate", False) or aug.get("reflect", False)
                or float(aug.get("jitter_frac", 0.0)) != 0.0
                or float(aug.get("translate", 0.0)) != 0.0):
            raise ValueError("explicit context controls require frame='center', "
                             "velocity-only targets, zero physics, and disabled "
                             "geometric augmentation")
        ns = aug.get("n_sensors", 0)
        if not isinstance(ns, int) or isinstance(ns, bool) or ns < 0:
            raise ValueError("augment.n_sensors must be a nonnegative integer")
    return options


def _tensor_options(cfg):
    model = cfg["model"]
    return {"use_sdf": model.get("use_sdf", False),
            "use_eig": model.get("use_eig", False),
            "use_boundary": model.get("use_boundary", False),
            "frame": model.get("frame", "global"),
            "field_norm": cfg["train"].get("field_norm", "global"),
            "fluid": cfg.get("fluid")}


def prepare_training_batch(sample, norm, cfg, rng, device=None, geometry_cache=None):
    """Return a batch and its ordered original interior supervision indices.

    Explicit context controls hold the loss points fixed while changing input
    density and coordinate center. The sole random draw is exactly the historical
    no-augmentation ``rng.choice(ni, n_sensors, replace=False)`` call. Evaluation
    does not use this helper and always uses every interior point and its center.

    Without any context-control keys, retain the original augmentation path and
    return None for original indices (geometric augmentation may have occurred).
    A caller enabling geometry_cache supplies one persistent GeometryFeatureCache.
    """
    options = _context_options(cfg)
    device = cfg.get("device", "cpu") if device is None else device
    tensor_options = _tensor_options(cfg)
    need_dist = cfg["train"].get("nearwall_weight", 0.0) > 0
    aug = cfg.get("augment", {})
    if not options["enabled"]:
        if geometry_cache is not None:
            raise ValueError("a geometry cache requires explicit context controls")
        training_sample = augment_sample(sample, aug, rng)
        return build_tensors(training_sample, norm, device=device,
                             need_dist=need_dist, **tensor_options), None
    if options["geometry_cache"] != (geometry_cache is not None):
        raise ValueError("supply GeometryFeatureCache exactly when train.geometry_cache is true")
    ni = len(sample["interior"])
    ns = aug.get("n_sensors", 0)
    indices = (rng.choice(ni, ns, replace=False) if ns and ns < ni
               else np.arange(ni, dtype=np.int64))
    sampled_input = options["input_context"] == "sampled"
    training_sample = sample
    if sampled_input and len(indices) < ni:
        training_sample = dict(sample, interior=sample["interior"][indices])
        if "eig_interior" in sample:
            training_sample["eig_interior"] = sample["eig_interior"][indices]
        for key in ("interior_source_ids", "interior_canonical_xyz"):
            if key in sample:
                training_sample[key] = sample[key][indices]
    center_points = (sample["interior"][indices, :3]
                     if options["centroid_mode"] == "sampled"
                     else sample["interior"][:, :3])
    features = (geometry_cache.get(sample, indices=indices if sampled_input else None)
                if geometry_cache is not None else None)
    batch = build_tensors(training_sample, norm, device=device, need_dist=need_dist,
                          geometry_features=features, coordinate_center=center_points.mean(0),
                          **tensor_options)
    # Integer indexing preserves rng.choice order; a boolean mask would sort the
    # full-context loss points and change floating-point reduction order.
    supervised = np.arange(len(indices)) if sampled_input else indices
    batch["supervision_indices"] = torch.as_tensor(supervised, dtype=torch.long, device=device)
    return batch, indices


@torch.no_grad()
def _eval_one(model, sample, norm, device, n_bins=6, use_sdf=False,
              frame="global", field_norm="global", use_eig=False,
              use_boundary=False, fluid=None, targets="all", prediction_path=None):
    """Point-weighted relative L2 in physical units; save predictions if requested."""
    _targets(targets)
    batch = build_tensors(sample, norm, device=device, use_sdf=use_sdf,
                          frame=frame, field_norm=field_norm, use_eig=use_eig,
                          use_boundary=use_boundary, fluid=fluid)
    out = forward_model(model, batch).float().cpu().numpy()
    if out.ndim != 2 or out.shape[1] != 5 or out.shape[0] != len(batch["feat"]):
        raise ValueError("model must return one five-channel prediction per input node")
    im = batch["interior_mask"].cpu().numpy()
    wm = batch["wall_mask"].cpu().numpy()
    vs, poff, ps, ws = batch["scales"]
    v = out[im, :3] * vs
    vt = batch["t_v"].cpu().numpy()[im] * vs
    if not np.isfinite(v).all() or not np.isfinite(vt).all():
        raise FloatingPointError(f"nonfinite velocity prediction/target for {sample['name']}")
    metrics = {"vel": relative_l2(v.reshape(-1), vt.reshape(-1))}
    predictions = {"name": np.asarray(sample["name"]),
                   "interior_xyz": sample["interior"][:, :3],
                   "velocity": v, "true_velocity": vt}
    if targets == "all":
        p = out[im, 3] * ps + poff
        pt = batch["t_p"].cpu().numpy()[im] * ps + poff
        wss = out[wm, 4] * ws
        wsst = batch["t_wss"].cpu().numpy()[wm] * ws
        if not all(np.isfinite(a).all() for a in (p, pt, wss, wsst)):
            raise FloatingPointError(f"nonfinite pressure/WSS prediction/target for {sample['name']}")
        metrics.update(p=relative_l2(p, pt), wss=relative_l2(wss, wsst))
        predictions.update(pressure=p, true_pressure=pt,
                           wall_xyz=sample["wall"][:, :3],
                           wss=wss, true_wss=wsst)
    d = cKDTree(sample["wall"][:, :3]).query(sample["interior"][:, :3], k=1)[0]
    edges = np.quantile(d, np.linspace(0, 1, n_bins + 1))
    bins = []
    for b in range(n_bins):
        sel = (d >= edges[b]) & (d <= edges[b + 1] if b == n_bins - 1
                                else d < edges[b + 1])
        bins.append(relative_l2(v[sel].reshape(-1), vt[sel].reshape(-1))
                    if sel.sum() > 10 else float("nan"))
    metrics["vel_by_dist"] = bins
    metrics["dist_edges_mm"] = (edges * 1e3).tolist()
    primary = ("vel",) if targets == "velocity" else ("vel", "p", "wss")
    if not all(math.isfinite(metrics[key]) for key in primary):
        raise FloatingPointError(f"nonfinite primary metric for {sample['name']}")
    if prediction_path is not None:
        np.savez_compressed(prediction_path, **predictions)
    return metrics


def _group_key(sample):
    for key in ("parent_id", "group_id", "case", "name"):
        if sample.get(key) not in (None, ""):
            return f"{key}:{sample[key]}"
    raise ValueError("sample has no grouping identity")


def evaluate(model, samples, norm, device, use_sdf=False, frame="global",
             field_norm="global", use_eig=False, use_boundary=False, fluid=None,
             targets="all", return_cases=False, prediction_dir=None):
    """Sample means and group-macro means, restoring the previous model mode."""
    if not samples:
        raise ValueError("evaluation cohort must not be empty")
    was_training = model.training
    model.eval()
    if prediction_dir is not None:
        Path(prediction_dir).mkdir(parents=True, exist_ok=False)
    cases = []
    try:
        for i, sample in enumerate(samples):
            path = (Path(prediction_dir) / f"{i:06d}.npz"
                    if prediction_dir is not None else None)
            metrics = _eval_one(model, sample, norm, device, use_sdf=use_sdf,
                                frame=frame, field_norm=field_norm, use_eig=use_eig,
                                use_boundary=use_boundary, fluid=fluid, targets=targets,
                                prediction_path=path)
            record = {"name": sample["name"], "case": sample.get("case"),
                      "parent_id": sample.get("parent_id"), "group_id": sample.get("group_id"),
                      "aggregation_group": _group_key(sample), "m": sample.get("m"),
                      "ancestry_status": sample.get("ancestry_status"),
                      "source_sha256": sample.get("source_sha256"),
                      **metrics}
            if path is not None:
                record["prediction_file"] = f"predictions/{path.parent.name}/{path.name}"
            cases.append(record)
    finally:
        model.train(was_training)
    keys = ("vel",) if targets == "velocity" else ("vel", "p", "wss")
    agg = {k: float(np.mean([m[k] for m in cases])) for k in keys}
    groups = {}
    for record in cases:
        groups.setdefault(record["aggregation_group"], []).append(record)
    group_metrics = {g: {k: float(np.mean([m[k] for m in records])) for k in keys}
                     for g, records in groups.items()}
    agg["group_macro"] = {k: float(np.mean([m[k] for m in group_metrics.values()]))
                          for k in keys}
    agg["per_group"] = group_metrics
    agg["n_groups"] = len(groups)
    bins = np.asarray([m["vel_by_dist"] for m in cases])
    valid = np.isfinite(bins)
    means = np.full(bins.shape[1], np.nan)
    np.divide(np.nansum(bins, axis=0), valid.sum(axis=0), out=means,
              where=valid.sum(axis=0) > 0)
    agg["vel_by_dist"] = means.tolist()
    agg["dist_edges_mm"] = np.mean([m["dist_edges_mm"] for m in cases], axis=0).tolist()
    agg["n_samples"] = len(cases)
    return (agg, cases) if return_cases else agg


def _supervised_loss(out, batch, train_cfg):
    """Only requested target channels contribute to the supervised objective."""
    targets = _targets(train_cfg.get("targets", "all"))
    im, wm = batch["interior_mask"], batch["wall_mask"]
    if "supervision_indices" in batch:
        if targets != "velocity":
            raise ValueError("ordered supervision_indices support velocity-only targets")
        im = batch["supervision_indices"]
    err = ((out[im, :3] - batch["t_v"][im]) ** 2).sum(1)
    if targets == "all":
        err = err + (out[im, 3] - batch["t_p"][im]) ** 2
    alpha = float(train_cfg.get("nearwall_weight", 0.0))
    if alpha > 0:
        d0 = _positive(train_cfg.get("nearwall_d0", 3e-4), "nearwall_d0")
        weights = 1.0 + alpha * torch.exp(-batch["dist"][im] / d0)
        loss = (weights * err).sum() / weights.sum()
    else:
        loss = err.mean()
    if targets == "all":
        wss_err = (out[wm, 4] - batch["t_wss"][wm]) ** 2
        if train_cfg.get("wss_loss", "mse") == "relweight":
            floor = _positive(train_cfg.get("wss_relw0", 0.2), "wss_relw0")
            weights = 1.0 / (batch["t_wss"][wm].abs() + floor)
            wss_loss = (weights * wss_err).sum() / weights.sum()
        else:
            wss_loss = wss_err.mean()
        loss = loss + float(train_cfg.get("wss_weight", 1.0)) * wss_loss
    return loss


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, payload):
    tmp = Path(str(path) + ".tmp")
    with tmp.open("w") as handle:
        json.dump(_jsonable(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(tmp, path)


def _save_checkpoint(path, model, norm, cfg, iteration, score, selection_metric):
    tmp = Path(str(path) + ".tmp")
    torch.save({"model": model.state_dict(), "norm": norm.state(), "cfg": cfg,
                "norm_dtypes": {k: str(v.dtype) for k, v in vars(norm).items()
                                if isinstance(v, np.ndarray)},
                "it": iteration, "selection_score": score,
                "selection_metric": selection_metric,
                "selection_aggregation": "group_macro"}, tmp)
    os.replace(tmp, path)


def evaluation_source_hashes():
    """Bind local evaluation dependencies, including future source modules.

    This is provenance only: it does not import or execute additional modules.
    Absolute checkout paths are excluded so a byte-identical checkout can move.
    """
    root = Path(__file__).resolve().parents[1]
    paths = sorted((root / "src").glob("*.py"))
    paths += [root / "scripts" / name for name in
              ("evaluate_benchmark.py", "run_generalization.py")]
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def _validate_cohorts(train_samples, val_samples, test_samples):
    partitions = {"train": train_samples, "val": val_samples}
    if test_samples is not None:
        partitions["test"] = test_samples
    seen = set()
    seen_identities = {key: set() for key in ("case", "parent_id", "group_id")}
    for name, samples in partitions.items():
        if not samples:
            raise ValueError(f"{name} cohort must not be empty")
        names = [s["name"] for s in samples]
        if len(names) != len(set(names)):
            raise ValueError(f"duplicate sample names in {name} cohort")
        if seen.intersection(names):
            raise ValueError(f"sample overlap involving {name} cohort")
        seen.update(names)
        for key, earlier in seen_identities.items():
            identities = {str(s[key]) for s in samples if s.get(key) not in (None, "")}
            if earlier.intersection(identities):
                raise ValueError(f"{key} overlap involving {name} cohort")
            earlier.update(identities)


def _reserve_run(run_dir):
    run_dir = Path(run_dir)
    generated = {"best.pt", "last.pt", "ckpt.pt", "result.json", "log.csv",
                 "config.json", "run_metadata.json", "per_case_metrics.json",
                 "last_per_case_metrics.json", "progress.jsonl",
                 "predictions", ".trainer.lock"}
    if run_dir.exists():
        has_checkpoint = any(p.suffix in (".pt", ".pth", ".npz", ".safetensors")
                             for p in run_dir.iterdir())
        if has_checkpoint or any((run_dir / name).exists() for name in generated):
            raise FileExistsError(f"run directory contains training artifacts: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    # A persistent exclusive marker prevents concurrent runs and accidental retries.
    with (run_dir / ".trainer.lock").open("x") as handle:
        handle.write(f"pid={os.getpid()}\n")
    return run_dir


def train_generalization(cfg, train_samples, val_samples, run_dir, test_samples=None):
    """Select on validation, reload best, and optionally test exactly once.

    ``iters`` counts optimizer updates exactly; iteration zero is the initialized
    model. The run may contain reserved manifests, but no prior training artifacts.
    Selection averages within each parent/group, then equally across those groups.
    """
    cfg = copy.deepcopy(cfg)
    t = cfg["train"]
    targets = t["targets"] = _targets(t.get("targets", "all"))
    selection = t.setdefault("selection_metric", "vel" if targets == "velocity" else "wss")
    if selection not in (("vel",) if targets == "velocity" else ("vel", "p", "wss")):
        raise ValueError("selection_metric must name a trained target (vel, p or wss)")
    cfg["fluid"] = resolve_fluid(cfg.get("fluid"))
    if cfg["fluid"]["rho"] != RHO or cfg["fluid"]["mu"] != MU:
        raise ValueError("fluid overrides are not supported for the current working set: "
                         "stored Re uses legacy constants and no independent inlet diameter "
                         "is recorded; verify provenance and rebuild consistent data first")
    iters = t["iters"]
    if not isinstance(iters, int) or isinstance(iters, bool) or iters < 0:
        raise ValueError("train.iters must be a nonnegative integer")
    eval_every = t.get("eval_every", 2000)
    if not isinstance(eval_every, int) or eval_every <= 0:
        raise ValueError("train.eval_every must be a positive integer")
    lr = _positive(t["lr"], "train.lr")
    aug = {"enabled": False, "rotate": False, "reflect": False,
           "jitter_frac": 0.0, "translate": 0.0, "n_sensors": 0,
           **cfg.get("augment", {})}
    cfg["augment"] = aug
    if not isinstance(aug["n_sensors"], int) or aug["n_sensors"] < 0:
        raise ValueError("augment.n_sensors must be a nonnegative integer")
    phys_cfg = cfg.get("physics", {})
    phys_w = float(phys_cfg.get("weight", 0.0))
    if not math.isfinite(phys_w) or phys_w < 0:
        raise ValueError("physics.weight must be finite and nonnegative")
    if phys_w > 0 and (aug["enabled"] or aug["n_sensors"] > 0):
        raise ValueError("physics loss with augmentation/subsampling is unsupported: "
                         "cached stencils refer to the unchanged full point cloud")
    if phys_w > 0 and targets == "velocity":
        raise ValueError("velocity-only training cannot use the velocity-pressure NS loss")
    context = _context_options(cfg)
    log_every = t.get("log_every", 50)
    if not isinstance(log_every, int) or isinstance(log_every, bool) or log_every < 0:
        raise ValueError("train.log_every must be a nonnegative integer (zero disables heartbeat)")
    if not isinstance(t.get("report_last", False), bool):
        raise ValueError("train.report_last must be boolean")
    if cfg["model"].get("out_dim", 5) != 5:
        raise ValueError("generalization models must retain five output channels")
    _validate_cohorts(train_samples, val_samples, test_samples)
    run_dir = _reserve_run(run_dir)
    t0 = time.time()
    device = torch.device(cfg.get("device", "cuda"))
    set_seed(cfg.get("seed", 1234))
    norm = Normalizer().fit(train_samples)
    model_cfg = cfg["model"]
    tensor_options = _tensor_options(cfg)
    geometry_cache = GeometryFeatureCache() if context["geometry_cache"] else None
    cache_started = time.perf_counter()
    if geometry_cache is not None:
        for sample in train_samples:
            geometry_cache.get(sample)
    cache_preparation_s = time.perf_counter() - cache_started if geometry_cache is not None else 0.0
    first = build_tensors(train_samples[0], norm, device="cpu", **tensor_options)
    model = build_model(cfg, first["feat"].shape[1]).to(device)
    params = n_params(model)
    _write_json(run_dir / "config.json", cfg)
    cohorts = {"train": train_samples, "val": val_samples}
    if test_samples is not None:
        cohorts["test"] = test_samples
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in Path(__file__).parent.glob("*.py")}
    metadata = {"status": "running", "targets": targets,
                "selection": {"partition": "val", "metric": selection,
                              "aggregation": "group_macro", "direction": "min"},
                "grouping": "parent_id, else diagnostic group_id, else case, else sample name",
                "test_policy": "one evaluation after reloading validation-selected best.pt",
                "metric": "point_weighted_relative_l2; not surface-area/volume weighted",
                "fluid": cfg["fluid"], "source_sha256": source_hashes,
                "evaluation_source_sha256": evaluation_source_hashes(),
                "training_context": context,
                "evaluation_context": "full interior plus all wall; full-interior centroid; all interior scored",
                "geometry_cache_preparation_s": cache_preparation_s,
                "timing_policy": "wall_s includes normalization, geometry-cache preparation, training and final evaluation",
                "versions": {"python": platform.python_version(),
                             "torch": str(torch.__version__), "numpy": np.__version__},
                "cohorts": {k: [s["name"] for s in samples] for k, samples in cohorts.items()},
                "cohort_provenance": {
                    k: [{field: s.get(field) for field in
                         ("name", "case", "parent_id", "group_id", "partition",
                          "ancestry_status", "source_sha256")}
                        for s in samples] for k, samples in cohorts.items()},
                "started_unix": t0}
    if callable(getattr(model, "provenance", None)):
        metadata["model_provenance"] = model.provenance()
    _write_json(run_dir / "run_metadata.json", metadata)
    opt = torch.optim.AdamW(model.parameters(), lr=lr,
                            weight_decay=t.get("weight_decay", 0.0))
    warmup = t.get("warmup", 0)
    lr_min_ratio = t.get("lr_min", 1e-6) / lr

    def lr_mult(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        progress = min((step - warmup) / max(iters - warmup, 1), 1.0)
        return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + np.cos(np.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    amp = bool(t.get("amp", False)) and device.type == "cuda"
    rng = np.random.default_rng(cfg.get("seed", 1234))
    order = np.arange(len(train_samples))
    phys_cache = {}
    best_score, best_iter = float("inf"), None
    sampling_digest = hashlib.sha256()
    sampling_updates = 0
    last_score = None
    loss_value, phys_value = None, None
    print(f"[gen] {model_cfg['kind']} {params/1e6:.2f}M | "
          f"{len(train_samples)} train / {len(val_samples)} validation | "
          f"targets={targets}, select validation group-macro {selection}", flush=True)
    with (run_dir / "log.csv").open("x", newline="") as log, \
            (run_dir / "progress.jsonl").open("x") as progress_log:
        writer = csv.writer(log)
        writer.writerow(["iter", "loss", "phys", "lr", "val_vel", "val_p",
                         "val_wss", "selection_group_macro", "sec"])
        for iteration in range(iters + 1):
            if iteration > 0:
                step = iteration - 1
                if step % len(order) == 0:
                    rng.shuffle(order)
                sample = train_samples[order[step % len(order)]]
                batch, sample_indices = prepare_training_batch(
                    sample, norm, cfg, rng, device=device, geometry_cache=geometry_cache)
                if sample_indices is not None:
                    # Length-prefix identity and fixed-endian ordered indices make
                    # the digest independent of input context, centering and cache.
                    identity = sample["name"].encode("utf-8")
                    sampling_digest.update(np.asarray([len(identity), len(sample_indices)], dtype="<u8").tobytes())
                    sampling_digest.update(identity)
                    sampling_digest.update(np.asarray(sample_indices, dtype="<i8").tobytes())
                    sampling_updates += 1
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    out = forward_model(model, batch)
                out = out.float()
                loss = _supervised_loss(out, batch, t)
                phys_value = 0.0
                if phys_w > 0:
                    st = _phys_stencils(sample, phys_cfg, device, phys_cache, cfg["fluid"])
                    im = batch["interior_mask"]
                    vs, _, ps, _ = batch["scales"]
                    mom, cont = ns_residual_torch(out[im, :3] * vs, out[im, 3] * ps,
                                                  st["idx"], st["Wg"], st["Wl"], nu=st["nu"])
                    phys = ((mom / st["accel"]) ** 2).sum(1).mean()
                    phys = phys + phys_cfg.get("cont_weight", 1.0) * ((cont / st["strain"]) ** 2).mean()
                    loss = loss + phys_w * phys
                    phys_value = float(phys.detach())
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"nonfinite training loss at update {iteration}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if t.get("grad_clip", 0.0):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"],
                                                  error_if_nonfinite=True)
                opt.step()
                sched.step()
                loss_value = float(loss.detach())
                if log_every and (iteration % log_every == 0 or iteration == iters):
                    heartbeat = {"iter": iteration, "loss": loss_value,
                                 "lr": sched.get_last_lr()[0], "wall_s": time.time() - t0,
                                 "geometry_cache_preparation_s": cache_preparation_s,
                                 "sampling_sha256": sampling_digest.hexdigest() if sampling_updates else None,
                                 "peak_vram_gb": (torch.cuda.max_memory_allocated(device) / 1e9
                                                  if device.type == "cuda" else None)}
                    progress_log.write(json.dumps(heartbeat, allow_nan=False) + "\n")
                    progress_log.flush()
                    print(f"  progress {iteration}/{iters}: loss={loss_value:.6g} "
                          f"elapsed={heartbeat['wall_s']:.1f}s", flush=True)
            if iteration % eval_every == 0 or iteration == iters:
                validation = evaluate(model, val_samples, norm, device,
                                      targets=targets, **tensor_options)
                score = validation["group_macro"][selection]
                if not math.isfinite(score):
                    raise FloatingPointError(f"nonfinite validation score at update {iteration}")
                last_score = score
                writer.writerow([iteration, loss_value, phys_value, sched.get_last_lr()[0],
                                 validation["vel"], validation.get("p"), validation.get("wss"),
                                 score, round(time.time() - t0, 3)])
                log.flush()
                _save_checkpoint(run_dir / "last.pt", model, norm, cfg, iteration, score, selection)
                if score < best_score:
                    best_score, best_iter = score, iteration
                    _save_checkpoint(run_dir / "best.pt", model, norm, cfg, iteration, score, selection)
                print(f"  update {iteration}: val.{selection}={score:.6f} "
                      f"best={best_score:.6f} at {best_iter}", flush=True)

    # Optional optimizer-endpoint diagnostics use the same full-cloud evaluation,
    # never influence selection, and never consume the test cohort.
    last_metrics = None
    if t.get("report_last", False):
        last_metrics = {"iter": iters, "checkpoint": "last.pt"}
        last_cases = {}
        for partition in ("val", "train"):
            metrics, cases = evaluate(model, cohorts[partition], norm, device,
                                      targets=targets, return_cases=True, **tensor_options)
            last_metrics[partition], last_cases[partition] = metrics, cases
        if not np.isclose(last_metrics["val"]["group_macro"][selection], last_score,
                          rtol=1e-6, atol=1e-8):
            raise RuntimeError("last-checkpoint validation changed during final evaluation")
        _write_json(run_dir / "last_per_case_metrics.json", last_cases)

    # Rebuild from the saved artifact, including its train-fitted normalization.
    checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    selected_model = build_model(checkpoint["cfg"], first["feat"].shape[1]).to(device)
    selected_model.load_state_dict(checkpoint["model"], strict=True)
    reloaded_norm = Normalizer()
    for key, value in checkpoint["norm"].items():
        restored = (np.asarray(value, dtype=checkpoint["norm_dtypes"].get(key))
                    if isinstance(value, list) else value)
        setattr(reloaded_norm, key, restored)
    final_metrics, per_case = {}, {}
    # Reload verification finishes before any test evaluation.
    for partition in ("val", "train", "test"):
        if partition not in cohorts:
            continue
        metrics, cases = evaluate(selected_model, cohorts[partition], reloaded_norm, device,
                                  targets=targets, return_cases=True,
                                  prediction_dir=run_dir / "predictions" / partition,
                                  **tensor_options)
        if partition == "val" and not np.isclose(metrics["group_macro"][selection], best_score,
                                                 rtol=1e-6, atol=1e-8):
            raise RuntimeError("best checkpoint reload changed its validation score")
        final_metrics[partition], per_case[partition] = metrics, cases
    selected_model.eval()
    sampling = {"updates": sampling_updates,
                "sha256": sampling_digest.hexdigest() if context["enabled"] else None,
                "protocol": "per-update sample identity followed by ordered original interior indices; historical rng.choice schedule",
                "available": context["enabled"]}
    result = {"params": params, "wall_s": time.time() - t0,
              "geometry_cache_preparation_s": cache_preparation_s, "sampling": sampling,
              "iter": best_iter, "last_iter": iters, "targets": targets,
              "selection_metric": selection, "selection_aggregation": "group_macro",
              "selection_score": best_score, "checkpoint": "best.pt",
              "reload_verified": True, **final_metrics,
              "peak_vram_gb": (torch.cuda.max_memory_allocated(device) / 1e9
                               if device.type == "cuda" else None)}
    if last_metrics is not None:
        result["last"] = last_metrics
    _write_json(run_dir / "per_case_metrics.json", per_case)
    _write_json(run_dir / "result.json", result)
    checkpoint_hashes = {}
    for filename in ("best.pt", "last.pt"):
        digest = hashlib.sha256()
        with (run_dir / filename).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        checkpoint_hashes[filename] = digest.hexdigest()
    metadata.update(status="complete", finished_unix=time.time(),
                    best_iter=best_iter, last_iter=iters, reload_verified=True,
                    sampling=sampling, wall_s=result["wall_s"],
                    report_last=t.get("report_last", False),
                    checkpoint_sha256=checkpoint_hashes,
                    test_evaluations=1 if test_samples is not None else 0)
    _write_json(run_dir / "run_metadata.json", metadata)
    return selected_model, result
