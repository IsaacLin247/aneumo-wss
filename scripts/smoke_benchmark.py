"""End-to-end engineering check on generated pipe fixtures, not Aneumo results.

Creates three independent analytic fixture geometries and a manifest, then runs
a tiny CPU training job including validation selection and one final evaluation.
Output folders must be new. Never uses or changes the real data/split files.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import build_benchmark, write_benchmark
from src.constants import MU_BLOOD, RHO_BLOOD
from scripts.run_generalization import main as run_training


def pipe_fixture(case, radius, seed=0):
    rng = np.random.default_rng(seed)
    n = 48
    theta = rng.uniform(0, 2 * np.pi, n)
    radial = radius * np.sqrt(rng.uniform(0, 0.95, n))
    xyz = np.column_stack([radial * np.cos(theta), radial * np.sin(theta), rng.uniform(0, 0.03, n)])
    theta_w = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    wall_xyz = np.concatenate([np.column_stack([
        radius * np.cos(theta_w), radius * np.sin(theta_w), np.full(12, z),
    ]) for z in (0, 0.015, 0.03)])
    mass_flow = 0.001
    peak = 2 * mass_flow / (RHO_BLOOD * np.pi * radius ** 2)
    def fields(points):
        a = np.zeros((len(points), 7), dtype=np.float32)
        a[:, :3] = points
        a[:, 6] = peak * np.maximum(0, 1 - (points[:, 0] ** 2 + points[:, 1] ** 2) / radius ** 2)
        return a
    inlet_xyz = xyz[:16].copy(); inlet_xyz[:, 2] = 0
    outlet_xyz = inlet_xyz.copy(); outlet_xyz[:, 2] = 0.03
    inlet = fields(inlet_xyz)
    speed = np.linalg.norm(inlet[:, 4:7], axis=1).mean()
    return {"interior": fields(xyz), "wall": fields(wall_xyz),
            "wall_wss": np.full(len(wall_xyz), 2 * MU_BLOOD * peak / radius, dtype=np.float32),
            "inlet": inlet, "outlet": fields(outlet_xyz),
            "Re": RHO_BLOOD * speed * 2 * radius / MU_BLOOD,
            "case": case, "m": mass_flow}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", choices=["transolver", "abgatr"], default="transolver")
    ap.add_argument("--iters", type=int, default=4)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    data = root / "analytic_fixtures"; data.mkdir()
    for case, radius in enumerate((0.003, 0.0035, 0.004), 1):
        np.savez_compressed(data / f"{case}_m0.001.npz", **pipe_fixture(case, radius, seed=case))
    mapping = root / "fixture_parents.csv"
    with mapping.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
        for case in range(1, 4):
            writer.writerow([case, f"analytic_fixture_{case}",
                             "Generated independently by smoke_benchmark.py; synthetic software fixture, not patient ancestry"])
    split = root / "fixture_groups.json"
    split.write_text(json.dumps({role: [f"analytic_fixture_{i}"]
                                for i, role in enumerate(("train", "val", "test"), 1)}))
    manifest = build_benchmark(data, mapping, split)
    manifest["purpose"] = "Synthetic engineering smoke check only; no Aneumo/generalization claim"
    manifest_path = root / "fixture_manifest.json"
    write_benchmark(manifest, manifest_path)
    args_train = ["--manifest", str(manifest_path), "--model", args.model, "--device", "cpu",
                  "--iters", str(args.iters), "--eval-every", "2", "--log-every", "2",
                  "--n-sensors", "24", "--boundary-features", "--evaluate-test",
                  "--run-dir", str(root / "run")]
    if args.model == "transolver":
        args_train += ["--hidden", "16", "--layers", "1", "--slices", "4"]
    else:
        import yaml
        cfg = yaml.safe_load((ROOT / "configs/abgatr.yaml").read_text())
        cfg["model"].update(d_model=8, blocks="scs", num_surface_blocks=1,
                            num_volume_blocks=1, surface_anchors=6, volume_anchors=6)
        config = root / "tiny_abgatr.yaml"; config.write_text(yaml.safe_dump(cfg))
        args_train += ["--config", str(config)]
    print("SYNTHETIC ENGINEERING CHECK: scores are not Aneumo benchmark results.")
    run_training(args_train)
    print(f"Smoke artifacts: {root}")


if __name__ == "__main__":
    main()
