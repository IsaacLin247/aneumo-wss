#!/usr/bin/env python3
"""Cheap, read-only diagnostics of the checked-out Aneumo WSS project.

Run from anywhere with the repo's NumPy/SciPy environment:
    .venv/bin/python research_review/2026-09-17/reproduce_audit.py

Only writes its JSON artifact. Does not train, mutate data, or load checkpoints.
The retrieval baseline is exploratory and uses the existing within-family split;
it is NOT evidence of cross-parent generalization or clinical accuracy.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import scipy


ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rel_l2(pred, truth):
    return float(np.linalg.norm(pred - truth) / (np.linalg.norm(truth) + 1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("audit_diagnostics.json"))
    args = parser.parse_args()
    ws = ROOT / "working_set"
    split_path = ws / "split.json"
    split = json.loads(split_path.read_text())
    assert not (set(split["train_cases"]) & set(split["test_cases"]))
    rng = np.random.default_rng(0)
    clouds, trees, geometry = {}, {}, {}
    input_hashes = {}
    # Preserve split order, including train cases before test cases, to pin sampling.
    for case in split["train_cases"] + split["test_cases"]:
        path = ws / f"{case}_m0.001.npz"
        with np.load(path) as data:
            wall = data["wall"][:, :3]
        centered = wall - wall.mean(0)
        radius = np.sqrt((centered ** 2).sum(1).mean())
        normalized = centered / radius
        indices = rng.choice(len(wall), min(2500, len(wall)), replace=False)
        clouds[case] = normalized[indices]
        trees[case] = cKDTree(clouds[case])
        geometry[case] = (wall, normalized)
    predictions = []
    matches = []
    for case in split["test_cases"]:
        distances = {
            train: float(0.5 * (
                trees[train].query(clouds[case], k=1)[0].mean()
                + trees[case].query(clouds[train], k=1)[0].mean()
            ))
            for train in split["train_cases"]
        }
        nearest = min(distances, key=distances.get)
        matches.append({"test_case": case, "retrieved_train_case": nearest,
                        "normalized_chamfer": distances[nearest]})
        # Mapping choices are reported separately, not selected using test errors.
        maps = {}
        for name, index in (("original_coordinates", 0), ("centered_rms_coordinates", 1)):
            distance, neighbors = cKDTree(geometry[nearest][index]).query(geometry[case][index], k=3)
            weights = 1.0 / (distance + 1e-10)
            weights /= weights.sum(1, keepdims=True)
            maps[name] = neighbors, weights
        for condition in split["conds"]:
            target_path = ws / f"{case}_m{condition}.npz"
            source_path = ws / f"{nearest}_m{condition}.npz"
            with np.load(target_path) as target, np.load(source_path) as source:
                inlet_u = np.linalg.norm(target["inlet"][:, 4:7], axis=1).mean()
                train_u = np.linalg.norm(source["inlet"][:, 4:7], axis=1).mean()
                speed_ratio = inlet_u / train_u
                errors = {}
                for name, (neighbors, weights) in maps.items():
                    pred = (source["wall_wss"][neighbors] * weights).sum(1) * speed_ratio
                    errors[name] = rel_l2(pred, target["wall_wss"])
                predictions.append({"test_case": case, "condition_m": condition,
                                    "retrieved_train_case": nearest,
                                    "inlet_speed_ratio": float(speed_ratio),
                                    "wss_relative_l2": errors})
    mapping_names = ["original_coordinates", "centered_rms_coordinates"]
    overall = {name: float(np.mean([p["wss_relative_l2"][name] for p in predictions]))
               for name in mapping_names}
    by_case = {
        case: {name: float(np.mean([p["wss_relative_l2"][name] for p in predictions
                                   if p["test_case"] == case])) for name in mapping_names}
        for case in split["test_cases"]
    }
    # Test labels are read only after geometry-only retrieval/mapping is determined.
    for path in sorted(ws.glob("*.npz")):
        input_hashes[str(path.relative_to(ROOT))] = sha256(path)

    m_checks = []
    rho, viscosity = 1060.0, 0.0035  # src/aneumo.py:23-25 and audit/DATA_AUDIT.md
    for condition in ("0.001", "0.0035", "0.004"):
        with np.load(ws / f"1_m{condition}.npz") as sample:
            u = float(np.linalg.norm(sample["inlet"][:, 4:7], axis=1).mean())
            re, m = float(sample["Re"]), float(sample["m"])
            m_checks.append({
                "case": 1, "m": m, "inlet_speed_m_per_s": u, "Re": re,
                "diameter_using_fixed_viscosity_mm": 1000 * re * viscosity / (rho * u),
                "diameter_using_current_train_gen_formula_mm": 1000 * re * m / (rho * u),
                "correct_kinematic_viscosity_m2_per_s": viscosity / rho,
                "current_train_gen_kinematic_viscosity_m2_per_s": m / rho,
            })
    with np.load(ws / "1_m0.0035.npz") as sample:
        interior, wall = sample["interior"][:, :3], sample["wall"][:, :3]
        diag = np.linalg.norm(np.ptp(interior, axis=0))
        sigma = 0.5 * diag / len(interior) ** (1 / 3)
        distances = cKDTree(wall).query(interior, k=1)[0]
        jitter = {
            "sample": "1_m0.0035", "jitter_frac": 0.5,
            "formula": "jitter_frac * norm(ptp(interior_xyz)) / n_interior**(1/3)",
            "sigma_mm": float(sigma * 1000),
            "distance_to_wall_quantiles": [0, 0.1, 1 / 6, 0.5, 1],
            "distance_to_wall_quantile_values_mm": (np.quantile(distances, [0, 0.1, 1 / 6, 0.5, 1]) * 1000).tolist(),
            "caveat": "This measures the unrotated sample. The actual pre-jitter rotation can change its axis-aligned bounding box and jitter scale.",
        }

    runs = []
    for path in sorted((ROOT / "runs").glob("*/result.json")):
        result = json.loads(path.read_text())
        runs.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                     "checkpoint_present": (path.parent / "ckpt.pt").exists(),
                     "result": result})
    source_files = ["src/train_gen.py", "src/dataset.py", "src/aneumo.py", "src/augment.py",
                    "src/models.py", "src/wss.py", "scripts/run_generalization.py"]
    report = {
        "purpose": "Independent exploratory read-only project audit, 2026-09-17",
        "software": {"numpy": np.__version__, "scipy": scipy.__version__},
        "split": {"path": str(split_path.relative_to(ROOT)), "sha256": sha256(split_path), "content": split},
        "working_set_npz_count": len(input_hashes),
        "input_npz_sha256": input_hashes,
        "source_sha256": {path: sha256(ROOT / path) for path in source_files},
        "retrieval_baseline": {
            "scope": "Existing 32/8 geometry split, known to share parent families. No training, test-label fitting, or clinical validation.",
            "geometry_selection": "Symmetric mean nearest-point distance on 2500 wall points sampled without replacement after centering and RMS normalization; seed=0; select minimum among training shapes.",
            "field_transfer": "Three nearest source wall vertices, inverse distance weights 1/(d+1e-10), same flow condition; multiply WSS by target/source known inlet-speed ratio.",
            "metric": "Unweighted vertex-wise relative L2 per geometry/flow, arithmetic mean over 24 test samples, matching src/train_gen.py. Not surface-area-weighted.",
            "primary_mapping": "original_coordinates",
            "alternative_mapping": "centered_rms_coordinates, exploratory sensitivity check; not used for headline selection",
            "matches": matches, "per_sample": predictions, "per_case": by_case, "mean": overall,
            "matching_local_neural_comparison": {
                "path": "runs/gen_rep_pesdf_full/result.json",
                "reported_test_wss_relative_l2": json.loads((ROOT / "runs/gen_rep_pesdf_full/result.json").read_text())["test"]["wss"],
                "caveat": "Same nominal 32/8 split from run logs; model not reevaluated. Its checkpoint is not locally present. This is an exploratory comparison, not a new locked benchmark.",
            },
        },
        "jitter_check": jitter,
        "m_viscosity_checks": m_checks,
        "m_viscosity_interpretation": "Under this repository's documented fixed dynamic viscosity, current train_gen.py uses the flow parameter m as viscosity for residuals and inferred diameter. Resolve against source CFD provenance before retraining physics experiments.",
        "local_run_results": runs,
        "provenance_limit": "September reports mention 12.96% within-family WSS and roughly 74.5-128% cross-family WSS; corresponding raw result.json/xfam runs are absent from this checkout. They remain report-only evidence here.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"artifact": str(args.output), "split_sha256": report["split"]["sha256"],
                      "retrieval_mean": overall, "jitter_sigma_mm": jitter["sigma_mm"],
                      "local_result_files": len(runs), "npz_count": len(input_hashes)}, indent=2))


if __name__ == "__main__":
    main()
