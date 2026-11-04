"""Fixed matched-condition geometry retrieval baseline; validation-only by default.

Select a TRAIN vessel by symmetric Chamfer distance between centered wall point
clouds. Use one isotropic length scale fitted to training geometry, retain relative
size, and subsample wall points deterministically. Transfer physical velocity from
the reference's nearest interior point after translating wall centroids together.
There is no rotation registration, flow scaling, interpolation tuning, learned
representation or claim that this is a strong registered-retrieval/SOTA baseline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path
import platform
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_generalization import samples_from_manifest
from src.benchmark import load_benchmark
from src.dataset import relative_l2
from src.train_gen import _group_key


def _condition(sample):
    # Manifest condition strings take precedence over a float serialization of m.
    value = Decimal(str(sample.get("condition", sample["m"])))
    if not value.is_finite() or value <= 0:
        raise ValueError("Retrieval condition must be a finite positive mass flow")
    return value


class RetrievalBaseline:
    """Geometry-only retrieval; predict never reads a held-out solution field."""

    def __init__(self, train_samples, max_wall_points=1024):
        if not train_samples:
            raise ValueError("Retrieval requires a nonempty training cohort")
        if not isinstance(max_wall_points, int) or max_wall_points < 1:
            raise ValueError("max_wall_points must be positive")
        self.max_wall_points = max_wall_points
        unique_cases = {}
        for sample in train_samples:
            if sample.get("partition") not in (None, "train"):
                raise ValueError("Reference library may contain TRAIN samples only")
            unique_cases.setdefault(str(sample["case"]), sample)
        radii = []
        for sample in unique_cases.values():
            wall = np.asarray(sample["wall"][:, :3], dtype=np.float64)
            radii.append(float(np.sqrt(np.mean(np.sum((wall - wall.mean(0)) ** 2, axis=1)))))
        self.length_scale = float(np.mean(radii))
        if not math.isfinite(self.length_scale) or self.length_scale <= 0:
            raise ValueError("Training wall geometry needs a nonzero finite spatial extent")
        self.references = []
        names = set()
        for sample in sorted(train_samples, key=lambda item: item["name"]):
            if sample["name"] in names:
                raise ValueError("Duplicate reference sample names")
            names.add(sample["name"])
            wall, center = self._wall(sample)
            interior = (sample["interior"][:, :3] - center) / self.length_scale
            velocity = np.array(sample["interior"][:, 4:7], copy=True)
            if not len(interior) or not np.isfinite(interior).all() or not np.isfinite(velocity).all():
                raise ValueError("Reference interior coordinates/velocities must be finite and nonempty")
            self.references.append({"name": sample["name"], "case": sample["case"],
                                    "parent_id": sample.get("parent_id"),
                                    "group_id": sample.get("group_id"),
                                    "condition": _condition(sample), "wall": wall,
                                    "wall_tree": cKDTree(wall), "interior_tree": cKDTree(interior),
                                    "velocity": velocity})

    def _wall(self, sample):
        wall = np.asarray(sample["wall"][:, :3], dtype=np.float64)
        if not len(wall) or not np.isfinite(wall).all():
            raise ValueError("Wall coordinates must be finite and nonempty")
        center = wall.mean(0)
        indices = np.linspace(0, len(wall) - 1, min(len(wall), self.max_wall_points), dtype=int)
        return (wall[indices] - center) / self.length_scale, center

    def predict(self, sample):
        condition = _condition(sample)
        candidates = [ref for ref in self.references if ref["condition"] == condition]
        if not candidates:
            raise ValueError(f"No TRAIN reference at exact mass-flow condition {condition}")
        wall, center = self._wall(sample)
        tree = cKDTree(wall)
        scores = [0.5 * (ref["wall_tree"].query(wall)[0].mean()
                         + tree.query(ref["wall"])[0].mean()) for ref in candidates]
        # Candidates are name-sorted; argmin therefore resolves ties deterministically.
        selected = int(np.argmin(scores))
        reference = candidates[selected]
        query = (np.asarray(sample["interior"][:, :3], dtype=np.float64) - center) / self.length_scale
        if not len(query) or not np.isfinite(query).all():
            raise ValueError("Query coordinates must be finite and nonempty")
        nearest = reference["interior_tree"].query(query)[1]
        velocity = reference["velocity"][nearest].copy()
        return velocity, {"reference_name": reference["name"],
                          "reference_case": reference["case"],
                          "reference_parent_id": reference["parent_id"],
                          "reference_group_id": reference["group_id"],
                          "condition": format(condition.normalize(), "f"),
                          "centered_wall_chamfer": float(scores[selected])}

    def method(self):
        return {"name": "matched_condition_centered_chamfer_nearest_neighbor",
                "reference_partition": "train", "wall_subsample": "evenly spaced row indices",
                "max_wall_points": self.max_wall_points,
                "length_scale_m": self.length_scale,
                "length_scale_fit": "mean centered wall RMS radius over unique training cases",
                "alignment": "wall-centroid translation only; no rotation registration",
                "velocity_transfer": "one nearest interior point; no flow scaling",
                "selection_uses": "wall geometry and exact prescribed mass flow only",
                "tuning": "none; fixed baseline", "strong_registration_baseline": False}


def evaluate_retrieval(baseline, samples, output_dir):
    if not samples:
        raise ValueError("Evaluation cohort is empty")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    records = []
    for index, sample in enumerate(samples):
        prediction, reference = baseline.predict(sample)
        # Labels are accessed only after retrieval and prediction have completed.
        truth = sample["interior"][:, 4:7]
        error = relative_l2(prediction.reshape(-1), truth.reshape(-1))
        if not math.isfinite(error):
            raise FloatingPointError(f"Nonfinite retrieval error for {sample['name']}")
        prediction_file = output_dir / f"{index:06d}.npz"
        np.savez_compressed(prediction_file, interior_xyz=sample["interior"][:, :3],
                            velocity=prediction, true_velocity=truth,
                            name=np.asarray(sample["name"]),
                            reference_name=np.asarray(reference["reference_name"]))
        records.append({"name": sample["name"], "case": sample["case"],
                        "parent_id": sample.get("parent_id"), "group_id": sample.get("group_id"),
                        "aggregation_group": _group_key(sample), "m": sample["m"],
                        "vel": error, **reference,
                        "prediction_file": f"predictions/{output_dir.name}/{prediction_file.name}"})
    groups = {}
    for record in records:
        groups.setdefault(record["aggregation_group"], []).append(record["vel"])
    group_means = {group: {"vel": float(np.mean(values))} for group, values in groups.items()}
    return {"vel": float(np.mean([row["vel"] for row in records])),
            "group_macro": {"vel": float(np.mean([row["vel"] for row in group_means.values()]))},
            "per_group": group_means, "n_groups": len(groups), "n_samples": len(records)}, records


def _samples(manifest, partition, condition):
    samples = samples_from_manifest(manifest, partition, condition=condition)
    declared = {(row["case_id"], Path(row["path"]).stem): row["condition"]
                for row in manifest["rows"] if row["partition"] == partition}
    for sample in samples:
        sample["condition"] = declared[(str(sample["case"]), sample["name"])]
    return samples


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--condition", help="Optional single manifest mass-flow condition")
    parser.add_argument("--run-dir", required=True, help="Must not already exist")
    parser.add_argument("--evaluate-test", action="store_true", help="Also evaluate locked final test cohort")
    args = parser.parse_args(argv)
    manifest = load_benchmark(args.manifest)
    if args.condition is not None and Decimal(args.condition) not in map(Decimal, manifest["conditions"]):
        raise ValueError(f"Condition {args.condition} is absent from the verified manifest")
    train_samples = _samples(manifest, "train", args.condition)
    baseline = RetrievalBaseline(train_samples)
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=False)

    def save(name, payload):
        with (run_dir / name).open("x") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")

    save("loaded_manifest.json", manifest)
    source_paths = [Path(__file__).resolve(), ROOT / "scripts/run_generalization.py",
                    ROOT / "src/benchmark.py", ROOT / "src/dataset.py", ROOT / "src/train_gen.py"]
    provenance = {"manifest_path": str(Path(args.manifest).resolve()),
                  "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                  "mode": manifest["mode"], "selected_condition": args.condition,
                  "command": sys.argv if argv is None else [str(Path(__file__).name), *argv],
                  "python": platform.python_version(), "numpy": np.__version__,
                  "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                                    for path in source_paths}}
    save("source_provenance.json", provenance)
    result = {"method": baseline.method(), "mode": manifest["mode"],
              "metric": "point_weighted_relative_l2; not volume weighted",
              "selection": "No learned checkpoint or hyperparameter tuning",
              "test_evaluations": 0}
    per_case, loaded_rows = {}, []
    roles = ["val", "test"] if args.evaluate_test else ["val"]
    start = time.time()
    for partition in roles:
        samples = _samples(manifest, partition, args.condition)
        result[partition], per_case[partition] = evaluate_retrieval(
            baseline, samples, run_dir / "predictions" / partition)
        if partition == "test":
            result["test_evaluations"] = 1
    for row in manifest["rows"]:
        if row["partition"] in ["train", *roles] and (
                args.condition is None or Decimal(row["condition"]) == Decimal(args.condition)):
            loaded_rows.append(row)
    result["wall_s"] = time.time() - start
    save("loaded_samples.json", loaded_rows)
    save("per_case_metrics.json", per_case)
    save("result.json", result)
    print(json.dumps({"run_dir": str(run_dir), "val": result["val"],
                      "test_evaluations": result["test_evaluations"]}, indent=2))
    return result


if __name__ == "__main__":
    main()
