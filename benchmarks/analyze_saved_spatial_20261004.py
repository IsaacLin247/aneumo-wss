"""Spatial diagnostics of the previously inspected historical AB-GATr validation run.

Read saved predictions only; do not load a model, train, or touch the new-parent set.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def metrics(pred, truth, angle_threshold):
    pred, truth = np.asarray(pred, np.float64), np.asarray(truth, np.float64)
    speed, true_speed = np.linalg.norm(pred, axis=1), np.linalg.norm(truth, axis=1)
    vector_sse = float(np.square(pred - truth).sum())
    speed_sse = float(np.square(speed - true_speed).sum())
    reference_energy = float(np.square(truth).sum())
    eligible = true_speed > angle_threshold
    defined = eligible & (speed > 1e-12)
    cos = ((pred[defined] * truth[defined]).sum(1) / (speed[defined] * true_speed[defined]))
    angles = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    n = len(pred)
    result = {"n_points": n, "vector_rmse_m_s": float(np.sqrt(vector_sse / n)),
              "relative_l2": float(np.sqrt(vector_sse / reference_energy)) if reference_energy else None,
              "speed_rmse_m_s": float(np.sqrt(speed_sse / n)),
              "reference_rms_speed_m_s": float(np.sqrt(reference_energy / n)),
              "predicted_rms_speed_m_s": float(np.sqrt(np.square(pred).sum() / n)),
              "reference_mean_speed_m_s": float(true_speed.mean()),
              "predicted_mean_speed_m_s": float(speed.mean()),
              "speed_bias_m_s": float((speed - true_speed).mean()),
              "mean_angle_deg": float(angles.mean()) if len(angles) else None,
              "median_angle_deg": float(np.median(angles)) if len(angles) else None,
              "p90_angle_deg": float(np.quantile(angles, 0.9)) if len(angles) else None,
              "n_angle_reference_eligible": int(eligible.sum()), "n_angle_defined": len(angles),
              "n_zero_reference_speed": int((true_speed == 0).sum()),
              "vector_squared_error_sum": vector_sse, "speed_squared_error_sum": speed_sse,
              "reference_squared_speed_sum": reference_energy,
              "directional_squared_error_sum": max(vector_sse - speed_sse, 0.0),
              "speed_error_fraction_of_vector_sse": speed_sse / vector_sse if vector_sse else 0.0}
    return result, angles


def aggregate(records, angle_arrays):
    keys = ("vector_rmse_m_s", "relative_l2", "speed_rmse_m_s", "reference_rms_speed_m_s",
            "predicted_rms_speed_m_s", "reference_mean_speed_m_s", "predicted_mean_speed_m_s",
            "speed_bias_m_s", "mean_angle_deg", "median_angle_deg", "p90_angle_deg",
            "speed_error_fraction_of_vector_sse")
    macro = {key: float(np.mean([r[key] for r in records if r[key] is not None]))
             if any(r[key] is not None for r in records) else None for key in keys}
    n = sum(r["n_points"] for r in records)
    error = sum(r["vector_squared_error_sum"] for r in records)
    speed_error = sum(r["speed_squared_error_sum"] for r in records)
    energy = sum(r["reference_squared_speed_sum"] for r in records)
    angles = np.concatenate(angle_arrays)
    pooled = {"n_points": n, "vector_rmse_m_s": float(np.sqrt(error / n)),
              "relative_l2": float(np.sqrt(error / energy)) if energy else None,
              "speed_rmse_m_s": float(np.sqrt(speed_error / n)),
              "reference_rms_speed_m_s": float(np.sqrt(energy / n)),
              "mean_angle_deg": float(angles.mean()) if len(angles) else None,
              "median_angle_deg": float(np.median(angles)) if len(angles) else None,
              "p90_angle_deg": float(np.quantile(angles, 0.9)) if len(angles) else None,
              "n_angle_reference_eligible": sum(r["n_angle_reference_eligible"] for r in records),
              "n_angle_defined": len(angles),
              "n_zero_reference_speed": sum(r["n_zero_reference_speed"] for r in records),
              "vector_squared_error_sum": error, "reference_squared_speed_sum": energy,
              "speed_error_fraction_of_vector_sse": speed_error / error if error else 0.0}
    return {"n_cases": len(records), "case_macro": macro, "point_pooled": pooled}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", default="runs/remote_cluster_pilot_20261002/abgatr")
    ap.add_argument("--dataset-root", default="working_set")
    ap.add_argument("--output", default="runs/pilot_analysis_20261004/spatial_diagnostics.json")
    args = ap.parse_args(argv)
    run, data, output = Path(args.run_dir).resolve(), Path(args.dataset_root).resolve(), Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    names = ("config.json", "result.json", "run_metadata.json", "pilot_manifest.json",
             "loaded_samples.json", "per_case_metrics.json", "source_provenance.json", "pilot_summary.json")
    artifacts = {name: json.loads((run / name).read_text()) for name in names}
    result, metadata, manifest = (artifacts[name] for name in ("result.json", "run_metadata.json", "pilot_manifest.json"))
    if (metadata["status"] != "complete" or metadata["test_evaluations"] != 0
            or result["iter"] != metadata["best_iter"] or result["targets"] != "velocity"
            or artifacts["config.json"]["model"]["kind"] != "abgatr"):
        raise ValueError("Not the completed historical velocity-only AB-GATr diagnostic")
    for filename, expected in metadata["checkpoint_sha256"].items():
        if sha(run / filename) != expected:
            raise ValueError(f"Recorded checkpoint hash mismatch: {filename}")
    source = artifacts["source_provenance.json"]
    if (source["inventory_sha256"] != manifest["inventory_sha256"]
            or source["cluster_split_sha256"] != manifest["source_split_sha256"]
            or metadata["source_sha256"] != {Path(k).name: v for k, v in source["source_sha256"].items()
                                              if k.startswith("src/")}):
        raise ValueError("Run provenance records disagree")
    loaded = artifacts["loaded_samples.json"]
    if loaded != [row for row in manifest["rows"] if row["condition"] == manifest["selected_condition"]]:
        raise ValueError("Loaded sample inventory disagrees with frozen selected condition")
    # Relocate old remote paths by their unique saved basenames, then verify bytes.
    paths = {}
    for row in manifest["rows"]:
        path = data / Path(row["path"]).name
        if path.name in paths or sha(path) != row["sha256"]:
            raise ValueError(f"Missing, aliased, or changed original data: {path}")
        paths[path.name] = path
    split_path = data / Path(manifest["source_split_path"]).name
    if sha(split_path) != manifest["source_split_sha256"]:
        raise ValueError("Historical split bytes changed")
    rows = {Path(row["path"]).stem: row for row in loaded if row["partition"] == "val"}
    if {row["case_id"] for row in rows.values()} != {str(case) for case in range(17, 41)}:
        raise ValueError("Expected exactly the previously inspected historical validation cases 17-40")
    records = artifacts["per_case_metrics.json"]["val"]
    if {r["name"] for r in records} != set(rows) or len(records) != 24:
        raise ValueError("Saved prediction record coverage differs from validation inventory")
    cases, angles, prediction_hashes = [], {}, {}
    for record in records:
        row = rows[record["name"]]
        if record["source_sha256"] != row["sha256"]:
            raise ValueError("Per-case data hash differs from manifest")
        pred_path = run / record["prediction_file"]
        prediction_hashes[record["prediction_file"]] = sha(pred_path)
        with np.load(pred_path, allow_pickle=False) as archive:
            name, xyz = str(archive["name"]), archive["interior_xyz"]
            pred, truth = archive["velocity"], archive["true_velocity"]
        with np.load(paths[name + ".npz"], allow_pickle=False) as archive:
            interior, wall, inlet = archive["interior"], archive["wall"], archive["inlet"]
        if name != record["name"] or not np.array_equal(xyz, interior[:, :3]):
            raise ValueError("Prediction identity/coordinates differ from original input order")
        np.testing.assert_allclose(truth, interior[:, 4:7], rtol=2e-6, atol=2e-8)
        if not np.isfinite(pred).all() or not np.isfinite(truth).all():
            raise ValueError("Nonfinite saved predictions or targets")
        inlet_speed = float(np.linalg.norm(inlet[:, 4:7], axis=1).mean())
        threshold = 0.05 * inlet_speed
        true_speed = np.linalg.norm(truth.astype(np.float64), axis=1)
        distance = cKDTree(wall[:, :3]).query(xyz, k=1)[0]
        edges = np.quantile(distance, np.linspace(0, 1, 7))
        jet_threshold = float(np.quantile(true_speed, 0.9))
        regions = {"all": np.ones(len(pred), dtype=bool), "jet_top_decile": true_speed >= jet_threshold}
        for b in range(6):
            regions[f"wall_quantile_{b+1}"] = ((distance >= edges[b]) &
                (distance <= edges[b+1] if b == 5 else distance < edges[b+1]))
        if not np.all(np.sum([regions[f"wall_quantile_{b+1}"] for b in range(6)], axis=0) == 1):
            raise ValueError("Distance bins do not partition the original point cloud")
        case = {"name": name, "case": int(row["case_id"]), "group_id": row["group_id"],
                "parent_id_at_training": row["parent_id"], "mean_inlet_speed_m_s": inlet_speed,
                "angular_reference_speed_threshold_m_s": threshold,
                "jet_reference_speed_threshold_m_s": jet_threshold,
                "wall_distance_quantile_edges_mm": (edges * 1000).tolist(),
                "n_points_at_wall_vertices": int((distance == 0).sum()),
                "n_zero_speed_at_wall_vertices": int(((distance == 0) & (true_speed == 0)).sum()),
                "regions": {}}
        for region, mask in regions.items():
            case["regions"][region] = {}
            for model_name, prediction in (("abgatr", pred), ("zero_velocity", np.zeros_like(pred))):
                stats, angle = metrics(prediction[mask], truth[mask], threshold)
                case["regions"][region][model_name] = stats
                angles.setdefault((row["group_id"], region, model_name), []).append(angle)
        if not np.isclose(case["regions"]["all"]["abgatr"]["relative_l2"], record["vel"], rtol=1e-6):
            raise ValueError("Recomputed saved-prediction error differs from stored case metric")
        for b in range(6):
            if not np.isclose(case["regions"][f"wall_quantile_{b+1}"]["abgatr"]["relative_l2"],
                              record["vel_by_dist"][b], rtol=1e-6):
                raise ValueError("Recomputed distance-bin error differs from stored metric")
        cases.append(case)
    groups = {}
    for group in sorted({case["group_id"] for case in cases}):
        cohort = [case for case in cases if case["group_id"] == group]
        group_regions = {}
        for region in cohort[0]["regions"]:
            group_regions[region] = {
                model_name: aggregate([case["regions"][region][model_name] for case in cohort],
                                      angles[(group, region, model_name)])
                for model_name in ("abgatr", "zero_velocity")}
        total_error = group_regions["all"]["abgatr"]["point_pooled"]["vector_squared_error_sum"]
        total_energy = group_regions["all"]["abgatr"]["point_pooled"]["reference_squared_speed_sum"]
        for region in group_regions.values():
            pooled = region["abgatr"]["point_pooled"]
            region["fraction_of_total_vector_sse"] = pooled["vector_squared_error_sum"] / total_error
            region["fraction_of_total_reference_energy"] = pooled["reference_squared_speed_sum"] / total_energy
        groups[group] = {"n_cases": len(cohort), "regions": group_regions,
                         "wall_distance_quantile_edges_mm_case_mean": np.mean(
                             [case["wall_distance_quantile_edges_mm"] for case in cohort], axis=0).tolist(),
                         "n_points_at_wall_vertices": sum(c["n_points_at_wall_vertices"] for c in cohort),
                         "n_zero_speed_at_wall_vertices": sum(c["n_zero_speed_at_wall_vertices"] for c in cohort)}
    observed = float(np.mean([case["regions"]["all"]["abgatr"]["relative_l2"] for case in cases]))
    if not np.isclose(observed, result["val"]["vel"], rtol=1e-6):
        raise ValueError("Aggregate saved metric did not reproduce")
    report = {
        "scope": "Post hoc spatial diagnosis of 24 already-inspected historical validation geometries; no new-parent final-test access or generalization claim",
        "run_dir": str(run), "selected_checkpoint": "best.pt", "selected_update": result["iter"],
        "last_update": result["last_iter"], "seed": artifacts["config.json"]["seed"],
        "provenance": {"metadata_artifact_sha256": {name: sha(run / name) for name in names},
                       "recorded_checkpoint_sha256_verified": metadata["checkpoint_sha256"],
                       "inventory_sha256": manifest["inventory_sha256"],
                       "full_original_inventory_verified": len(paths),
                       "prediction_sha256_at_analysis": prediction_hashes,
                       "original_source_records_consistent": True,
                       "saved_prediction_coordinates_exactly_match_source": True,
                       "saved_truth_matches_source_with_float32_roundtrip_tolerance": True,
                       "saved_case_and_distance_metrics_reproduced": True,
                       "limitation": "Saved predictions had no training-time hash; their current hashes and consistency are recorded here. Original source checksums agree across metadata; the current modified checkout is not asserted identical to original training sources."},
        "definitions": {"weighting": "Point weighted within each case; case_macro gives every geometry equal weight. One historical validation group; point_pooled reported separately. No cell-volume or surface-area weights.",
                        "vector_rmse_m_s": "sqrt(mean(sum_xyz((pred_velocity-reference_velocity)^2))); vector norm RMSE, not per-component RMSE",
                        "relative_l2": "sqrt(sum(vector squared error)/sum(reference squared speed))",
                        "speed_rmse_m_s": "sqrt(mean((norm(pred_velocity)-norm(reference_velocity))^2))",
                        "angle": "Degrees, only where reference speed > 0.05 times case mean inlet speed. Undefined predicted directions (speed <= 1e-12 m/s) omitted and counted; zero baseline angles are null.",
                        "jet": "Top reference-speed decile per case (>= case 90th percentile); a speed-defined jet proxy, not a segmented anatomical jet.",
                        "wall_bins": "Six equally populated per-case nearest-wall-VERTEX-distance quantiles from original wall geometry; ties may alter counts. Not exact distance to a continuous surface.",
                        "error_decomposition": "Vector SSE = speed-magnitude SSE + 2*predicted_speed*reference_speed*(1-cos(theta)); directional term contributes zero if either speed is zero."},
        "groups": groups, "per_case": sorted(cases, key=lambda case: case["case"])}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(output), "case_macro_relative_l2": observed,
                      "selected_update": result["iter"], "cases": len(cases)}))
    return report


if __name__ == "__main__":
    main()
