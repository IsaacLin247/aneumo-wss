"""Audit training targets only; preserve the frozen data and reserved partitions.

Optional public-source VTU retrieval uses a written selection plan, exact ZIP
ranges, CRC checks, and a hard aggregate request budget of 150 MiB.
"""
from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import platform
from pathlib import Path, PurePosixPath
import struct
import sys
import threading
import urllib.request
import zlib

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_ancestry_dataset import interior_indices, match_mesh_points
from src.constants import RHO_BLOOD, MU_BLOOD, FLUID_PROVENANCE


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def train_rows(manifest):
    """Reject overlapping parents before opening any sample target arrays."""
    groups = {}
    rows = manifest["rows"]
    if not rows or not manifest.get("ready_for_parent_exclusive"):
        raise ValueError("A ready parent-exclusive manifest is required")
    identities = set()
    for row in rows:
        partition = row["partition"]
        if partition not in ("train", "val", "test"):
            raise ValueError("Unrecognized partition")
        identity = (str(row["case_id"]), row["condition"])
        if identity in identities:
            raise ValueError("Duplicated case/condition")
        identities.add(identity)
        parent = str(row["parent_id"])
        if groups.setdefault(parent, partition) != partition:
            raise ValueError("A parent occurs in multiple partitions")
    result = sorted([r for r in rows if r["partition"] == "train"],
                    key=lambda r: (int(r["case_id"]), r["condition"]))
    if not result:
        raise ValueError("No training rows")
    return result


def selected_cases(rows, preprocessing):
    cases = {str(r["case_id"]) for r in rows}
    samples = sorted([s for s in preprocessing["samples"] if s["case_id"] in cases],
                     key=lambda s: (s["wall_points"], int(s["case_id"])))
    return [samples[i]["case_id"] for i in sorted({0, (len(samples)-1)//2, len(samples)-1})]


def quantiles(values):
    values = np.asarray(values)
    if not len(values):
        return None
    return dict(zip(("min", "p10", "median", "p90", "max"),
                    map(float, np.quantile(values, [0, .1, .5, .9, 1]))))


def immutable_complement(mask):
    """Avoid unary temporary reuse, including unsupported Python/NumPy builds."""
    before = hashlib.sha256(mask.tobytes()).hexdigest()
    result = np.empty_like(mask, dtype=bool)
    np.logical_not(mask, out=result)
    if hashlib.sha256(mask.tobytes()).hexdigest() != before:
        raise RuntimeError("Boolean inversion mutated the source mask")
    return result


def coincident_field_conflicts(xyz, velocity):
    """Count exact coordinate collisions, without changing any sample domain."""
    _, inverse, counts = np.unique(xyz, axis=0, return_inverse=True, return_counts=True)
    repeated = np.flatnonzero(counts > 1)
    conflicts, maximum_difference, within_group_squared_error = 0, 0., 0.
    for group in repeated:
        values = velocity[inverse == group]
        difference = float(np.linalg.norm(values-values[0], axis=1).max())
        conflicts += int(difference > 0)
        maximum_difference = max(maximum_difference, difference)
        values64 = values.astype(np.float64)
        within_group_squared_error += float(np.square(values64-values64.mean(axis=0)).sum())
    total_energy = float(np.square(velocity.astype(np.float64)).sum())
    return {"coincident_coordinate_groups": len(repeated), "groups_with_different_velocity": conflicts,
            "maximum_velocity_difference_from_first_m_s": maximum_difference,
            "coordinate_only_oracle_relative_l2_floor": float(np.sqrt(within_group_squared_error/total_energy)) if total_energy else 0.,
            "within_coordinate_group_squared_error": within_group_squared_error,
            "total_velocity_squared_norm": total_energy,
            "floor_scope": "Deterministic pointwise XYZ-to-velocity predictor only; not a lower bound for models with index/context side information"}


def polygon_usage(path):
    import pyvista as pv
    mesh = pv.read(path)
    faces = np.asarray(mesh.faces)
    used = np.zeros(mesh.n_points, dtype=np.uint8)
    offset = 0
    while offset < len(faces):
        count = int(faces[offset])
        if count < 3 or offset+count >= len(faces):
            raise ValueError("Malformed native polygon connectivity")
        used[faces[offset+1:offset+count+1]] = 1
        offset += count+1
    return {"points": mesh.n_points, "polygon_cells": mesh.n_faces,
            "unused_polygon_points": int(mesh.n_points-used.sum()), "sha256": sha(path)}


def verify_prepared(raw, prepared, indices):
    """Check full rows together so independent XYZ/U shuffles cannot pass."""
    if indices.dtype.kind not in "iu" or len(np.unique(indices)) != len(indices):
        raise ValueError("Invalid sampled indices")
    if indices.min() < 0 or indices.max() >= len(raw["internal"]):
        raise ValueError("Sample indices outside raw interior")
    if not np.array_equal(prepared["interior"], raw["internal"][indices].astype(np.float32)):
        raise ValueError("Prepared interior XYZ/pressure/velocity differs from sampled source rows")
    for region in ("wall", "inlet", "outlet"):
        if not np.array_equal(prepared[region], raw[region].astype(np.float32)):
            raise ValueError(f"Prepared {region} differs from complete source rows")
    return True


def triangle_flux(points, triangles, velocity):
    """Integrate linear point velocity over oriented native triangles."""
    points, velocity = np.asarray(points, dtype=np.float64), np.asarray(velocity, dtype=np.float64)
    triangles = np.asarray(triangles)
    area_vectors = np.cross(points[triangles[:, 1]]-points[triangles[:, 0]],
                            points[triangles[:, 2]]-points[triangles[:, 0]]) / 2
    areas = np.linalg.norm(area_vectors, axis=1)
    if np.any(areas <= 0):
        raise ValueError("Degenerate inlet triangles")
    face_velocity = velocity[triangles].mean(axis=1)
    flux = np.einsum("ij,ij->i", face_velocity, area_vectors)
    signed = float(flux.sum())
    normals = area_vectors / areas[:, None]
    normal_speed = np.einsum("ij,ij->i", face_velocity, normals)
    tangential = face_velocity - normal_speed[:, None]*normals
    weighted_speed = float(np.sum(areas*np.linalg.norm(face_velocity, axis=1))/areas.sum())
    return {"signed_volume_flux_m3_s": signed, "absolute_volume_flux_m3_s": abs(signed),
            "sum_absolute_triangle_flux_m3_s": float(np.abs(flux).sum()),
            "triangle_area_m2": float(areas.sum()), "n_triangles": len(triangles),
            "area_weighted_speed_m_s": weighted_speed,
            "area_weighted_tangential_speed_m_s": float(np.sum(areas*np.linalg.norm(tangential, axis=1))/areas.sum()),
            "opposite_flux_area_fraction": float(areas[flux*signed < 0].sum()/areas.sum()),
            "orientation": "native triangle winding; sign is not an independently verified outward normal"}


def native_inlet(raw_inlet, path, condition):
    import pyvista as pv
    mesh = pv.read(path)
    indices, alignment = match_mesh_points(raw_inlet[:, :3], mesh.points, "inlet")
    if "U" not in mesh.point_data or "p" not in mesh.point_data:
        raise ValueError("Native inlet misses velocity/pressure fields")
    velocity_equal = np.array_equal(raw_inlet[:, 4:7], np.asarray(mesh.point_data["U"])[indices])
    pressure_equal = np.array_equal(raw_inlet[:, 3], np.asarray(mesh.point_data["p"])[indices])
    if not velocity_equal or not pressure_equal:
        raise ValueError("NPY inlet point fields differ from source VTP")
    mesh = mesh.triangulate()
    faces = np.asarray(mesh.faces).reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise ValueError("Native inlet did not triangulate")
    result = triangle_flux(mesh.points, faces[:, 1:], mesh.point_data["U"])
    massflow = float(condition)
    result.update(alignment=alignment, velocity_field_exact=True, pressure_field_exact=True,
                  prescribed_mass_flow_kg_s=massflow,
                  inferred_density_kg_m3=massflow/result["absolute_volume_flux_m3_s"],
                  mass_flow_at_1050_kg_s=1050*result["absolute_volume_flux_m3_s"],
                  mass_flow_at_local_density_kg_s=RHO_BLOOD*result["absolute_volume_flux_m3_s"],
                  relative_mass_flow_error_at_1050=abs(1050*result["absolute_volume_flux_m3_s"]/massflow-1),
                  inlet_speed_m_s=quantiles(np.linalg.norm(raw_inlet[:, 4:7], axis=1)))
    return result


def fetch_supplemental(cases, output, archive_root, revision, max_bytes=150*1024**2,
                       report_root=None, report_stem="data_audit_vtu", workers=1,
                       selection_label="Training-only min/lower-median/max native wall point count; numeric case tiebreak"):
    """Download only selected training VTU members; no existing raw files touched."""
    members = []
    archive_metadata = {}
    for path in sorted(archive_root.glob("archive_*_directory.json")):
        archive = json.loads(path.read_text())
        for member in archive["members"]:
            if member["name"] in {f"{c}/VTK/m=0.001/internal.vtu" for c in cases}:
                if archive["revision"] != revision:
                    raise ValueError("ZIP directory revision differs from acquisition")
                members.append(dict(member, archive=archive["archive"],
                                    archive_directory_sha256=sha(path)))
                archive_metadata[archive["archive"]] = archive
    if len(members) != len(cases):
        raise ValueError("Missing or duplicate selected source VTU")
    plan = {"cases": cases, "selection": selection_label,
            "revision": revision, "members": members,
            "compressed_bytes": sum(m["compressed_bytes"] for m in members),
            "maximum_requested_network_bytes": max_bytes,
            "purpose": "Acquire original volume connectivity for a geometry-only active-point policy; acquisition itself does not inspect targets"}
    if plan["compressed_bytes"] > max_bytes:
        raise ValueError("Supplemental selection exceeds authorized budget")
    output.mkdir(parents=True, exist_ok=True)
    report_root = report_root or output.parent
    plan_path = report_root / f"{report_stem}_acquisition_plan.json"
    write_json(plan_path, plan)  # Written before the first network request.
    budget_path = report_root / f"{report_stem}_network_budget.json"
    prior_budget = json.loads(budget_path.read_text()) if budget_path.is_file() else {}
    if prior_budget and prior_budget.get("plan_sha256") != sha(plan_path):
        raise ValueError("Existing network budget belongs to a different frozen plan")
    total_requested = prior_budget.get("requested_bytes", 0)
    total_received = 0
    records = []
    lock = threading.Lock()

    def fetch(archive, start, length):
        nonlocal total_requested, total_received
        archive_size = archive_metadata[archive]["archive_bytes"]
        end = start + length - 1
        if not 0 <= start <= end < archive_size or length > max_bytes:
            raise ValueError("Invalid archive range")
        with lock:
            if total_requested + length > max_bytes:
                raise ValueError("Supplemental request budget exceeded")
            total_requested += length
            write_json(budget_path, {"plan_sha256": sha(plan_path), "requested_bytes": total_requested,
                                    "maximum_requested_network_bytes": max_bytes})
        url = (f"https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/resolve/{revision}/{archive}"
               f"?training_audit_range={start}-{end}")
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                       "User-Agent": "Aneumo-training-data-audit/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{archive_size}":
                raise ValueError("Server did not return the exact requested ZIP range")
            payload = response.read(length+1)
        with lock:
            total_received += len(payload)
        if len(payload) != length:
            raise ValueError("Incorrect range length")
        return payload

    def download(member):
        path_parts = PurePosixPath(member["name"])
        if path_parts.is_absolute() or ".." in path_parts.parts:
            raise ValueError("Unsafe member path")
        target = output.joinpath(*path_parts.parts)
        reused = target.is_file()
        if reused:
            payload = target.read_bytes()
        else:
            header = struct.unpack("<4s5H3I2H", fetch(member["archive"], member["header_offset"], 30))
            if header[0] != b"PK\x03\x04" or header[2] & 1 or header[3] != member["compression"]:
                raise ValueError("ZIP local header differs from frozen directory")
            n_name, n_extra = header[-2:]
            body = fetch(member["archive"], member["header_offset"]+30,
                         n_name+n_extra+member["compressed_bytes"])
            if body[:n_name].decode("utf-8" if header[2] & 2048 else "cp437") != member["name"]:
                raise ValueError("ZIP local member name differs")
            compressed = body[n_name+n_extra:]
            if member["compression"] == 8:
                inflater = zlib.decompressobj(-15)
                payload = inflater.decompress(compressed, member["uncompressed_bytes"]+1)
                if not inflater.eof or inflater.unconsumed_tail or inflater.unused_data:
                    raise ValueError("Malformed/oversize deflate member")
            elif member["compression"] == 0:
                payload = compressed
            else:
                raise ValueError("Unsupported ZIP compression")
        if (len(payload) != member["uncompressed_bytes"] or
                zlib.crc32(payload) & 0xffffffff != member["crc32"] or b"<VTKFile" not in payload[:1024]):
            raise ValueError("Original VTU failed size/CRC/type verification")
        if not reused:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(payload)
        record = dict(member, sha256=hashlib.sha256(payload).hexdigest(), reused=reused,
                      source_url=f"https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/resolve/{revision}/{member['archive']}")
        print(f"Verified original internal.vtu for frozen case {path_parts.parts[0]}", flush=True)
        return record

    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(download, member): member for member in members}
        for future in concurrent.futures.as_completed(pending):
            try:
                records.append(future.result())
            except Exception as exc:
                failures.append({"name": pending[future]["name"], "error": f"{type(exc).__name__}: {exc}"})
    report = {"complete": not failures and len(records) == len(members), "revision": revision, "plan_sha256": sha(plan_path),
              "requested_network_bytes": total_requested, "received_network_bytes": total_received,
              "verified_files": sorted(records, key=lambda r: r["name"]), "failures": failures}
    write_json(report_root/f"{report_stem}_acquisition.json", report)
    if failures:
        raise RuntimeError(f"Failed {len(failures)} original VTU acquisitions; see persisted report")
    return report


def zero_geometry(raw, source_vtu=None, boundary_mesh_paths=None):
    xyz, velocity = raw["internal"][:, :3], raw["internal"][:, 4:7]
    zero = np.all(velocity == 0, axis=1)
    result = {"raw_zero_count": int(zero.sum()), "raw_point_count": len(zero),
              "raw_zero_fraction": float(zero.mean()), "speed_m_s": quantiles(np.linalg.norm(velocity, axis=1)),
              "xyz_extent_m": np.ptp(xyz, axis=0).tolist(), "zero_distances_to_boundary_vertices_m": {}}
    if boundary_mesh_paths:
        result["native_boundary_polygon_usage"] = {region: polygon_usage(path)
                                                   for region, path in boundary_mesh_paths.items()}
    for region in ("wall", "inlet", "outlet"):
        distances = cKDTree(raw[region][:, :3]).query(xyz[zero])[0]
        result["zero_distances_to_boundary_vertices_m"][region] = {
            "quantiles": quantiles(distances), "within_1e_10_m": int((distances <= 1e-10).sum())}
    if source_vtu is not None:
        import pyvista as pv
        mesh = pv.read(source_vtu)
        # Native exports contain coincident points. Exact source row order is
        # stronger evidence than an ambiguous nearest-neighbor bijection.
        if np.array_equal(xyz, np.asarray(mesh.points)):
            indices = np.arange(len(xyz))
            alignment = {"mesh_order_identical": True, "maximum_matching_distance_m": 0.,
                         "method": "exact full coordinate row equality; preserves coincident-point identities"}
        else:
            indices, alignment = match_mesh_points(xyz, mesh.points, "internal")
        if "U" not in mesh.point_data or "p" not in mesh.point_data:
            raise ValueError("Source internal VTU lacks point U/p")
        source_velocity = np.asarray(mesh.point_data["U"])[indices]
        source_pressure = np.asarray(mesh.point_data["p"])[indices]
        u_equal, p_equal = np.array_equal(velocity, source_velocity), np.array_equal(raw["internal"][:, 3], source_pressure)
        if not u_equal or not p_equal:
            raise ValueError("Raw internal NPY does not equal original VTU point fields")
        result["source_vtu"] = {"sha256": sha(source_vtu), "alignment": alignment,
                                "n_cells": mesh.n_cells, "point_fields": list(mesh.point_data),
                                "cell_fields": list(mesh.cell_data), "velocity_exact": u_equal,
                                "pressure_exact": p_equal,
                                "zero_mask_exact": bool(np.array_equal(zero, np.all(source_velocity == 0, axis=1)))}
        # Incidence detects unused export points without treating them as invalid by fiat.
        used = np.zeros(mesh.n_points, dtype=bool)
        used[np.unique(mesh.cell_connectivity)] = True
        unused = immutable_complement(used)
        nonzero = immutable_complement(zero)
        used.flags.writeable = zero.flags.writeable = False
        result["source_vtu"]["unused_mesh_points"] = int(unused.sum())
        result["source_vtu"]["cell_types"] = {str(int(t)): int(n) for t, n in zip(*np.unique(mesh.celltypes, return_counts=True))}
        result["source_vtu"]["zero_points_unused_by_cells"] = int(np.logical_and(unused[indices], zero).sum())
        result["source_vtu"]["nonzero_points_unused_by_cells"] = int(np.logical_and(unused[indices], nonzero).sum())
        result["source_vtu"]["used_zero_points"] = int((used[indices] & zero).sum())
        result["source_vtu"]["coincident_fields_all_exported_points"] = coincident_field_conflicts(xyz, velocity)
        result["source_vtu"]["coincident_fields_active_points"] = coincident_field_conflicts(xyz[used[indices]], velocity[used[indices]])
        if "U" in mesh.cell_data:
            cell_velocity = np.asarray(mesh.cell_data["U"])
            result["source_vtu"]["zero_velocity_cells"] = int(np.all(cell_velocity == 0, axis=1).sum())
            result["source_vtu"]["cell_speed_m_s"] = quantiles(np.linalg.norm(cell_velocity, axis=1))
        # Native surface point distances are distinct from nearest wall vertices.
        surface = mesh.extract_surface(algorithm="dataset_surface")
        boundary_distance = cKDTree(surface.points).query(xyz[zero])[0]
        result["source_vtu"]["zero_points_on_any_native_volume_boundary_vertex"] = int((boundary_distance <= 1e-10).sum())
        result["source_vtu"]["zero_distance_to_native_volume_boundary_vertices_m"] = quantiles(boundary_distance)
        result["source_vtu"]["used_zero_points_on_native_volume_boundary_vertex"] = int(
            (used[indices][zero] & (boundary_distance <= 1e-10)).sum())
        wall_distance = cKDTree(raw["wall"][:, :3]).query(xyz[zero])[0]
        result["source_vtu"]["used_zero_points_matching_wall_vertices"] = int(
            (used[indices][zero] & (wall_distance <= 1e-10)).sum())
        result["source_vtu"]["unused_point_policy"] = "Preserved exactly; an explicit target-domain policy is needed before physical volumetric accuracy claims."
    return result


def audit(manifest_path, working_set, raw_root, output_dir, fetch_source_vtu=False, native_volume_root=None):
    if sys.version_info >= (3, 14) and np.lib.NumpyVersion(np.__version__) < np.lib.NumpyVersion("2.3.0"):
        raise RuntimeError("Python 3.14 requires compatible NumPy; this workspace's NumPy 2.2.6 mutates large local boolean arrays during unary inversion. Use the isolated preprocessing environment.")
    manifest_path, working_set, raw_root, output_dir = map(Path, (manifest_path, working_set, raw_root, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    rows = train_rows(manifest)
    preprocessing_path = working_set/"preprocessing_manifest.json"
    preprocessing = json.loads(preprocessing_path.read_text())
    active_preprocessing = preprocessing.get("kind") == "aneumo_active_volume_preprocessing"
    if active_preprocessing and native_volume_root is None:
        raise ValueError("Active-volume audit requires explicit --native-volume-root")
    native_volume_root = Path(native_volume_root) if native_volume_root is not None else None
    samples = {s["case_id"]: s for s in preprocessing["samples"]}
    selected = selected_cases(rows, preprocessing)
    source_plan = json.loads((working_set/"sources/provisional_acquisition_plan.json").read_text())
    supplemental = output_dir/"data_audit_supplemental"
    if fetch_source_vtu:
        fetch_supplemental(selected, supplemental, ROOT/"benchmarks/ancestry_recovery_20261004", source_plan["hf_revision"])
    report = {"schema_version": 1, "kind": "training_parent_data_audit", "passed": False,
              "created_at": datetime.now(timezone.utc).isoformat(), "manifest_sha256": sha(manifest_path),
              "inventory_sha256": manifest["inventory_sha256"],
              "preprocessing_manifest_sha256": sha(preprocessing_path), "script_sha256": sha(__file__),
              "source_revision": source_plan["hf_revision"], "partitions_opened": ["train"],
              "versions": {"python": platform.python_version(), "numpy": np.__version__},
              "active_volume_preprocessing": active_preprocessing,
              "training_cases": len(rows), "training_parents": len({r['parent_id'] for r in rows}),
              "selected_detailed_cases": selected, "selected_case_hashes": {},
              "blockers": [], "cautions": [], "cases": [], "detailed": {},
              "fluid_assumptions": {"local_rho_kg_m3": RHO_BLOOD, "local_mu_Pa_s": MU_BLOOD,
                                    "provenance": FLUID_PROVENANCE},
              "scope": "Velocity-only source/processing consistency gate; not independent CFD validity or clinical validation"}
    for row in rows:
        case, condition = row["case_id"], row["condition"]
        metadata = samples[case]
        try:
            path = working_set/row["path"]
            if sha(path) != row["sha256"] or sha(path) != metadata["output_sha256"]:
                raise ValueError("Prepared file hash differs from frozen manifest/preprocessing")
            raw_records = {r["name"]: r for r in metadata["raw_files"]}
            for name, record in raw_records.items():
                raw_path = (native_volume_root if name.endswith("/internal.vtu") and native_volume_root is not None else raw_root)/name
                if raw_path.stat().st_size != record["size_bytes"] or sha(raw_path) != record["sha256"]:
                    raise ValueError(f"Raw file hash/size changed: {name}")
            raw = {region: np.load(raw_root/f"{case}/npy/m={condition}/array_{region}_{case}.npy", allow_pickle=False)
                   for region in ("internal", "wall", "inlet", "outlet")}
            with np.load(path, allow_pickle=False) as prepared:
                indices = prepared["idx_interior"]
                active_checks = None
                if active_preprocessing:
                    from scripts.prepare_active_volume_dataset import read_volume_mesh, align_and_select_volume
                    native_path = native_volume_root/f"{case}/VTK/m={condition}/internal.vtu"
                    eligible, active_mask, description = align_and_select_volume(
                        raw["internal"], read_volume_mesh(native_path.read_bytes()))
                    expected = eligible[interior_indices(len(eligible), case, condition)]
                    if (not np.array_equal(prepared["active_source_point_mask"], active_mask)
                            or not np.all(active_mask[indices] == 1)
                            or description["active_mask_sha256"] != metadata["active_volume"]["active_mask_sha256"]
                            or description["field_values_used_for_eligibility"]):
                        raise ValueError("Prepared samples/mask differ from geometry-only native-volume eligibility")
                    active_checks = {"mask_recomputed_from_native_3d_cells": True,
                                     "all_sampled_indices_incident_to_volume_cells": True,
                                     "active_mask_sha256": description["active_mask_sha256"],
                                     "n_active_points": len(eligible), "n_excluded_points": len(active_mask)-len(eligible),
                                     "field_values_used_for_eligibility": False}
                else:
                    expected = interior_indices(len(raw["internal"]), case, condition)
                if not np.array_equal(indices, expected):
                    raise ValueError("Stored indices differ from recorded deterministic sampling")
                if hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest() != metadata["selected_indices_sha256"]:
                    raise ValueError("Stored index hash differs from preprocessing")
                verify_prepared(raw, prepared, indices)
                if str(prepared["parent_id"].item()) != row["parent_id"]:
                    raise ValueError("Prepared parent differs from frozen manifest")
                raw_zero = np.all(raw["internal"][:, 4:7] == 0, axis=1)
                sampled_zero = np.all(prepared["interior"][:, 4:7] == 0, axis=1)
                if not np.array_equal(sampled_zero, raw_zero[indices]):
                    raise ValueError("Processing changed the exact-zero velocity mask")
                record = {"case_id": case, "parent_id": row["parent_id"], "npz_sha256": row["sha256"],
                          "sampled_rows_exact": True, "source_hashes_verified": len(raw_records),
                          "raw_interior_points": len(raw_zero), "sampled_interior_points": len(indices),
                          "raw_zero_count": int(raw_zero.sum()), "raw_zero_fraction": float(raw_zero.mean()),
                          "sampled_zero_count": int(sampled_zero.sum()), "sampled_zero_fraction": float(sampled_zero.mean()),
                          "wall_velocity_max_m_s": float(np.linalg.norm(raw["wall"][:, 4:7], axis=1).max()),
                          "active_volume": active_checks,
                          "inlet": native_inlet(raw["inlet"], raw_root/f"{case}/VTK/m={condition}/inlet.vtp", condition)}
            if record["inlet"]["relative_mass_flow_error_at_1050"] > 1e-4:
                raise ValueError("Native inlet integrated flux does not match prescribed mass flow at rho=1050")
            report["cases"].append(record)
            if case in selected:
                vtu = (native_volume_root if native_volume_root is not None else supplemental)/f"{case}/VTK/m={condition}/internal.vtu"
                report["detailed"][case] = zero_geometry(raw, vtu if vtu.is_file() else None,
                    {region: raw_root/f"{case}/VTK/m={condition}/{region}.vtp" for region in ("wall", "inlet")})
                report["selected_case_hashes"][case] = {"npz_sha256": row["sha256"], "raw_source_files": raw_records}
            print(f"Audited training case {case}; {len(report['cases'])}/{len(rows)}", flush=True)
        except Exception as exc:
            report["blockers"].append({"case_id": case, "error": f"{type(exc).__name__}: {exc}"})
    report["cautions"] = [
        "Inlet flux supports rho=1050 kg/m3. Existing local Re uses rho=1060 (0.9524% larger); no constants or labels were changed. Viscosity remains a local assumption.",
        "Exact-zero point velocities originate in released fields; no zeros were removed. Source agreement alone does not prove CFD or interpolation validity.",
        "Boundary distances here are to vertices, not exact distances to triangle surfaces.",
        "Stored WSS is reconstructed from velocity and is not independently validated; exclude it from this velocity-only claim.",
        "Parent IDs identify released base anatomies, not independently verified unique patients."]
    if any("source_vtu" not in d for d in report["detailed"].values()):
        report["cautions"].append("Source internal VTU trace is incomplete; use --fetch-source-vtu to verify original point fields.")
    report["passed"] = not report["blockers"] and len(report["cases"]) == len(rows)
    unused_found = any(d.get("source_vtu", {}).get("unused_mesh_points", 0) > 0
                       for d in report["detailed"].values())
    report["source_processing_consistency_passed"] = report["passed"]
    report["source_consistency_passed"] = report["passed"]
    report["physical_volume_domain_validated"] = bool(active_preprocessing and report["passed"] and
        all(c["active_volume"]["all_sampled_indices_incident_to_volume_cells"] for c in report["cases"]))
    report["source_unused_points_found"] = unused_found
    if unused_found and not active_preprocessing:
        report["passed"] = False
        report["blockers"].append({"scope": "next_physical_velocity_experiment", "error":
            "Prepared interior targets include exact-zero exported points unused by any volume cell. Freeze and apply a geometry-only volume-connectivity policy to a new dataset before parent training."})
        report["cautions"].insert(0,
            "Original internal VTU exports contain unused points that belong to no volume cell, with exact-zero velocity. "
            "Source consistency passes, but treating every exported point as a CFD-volume prediction target is not physically validated. "
            "Any correction must use source mesh connectivity in a separately versioned dataset; no automatic zero removal was performed.")
    elif unused_found and active_preprocessing:
        report["cautions"].insert(0,
            "Original exports contain unused points; the new dataset excludes only nodes not incident to a 3-D volume cell. "
            "All sampled training targets and masks were independently rechecked against native connectivity; legitimate boundary zeros are retained.")
    report["summary"] = {
        "all_54_expected_train_cases_checked": len(report["cases"]) == 54,
        "prepared_rows_equal_sampled_raw": all(c["sampled_rows_exact"] for c in report["cases"]),
        "raw_zero_fraction": quantiles([c["raw_zero_fraction"] for c in report["cases"]]),
        "inferred_density_kg_m3": quantiles([c["inlet"]["inferred_density_kg_m3"] for c in report["cases"]]),
        "max_inlet_relative_mass_flow_error_at_1050": max((c["inlet"]["relative_mass_flow_error_at_1050"] for c in report["cases"]), default=None),
        "no_target_values_changed": True}
    write_json(output_dir/"data_audit.json", report)
    lines = ["# Training-parent data audit", "", f"Gate passed: **{report['passed']}**. Only training targets were opened: {len(rows)} geometries / {report['training_parents']} parents.",
             "", "All checked interior rows preserve XYZ, pressure and velocity together under the stored sampling indices; boundary arrays and source hashes are checked in full.",
             "", f"Source/processing consistency: **{report['source_consistency_passed']}**. Active volume-domain validation: **{report['physical_volume_domain_validated']}**. This validates sampling-domain membership, not the independent accuracy of CFD fields.",
             "", "## Detailed source checks", "", "| Case | Raw zero points | Raw points | Native VTU fields exact | Zero points unused by cells | Used zero points on native boundary |", "|---|---:|---:|---|---:|---:|"]
    for case, detail in report["detailed"].items():
        source = detail.get("source_vtu", {})
        lines.append(f"| {case} | {detail['raw_zero_count']} | {detail['raw_point_count']} | {source.get('velocity_exact', 'not fetched')} | {source.get('zero_points_unused_by_cells', 'not checked')} | {source.get('used_zero_points_on_native_volume_boundary_vertex', 'not checked')} |")
    lines += ["", "## Cautions", "", *[f"- {c}" for c in report["cautions"]], "", "## Blockers", "",
              *( [f"- {b}" for b in report["blockers"]] or ["None for the stated source-consistent, velocity-only training task."]),
              "", "Full values, source hashes, source URLs, and selection rule are in `data_audit.json` and `data_audit_vtu_acquisition*.json`."]
    (output_dir/"data_audit.md").write_text("\n".join(lines)+"\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--working-set", required=True, type=Path)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fetch-source-vtu", action="store_true")
    parser.add_argument("--fetch-volume-cohort-only", action="store_true")
    parser.add_argument("--native-volume-root", type=Path)
    parser.add_argument("--volume-workers", type=int, default=6)
    args = parser.parse_args(argv)
    if args.fetch_volume_cohort_only:
        if args.native_volume_root is None:
            parser.error("--fetch-volume-cohort-only requires --native-volume-root")
        manifest = json.loads(args.manifest.read_text())
        train_rows(manifest)  # Validate unchanged ancestry partition metadata; no targets opened.
        cases = sorted({r["case_id"] for r in manifest["rows"]}, key=int)
        plan = json.loads((args.working_set/"sources/provisional_acquisition_plan.json").read_text())
        fetch_supplemental(cases, args.native_volume_root, ROOT/"benchmarks/ancestry_recovery_20261004",
                          plan["hf_revision"], max_bytes=2*1024**3, report_root=args.output_dir,
                          report_stem="data_audit_volume", workers=args.volume_workers,
                          selection_label="All exact 90 frozen manifest cases; unchanged parent roles; geometry-only preprocessing rule selected using training cases")
        return 0
    result = audit(args.manifest, args.working_set, args.raw_root, args.output_dir, args.fetch_source_vtu, args.native_volume_root)
    print(json.dumps({k: result[k] for k in ("passed", "summary", "blockers")}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
