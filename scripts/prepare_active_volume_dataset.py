"""Versioned Aneumo preprocessing restricted to vertices of 3-D volume cells.

Eligibility depends only on native mesh connectivity, never velocity, pressure,
distance, or model performance. Native point ordering and all exported fields
must exactly match the raw NPY before any selection. Valid zero-velocity boundary
vertices remain eligible. Existing raw and prepared datasets are never modified.

Derived WSS is recomputed using all eligible source points solely for schema
compatibility; it remains unvalidated and excluded from velocity model claims.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
import tempfile

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_ancestry_dataset import (
    REGIONS, _acquisition, _json_bytes, _path, _sha, _write_json,
    derive_wss, inlet_geometry, interior_indices, load_region, match_mesh_points,
    read_inlet_mesh, read_selection, read_wall_mesh, verified_bytes,
)
from src.constants import RHO_BLOOD, MU_BLOOD, FLUID_PROVENANCE

POLICY = "Vertex is eligible if and only if incident to at least one native cell of topological dimension 3"
VERSION = "active_volume_cells_v1"


def check_numeric_runtime():
    """Refuse the locally observed unsupported Python/NumPy combination."""
    if sys.version_info >= (3, 14) and np.lib.NumpyVersion(np.__version__) < np.lib.NumpyVersion("2.3.0"):
        raise RuntimeError("Python 3.14 requires a compatible NumPy build; the local NumPy 2.2/Python 3.14 combination corrupts boolean inputs. Use the verified preprocessing environment.")
    probe = np.arange(100003) % 3 == 0
    expected = probe.copy()

    def inverse_count(array):
        return int(np.count_nonzero(~array))

    actual = inverse_count(probe)
    if not np.array_equal(probe, expected) or actual != len(expected) - int(expected.sum()):
        raise RuntimeError("NumPy boolean inversion mutated its input or produced an inconsistent count")
    return {"boolean_inversion_preserves_input": True, "probe_points": len(probe)}


def active_point_mask(n_points, cell_types, cell_dimensions, offsets, connectivity):
    """Return immutable uint8 eligibility from cell incidence, without field access."""
    types, offsets, connectivity = map(np.asarray, (cell_types, offsets, connectivity))
    if not isinstance(n_points, int) or n_points < 1:
        raise ValueError("Native point count must be a positive integer")
    if (types.ndim != 1 or not len(types) or offsets.shape != (len(types) + 1,)
            or connectivity.ndim != 1 or not len(connectivity)
            or not all(np.issubdtype(array.dtype, np.integer) for array in (types, offsets, connectivity))):
        raise ValueError("Malformed native cell types, offsets or connectivity")
    if (offsets[0] != 0 or offsets[-1] != len(connectivity)
            or np.any(np.diff(offsets) <= 0) or np.any(connectivity < 0)
            or np.any(connectivity >= n_points)):
        raise ValueError("Invalid native cell offsets or out-of-range point connectivity")
    unique_types = {int(kind) for kind in np.unique(types)}
    if set(cell_dimensions) != unique_types or any(
            not isinstance(dimension, (int, np.integer)) or dimension not in (0, 1, 2, 3)
            for dimension in cell_dimensions.values()):
        raise ValueError("Every native cell type needs a verified topological dimension")
    is_volume = np.asarray([cell_dimensions[int(kind)] == 3 for kind in types], dtype=bool)
    if not np.any(is_volume):
        raise ValueError("Native mesh contains no 3-D volume cells")
    eligible_connectivity = connectivity[np.repeat(is_volume, np.diff(offsets))]
    mask = np.zeros(n_points, dtype=np.uint8)
    mask[np.unique(eligible_connectivity)] = 1
    mask = np.frombuffer(mask.tobytes(), dtype=np.uint8)
    types_count, counts = np.unique(types, return_counts=True)
    description = {"policy": POLICY, "version": VERSION, "n_source_points": n_points,
                   "n_active_points": int(mask.sum()), "n_excluded_points": int(n_points - mask.sum()),
                   "n_volume_cells": int(is_volume.sum()), "n_total_cells": len(types),
                   "cell_types": {str(int(kind)): {"count": int(count), "dimension": int(cell_dimensions[int(kind)])}
                                  for kind, count in zip(types_count, counts)},
                   "active_mask_sha256": _sha(mask.tobytes()), "active_mask_encoding": "one uint8 byte per original source point; 1=eligible, 0=excluded",
                   "cell_types_sha256": _sha(types.astype("<i8").tobytes()),
                   "cell_offsets_sha256": _sha(offsets.astype("<i8").tobytes()),
                   "cell_connectivity_sha256": _sha(connectivity.astype("<i8").tobytes()),
                   "field_values_used_for_eligibility": False}
    return mask, description


def read_volume_mesh(payload):
    """Parse exactly the verified native bytes; obtain dimensions from VTK cells."""
    try:
        import pyvista as pv
    except ImportError as exc:
        raise RuntimeError("Native volume preprocessing requires PyVista/VTK") from exc
    with tempfile.TemporaryDirectory(prefix="aneumo-active-volume-") as directory:
        path = Path(directory) / "internal.vtu"
        path.write_bytes(payload)
        mesh = pv.read(path)
    if not isinstance(mesh, pv.UnstructuredGrid):
        raise ValueError("Native volume must be a VTK unstructured grid")
    if "U" not in mesh.point_data or "p" not in mesh.point_data:
        raise ValueError("Native volume must contain point-aligned U and p fields")
    types = np.asarray(mesh.celltypes).copy()
    dimensions = {int(kind): int(mesh.get_cell(int(np.flatnonzero(types == kind)[0])).dimension)
                  for kind in np.unique(types)}
    return {"points": np.asarray(mesh.points).copy(),
            "velocity": np.asarray(mesh.point_data["U"]).copy(),
            "pressure": np.asarray(mesh.point_data["p"]).copy(), "cell_types": types,
            "cell_dimensions": dimensions, "offsets": np.asarray(mesh.offset).copy(),
            "connectivity": np.asarray(mesh.cell_connectivity).copy()}


def align_and_select_volume(raw, volume):
    """Require exact native row correspondence, preserving duplicate coordinates."""
    points, velocity, pressure = (np.asarray(volume[key]) for key in ("points", "velocity", "pressure"))
    if pressure.shape == (len(raw), 1):
        pressure = pressure[:, 0]
    if (raw.ndim != 2 or raw.shape[1] != 7 or points.shape != (len(raw), 3)
            or velocity.shape != (len(raw), 3) or pressure.shape != (len(raw),)
            or not all(np.isfinite(array).all() for array in (raw, points, velocity, pressure))):
        raise ValueError("Malformed/nonfinite native fields or raw arrays")
    if not np.array_equal(points, raw[:, :3]):
        raise ValueError("Native xyz is not exactly row-aligned with NPY; no nearest-neighbor remapping allowed")
    if not np.array_equal(velocity, raw[:, 4:7]):
        raise ValueError("Native U is not exactly row-aligned with NPY")
    if not np.array_equal(pressure, raw[:, 3]):
        raise ValueError("Native p is not exactly row-aligned with NPY")
    mask, description = active_point_mask(len(raw), volume["cell_types"], volume["cell_dimensions"],
                                          volume["offsets"], volume["connectivity"])
    description["native_npy_alignment"] = {"xyz_exact": True, "velocity_exact": True,
                                            "pressure_exact": True, "row_order_identical": True,
                                            "method": "Exact rowwise equality; no coordinate deduplication or nearest-neighbor matching"}
    eligible_indices = np.flatnonzero(mask)
    return eligible_indices, mask, description


def _volume_acquisition(plan_path, report_path, selection):
    plan, plan_bytes = _json_bytes(plan_path)
    report, report_bytes = _json_bytes(report_path)
    revision = selection["plan"]["hf_revision"]
    expected_names = {f"{case}/VTK/m={flow}/internal.vtu" for case in selection["cases"]
                      for flow in selection["conditions"]}
    members = {row["name"]: row for row in plan.get("members", [])}
    if (plan.get("revision") != revision or set(members) != expected_names
            or len(members) != len(plan.get("members", []))
            or set(map(str, plan.get("cases", []))) != set(selection["cases"])
            or len(plan.get("cases", [])) != len(selection["cases"])):
        raise ValueError("Volume plan must cover the exact frozen cases/flows at the same source revision")
    if (report.get("complete") is not True or report.get("failures")
            or report.get("revision") != revision or report.get("plan_sha256") != _sha(plan_bytes)):
        raise ValueError("Native volume acquisition incomplete or inconsistent with frozen plan")
    records = {}
    for row in report.get("verified_files", []):
        name = row.get("name")
        if name not in members or name in records:
            raise ValueError("Unselected or duplicate acquired native volume")
        for key, value in members[name].items():
            if row.get(key) != value:
                raise ValueError(f"Native volume acquisition member differs from plan: {name}/{key}")
        if (not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", "")))
                or row.get("source_url") != f"https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/resolve/{revision}/{row['archive']}"):
            raise ValueError("Native volume acquisition requires content hash and immutable official source URL")
        records[name] = row
    if set(records) != expected_names:
        raise ValueError("Native volume acquisition lacks exact case/flow coverage")
    return records, [(Path(plan_path), plan_bytes), (Path(report_path), report_bytes)]


def _load_sources(raw_root, native_volume_root, selection_plan, parent_map, volume_plan, volume_acquisition):
    selection = read_selection(selection_plan, parent_map)
    raw_report_path = raw_root.parent / "raw_acquisition_manifest.json"
    raw_records, raw_report = _acquisition(raw_report_path, selection["plan"], selection["plan_bytes"], selection["members"])
    records = dict(raw_records)
    sources = [(selection_plan, selection["plan_bytes"]), (parent_map, selection["mapping_bytes"]), (raw_report_path, raw_report)]
    for region in ("wall", "inlet"):
        plan_path = selection_plan.parent / f"{region}_vtp_acquisition_plan.json"
        plan, payload = _json_bytes(plan_path)
        members = {row["name"]: row for row in plan.get("members", [])}
        expected = {f"{case}/VTK/m={flow}/{region}.vtp" for case in selection["cases"] for flow in selection["conditions"]}
        if (set(members) != expected or len(members) != len(plan.get("members", []))
                or plan.get("hf_revision") != selection["plan"]["hf_revision"]
                or plan.get("original_selection_plan_sha256") != _sha(selection["plan_bytes"])):
            raise ValueError("Native wall/inlet plan differs from the exact original selection")
        for name, row in members.items():
            case = name.split("/")[0]
            if str(row.get("case_id")) != case or str(row.get("parent_id")) != selection["mapping"][case]["parent_id"]:
                raise ValueError("Native wall/inlet ancestry differs from selection")
        report_path = raw_root.parent / f"{region}_acquisition_manifest.json"
        verified, report_bytes = _acquisition(report_path, plan, payload, members)
        records.update(verified)
        sources.extend([(plan_path, payload), (report_path, report_bytes)])
    volume_records, volume_sources = _volume_acquisition(volume_plan, volume_acquisition, selection)
    if set(records).intersection(volume_records):
        raise ValueError("Native volumes alias prior raw sources")
    records.update(volume_records)
    sources.extend(volume_sources)
    paths, inodes = {}, set()
    for name in records:
        path = _path(native_volume_root if name in volume_records else raw_root, name)
        inode = (path.stat().st_dev, path.stat().st_ino)
        if inode in inodes:
            raise ValueError("Source acquisition contains aliased files")
        inodes.add(inode)
        paths[name] = path
    if {path.relative_to(raw_root).as_posix() for path in raw_root.rglob("*.npy")} != set(raw_records):
        raise ValueError("Raw NPY inventory differs from exact selection")
    if {path.relative_to(native_volume_root).as_posix() for path in native_volume_root.rglob("*.vtu")} != set(volume_records):
        raise ValueError("Native volume inventory differs from exact selection")
    if len({path.name for path, _ in sources}) != len(sources):
        raise ValueError("Source provenance snapshot filenames must be unique")
    return selection, records, paths, sources


def prepare_active_dataset(raw_root, native_volume_root, output_root, selection_plan, parent_map,
                           volume_plan, volume_acquisition, *, mesh_reader=None, inlet_reader=None,
                           volume_reader=None, n_interior=30000, seed=1234):
    runtime_check = check_numeric_runtime()
    raw_root, native_volume_root, output_root = [Path(value).expanduser().resolve()
                                                for value in (raw_root, native_volume_root, output_root)]
    selection_plan, parent_map, volume_plan, volume_acquisition = [Path(value).resolve()
                          for value in (selection_plan, parent_map, volume_plan, volume_acquisition)]
    if output_root.exists():
        raise FileExistsError("Active-volume output directory must be new")
    if (not raw_root.is_dir() or not native_volume_root.is_dir()
            or output_root.is_relative_to(raw_root) or output_root.is_relative_to(native_volume_root)):
        raise ValueError("Use existing source roots and a new isolated output root")
    if not isinstance(n_interior, int) or n_interior < 1 or not isinstance(seed, int) or seed < 0:
        raise ValueError("Interior limit must be positive and seed nonnegative integers")
    selection, records, paths, sources = _load_sources(raw_root, native_volume_root, selection_plan,
                                                       parent_map, volume_plan, volume_acquisition)
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    if mesh_reader is None or inlet_reader is None or volume_reader is None:
        import pyvista as pv
        versions.update(pyvista=pv.__version__, vtk=str(pv.vtk_version_info))
    mesh_reader, inlet_reader, volume_reader = mesh_reader or read_wall_mesh, inlet_reader or read_inlet_mesh, volume_reader or read_volume_mesh
    implementation = (Path(__file__).resolve(), ROOT / "scripts/prepare_ancestry_dataset.py",
                      ROOT / "src/wss.py", ROOT / "src/constants.py")
    metadata = {"schema_version": 2, "kind": "aneumo_active_volume_preprocessing", "version": VERSION,
                "complete": False, "created_at": datetime.now(timezone.utc).isoformat(),
                "raw_root": str(raw_root), "native_volume_root": str(native_volume_root), "output_root": str(output_root),
                "source_revision": selection["plan"]["hf_revision"], "claim_scope": "velocity-only; derived WSS remains unvalidated",
                "active_point_policy": POLICY, "field_values_used_for_eligibility": False,
                "n_cases": len(selection["cases"]), "n_parents": len({row["parent_id"] for row in selection["mapping"].values()}),
                "ancestry_unit": "Released original/base anatomy ID; not independently verified unique-patient identity",
                "conditions": selection["conditions"], "partitions_assigned": False,
                "partition_policy": "Identities unchanged; preserve existing whole-parent split when generating a new benchmark manifest",
                "versions": versions, "numeric_runtime_check": runtime_check,
                "units": {"xyz": "m", "velocity": "m/s", "pressure": "kinematic m^2/s^2", "wall_wss": "Pa, derived", "condition_m": "prescribed mass flow kg/s"},
                "fluid": {"rho_kg_m3": RHO_BLOOD, "mu_Pa_s": MU_BLOOD, "provenance": FLUID_PROVENANCE,
                          "policy": "Legacy constants and Reynolds convention retained unchanged; no physical correction implied"},
                "sampling": {"n_interior": n_interior, "base_seed": seed,
                             "seed_formula": "seed + int(case)*17 + int(round(float(flow)*1e5))",
                             "method": "Uniform permutation of eligible original indices; first min(limit,N), sorted in original source order; all wall/inlet/outlet retained"},
                "wss_limitation": "Quadratic no-slip LSQ from full eligible source volume points and native normals; not validated against solver traction; excluded from velocity-only model claims",
                "source_files": [{"path": str(path), "sha256": _sha(payload), "snapshot": "sources/" + path.name} for path, payload in sources],
                "implementation_sha256": {str(path.relative_to(ROOT)): _sha(path.read_bytes()) for path in implementation}, "samples": []}
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "sources").mkdir()
    for path, payload in sources:
        (output_root / "sources" / path.name).write_bytes(payload)
    _write_json(output_root / "preprocessing_started.json", metadata)
    try:
        for case in selection["cases"]:
            for flow in selection["conditions"]:
                names = {region: f"{case}/npy/m={flow}/array_{region}_{case}.npy" for region in REGIONS}
                regions = {region: load_region(verified_bytes(paths[name], records[name]), name) for region, name in names.items()}
                native_name = f"{case}/VTK/m={flow}/internal.vtu"
                volume = volume_reader(verified_bytes(paths[native_name], records[native_name]))
                eligible, mask, eligibility = align_and_select_volume(regions["internal"], volume)
                active_regions = dict(regions, internal=regions["internal"][eligible])
                wall_name, inlet_name = (f"{case}/VTK/m={flow}/{region}.vtp" for region in ("wall", "inlet"))
                wall_xyz, normals = mesh_reader(verified_bytes(paths[wall_name], records[wall_name]))
                wss, wss_metadata = derive_wss(active_regions, wall_xyz, normals)
                wss_metadata["source"] = "All native 3-D-cell-incident source point velocities and native VTP wall normals"
                inlet_xyz, inlet_area = inlet_reader(verified_bytes(paths[inlet_name], records[inlet_name]))
                _, inlet_alignment = match_mesh_points(regions["inlet"][:, :3], inlet_xyz, "inlet")
                geometry = inlet_geometry(regions["inlet"], inlet_area)
                geometry["native_inlet_alignment"] = inlet_alignment
                selected = eligible[interior_indices(len(eligible), case, flow, n_interior=n_interior, seed=seed)]
                output = {"interior": regions["internal"][selected], "wall": regions["wall"],
                          "wall_wss": wss, "inlet": regions["inlet"], "outlet": regions["outlet"]}
                with np.errstate(over="ignore", invalid="ignore"):
                    output = {key: value.astype(np.float32) for key, value in output.items()}
                if not all(np.isfinite(value).all() for value in output.values()):
                    raise ValueError("Prepared arrays must be finite float32")
                if _sha(mask.tobytes()) != eligibility["active_mask_sha256"] or np.any(mask[selected] != 1):
                    raise ValueError("Eligibility mask changed or ineligible point selected")
                ancestry = selection["mapping"][case]
                output.update(case=int(case), m=float(flow), Re=geometry["Re"], inlet_diameter_m=geometry["diameter_m"],
                              parent_id=np.asarray(ancestry["parent_id"]), wss_status=np.asarray("derived_not_independently_validated"),
                              idx_interior=selected.astype(np.int64), active_source_point_mask=mask,
                              active_mask_sha256=np.asarray(eligibility["active_mask_sha256"]),
                              preprocessing_version=np.asarray(VERSION))
                target = output_root / f"{case}_m{flow}.npz"
                with target.open("xb") as stream:
                    np.savez_compressed(stream, **output)
                metadata["samples"].append({"case_id": case, "condition": flow, **ancestry, "output_path": target.name,
                    "output_sha256": _sha(target.read_bytes()), "output_size_bytes": target.stat().st_size,
                    "geometry": geometry, "active_volume": eligibility,
                    "raw_region_shapes": {region: list(array.shape) for region, array in regions.items()},
                    "output_interior_points": len(selected), "wall_points": len(wss),
                    "selected_indices_sha256": _sha(selected.astype("<i8").tobytes()),
                    "raw_files": [{"name": name, "sha256": records[name]["sha256"], "size_bytes": records[name]["uncompressed_bytes"]}
                                  for name in [*names.values(), wall_name, inlet_name, native_name]], "wss": wss_metadata})
                print(f"Prepared active case {case}, flow {flow}: {len(eligible)}/{len(mask)} eligible, {len(selected)} sampled; {len(metadata['samples'])} complete", flush=True)
                del regions, active_regions, volume, output
    except Exception as exc:
        _write_json(output_root / "preprocessing_failed.json", {"complete": False, "error": f"{type(exc).__name__}: {exc}",
                    "completed_samples": len(metadata["samples"]), "instruction": "Never train from partial output; use a fresh output root after repair"})
        raise
    metadata["complete"] = True
    metadata["active_volume_totals"] = {key: sum(sample["active_volume"][key] for sample in metadata["samples"])
                                        for key in ("n_source_points", "n_active_points", "n_excluded_points", "n_volume_cells")}
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(output_root / "preprocessing_manifest.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw-root", "native-volume-root", "output-root", "selection-plan", "parent-map", "volume-plan", "volume-acquisition"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--n-interior", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(argv)
    report = prepare_active_dataset(**vars(args))
    print(json.dumps({key: report[key] for key in ("complete", "n_cases", "n_parents", "version", "output_root")}, indent=2))
    return report


if __name__ == "__main__":
    main()
