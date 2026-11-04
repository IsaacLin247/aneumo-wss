"""Build a new velocity working set from a frozen, verified ancestry acquisition.

Requires the four NPY regions and native wall.vtp/inlet.vtp for every selected
case/flow, plus completed raw, wall and inlet acquisition manifests beside
raw-root. Native-mesh acquisition plans live beside selection-plan as
wall_vtp_acquisition_plan.json and inlet_vtp_acquisition_plan.json. Existing
output directories are never reused.

WSS is reconstructed from full-resolution velocity using existing LSQ code and
native mesh normals solely to satisfy the shared sample schema. These labels
are derived, not independently validated, and do not support a WSS claim.
No train/validation/test assignment or model evaluation happens here.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import platform
import re
import sys
import tempfile
import zlib

import numpy as np
import scipy
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import RHO_BLOOD, MU_BLOOD, FLUID_PROVENANCE
from src.wss import lsq_wall_gradient, wss_from_gradient

REGIONS = ("internal", "wall", "inlet", "outlet")
RAW_PATTERN = re.compile(r"([1-9][0-9]*)/npy/m=([^/]+)/array_(internal|wall|inlet|outlet)_([1-9][0-9]*)\.npy")


def _sha(payload):
    return hashlib.sha256(payload).hexdigest()


def _json_bytes(path):
    payload = Path(path).read_bytes()
    return json.loads(payload), payload


def _case(value):
    value = str(value)
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise ValueError("Case IDs must be canonical positive integers")
    return value


def _condition(value):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid flow condition") from exc
    if not number.is_finite() or number <= 0:
        raise ValueError("Flow condition must be finite and positive")
    return format(number.normalize(), "f")


def read_selection(selection_plan, parent_map):
    plan, plan_bytes = _json_bytes(selection_plan)
    parents = plan.get("parents_to_cases")
    if not isinstance(parents, dict) or not parents:
        raise ValueError("Selection plan requires nonempty parents_to_cases")
    cases = {}
    for parent, variants in parents.items():
        if not isinstance(parent, str) or not parent.strip() or parent != parent.strip():
            raise ValueError("Invalid parent ID in selection")
        if not isinstance(variants, list) or not variants:
            raise ValueError("Every selected parent needs explicit cases")
        for value in variants:
            case = _case(value)
            if case in cases:
                raise ValueError(f"Duplicate selected case {case}")
            cases[case] = parent
    mapping_bytes = Path(parent_map).read_bytes()
    reader = csv.DictReader(io.StringIO(mapping_bytes.decode("utf-8-sig")))
    if (not {"case_id", "parent_id", "ancestry_evidence"}.issubset(reader.fieldnames or [])
            or len(reader.fieldnames) != len(set(reader.fieldnames))):
        raise ValueError("Parent map requires unique case_id,parent_id,ancestry_evidence columns")
    mapping = {}
    for row in reader:
        case = _case(row["case_id"])
        if case in mapping or not row["parent_id"].strip() or not row["ancestry_evidence"].strip():
            raise ValueError("Duplicate case or missing parent/evidence in parent map")
        mapping[case] = {"parent_id": row["parent_id"].strip(),
                         "ancestry_evidence": row["ancestry_evidence"].strip()}
    for case, parent in cases.items():
        if case not in mapping or mapping[case]["parent_id"] != parent:
            raise ValueError(f"Selected ancestry disagrees with parent map for case {case}")
    members = plan.get("members")
    if not isinstance(members, list) or not members:
        raise ValueError("Selection plan requires exact raw members")
    expected, coverage = {}, {}
    for member in members:
        name = member.get("name", "")
        match = RAW_PATTERN.fullmatch(name)
        if not match or name in expected:
            raise ValueError("Duplicate or malformed raw member path")
        case, flow, region, embedded = match.groups()
        if case != embedded or _condition(flow) != flow or case not in cases:
            raise ValueError("Raw member identity differs from selection")
        if str(member.get("case_id")) != case or str(member.get("parent_id")) != cases[case]:
            raise ValueError("Raw member parent/case differs from selection")
        expected[name] = member
        coverage.setdefault((case, flow), set()).add(region)
    conditions = {flow for _, flow in coverage}
    if set(coverage) != {(case, flow) for case in cases for flow in conditions}:
        raise ValueError("Selected cases must have complete, identical flow coverage")
    if any(regions != set(REGIONS) for regions in coverage.values()):
        raise ValueError("Every selected case/flow requires all four raw regions")
    if not re.fullmatch(r"[0-9a-f]{40}", str(plan.get("hf_revision", ""))):
        raise ValueError("Selection must identify its immutable dataset revision")
    return {"plan": plan, "plan_bytes": plan_bytes, "mapping_bytes": mapping_bytes,
            "mapping": {case: mapping[case] for case in cases}, "members": expected,
            "cases": sorted(cases, key=int), "conditions": sorted(conditions, key=Decimal)}


def _acquisition(path, plan, plan_bytes, expected):
    report, payload = _json_bytes(path)
    if (report.get("complete") is not True or report.get("failures")
            or report.get("plan_sha256") != _sha(plan_bytes)
            or report.get("source_revision") != plan["hf_revision"]):
        raise ValueError(f"Acquisition is incomplete or does not match its frozen plan: {path}")
    records = {}
    for row in report.get("verified_files", []):
        name = row.get("name")
        if name not in expected or name in records:
            raise ValueError("Acquisition contains duplicate/unselected members")
        original = expected[name]
        for key in ("name", "case_id", "parent_id", "uncompressed_bytes", "crc32", "archive"):
            if row.get(key) != original.get(key):
                raise ValueError(f"Acquired member differs from frozen plan: {name}: {key}")
        if (row.get("source_revision") != plan["hf_revision"]
                or not re.fullmatch(r"[0-9a-f]{64}", str(row.get("sha256", "")))):
            raise ValueError("Acquired member lacks a valid revision/hash")
        records[name] = row
    if records.keys() != expected.keys():
        raise ValueError("Acquisition does not cover the exact selected members")
    return records, payload


def _path(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe raw member path")
    path = root.joinpath(*relative.parts)
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Missing raw member or path escapes raw-root: {path}")
    return path


def verified_bytes(path, record):
    payload = Path(path).read_bytes()
    if (len(payload) != record["uncompressed_bytes"] or _sha(payload) != record["sha256"]
            or (zlib.crc32(payload) & 0xFFFFFFFF) != record["crc32"]):
        raise ValueError(f"Raw file failed size/CRC/SHA verification: {path}")
    return payload


def load_region(payload, label):
    values = np.load(io.BytesIO(payload), allow_pickle=False)
    if (not isinstance(values, np.ndarray) or values.ndim != 2 or values.shape[1] != 7
            or not len(values) or not np.issubdtype(values.dtype, np.floating)
            or not np.isfinite(values).all()):
        raise ValueError(f"{label}: raw region must be finite, nonempty floating (N,7)")
    return values


def interior_indices(n, case, flow, n_interior=30000, seed=1234):
    if n < 1 or n_interior < 1:
        raise ValueError("Interior point counts must be positive")
    local_seed = seed + int(case) * 17 + int(round(float(flow) * 1e5))
    return np.sort(np.random.default_rng(local_seed).permutation(n)[:min(n_interior, n)])


def inlet_geometry(inlet, native_area):
    """Native inlet polygon area and prescribed inlet velocity; no field targets."""
    area = float(native_area)
    if not np.isfinite(area) or area <= 0:
        raise ValueError("Native inlet polygon area must be finite and positive")
    diameter = float(2 * np.sqrt(area / np.pi))
    speed = float(np.linalg.norm(inlet[:, 4:7], axis=1).mean())
    reynolds = RHO_BLOOD * speed * diameter / MU_BLOOD
    if not np.isfinite([area, diameter, speed, reynolds]).all() or min(area, speed) <= 0:
        raise ValueError("Inlet area and prescribed speed must be finite and positive")
    return {"area_m2": area, "diameter_m": diameter, "mean_inlet_speed_m_s": speed,
            "Re": reynolds, "diameter_method": "Native inlet.vtp polygon surface area; equivalent-area diameter"}


def _read_polydata(payload):
    try:
        import pyvista as pv
    except ImportError as exc:
        raise RuntimeError("Native wall normals require PyVista/VTK; install them in the preprocessing environment") from exc
    # Parse exactly the verified bytes, even if the source file changes afterward.
    with tempfile.TemporaryDirectory(prefix="aneumo-wall-") as directory:
        path = Path(directory) / "wall.vtp"
        path.write_bytes(payload)
        return pv.read(path)


def read_wall_mesh(payload):
    mesh = _read_polydata(payload).compute_normals(cell_normals=False, point_normals=True,
                                                 auto_orient_normals=True, split_vertices=False)
    return np.asarray(mesh.points).copy(), np.asarray(mesh.point_data["Normals"]).copy()


def read_inlet_mesh(payload):
    mesh = _read_polydata(payload)
    return np.asarray(mesh.points).copy(), float(mesh.area)


def match_mesh_points(raw_xyz, mesh_xyz, label):
    mesh_xyz = np.asarray(mesh_xyz)
    if (mesh_xyz.shape != raw_xyz.shape or not np.issubdtype(mesh_xyz.dtype, np.floating)
            or not np.isfinite(mesh_xyz).all()):
        raise ValueError(f"Native {label} mesh points are malformed or differ in count")
    tolerance = max(1e-10, float(8 * np.finfo(mesh_xyz.dtype).eps * np.max(np.abs(mesh_xyz))))
    distances, indices = cKDTree(mesh_xyz).query(raw_xyz)
    if distances.max() > tolerance or len(np.unique(indices)) != len(raw_xyz):
        raise ValueError(f"Native {label} mesh cannot be matched one-to-one to NPY coordinates")
    return indices, {"matching_tolerance_m": tolerance,
                     "maximum_matching_distance_m": float(distances.max()),
                     "mesh_order_identical": bool(np.array_equal(indices, np.arange(len(indices))))}


def align_wall_normals(wall_xyz, mesh_xyz, normals):
    mesh_xyz, normals = np.asarray(mesh_xyz), np.asarray(normals)
    if (mesh_xyz.shape != wall_xyz.shape or normals.shape != wall_xyz.shape
            or not np.issubdtype(mesh_xyz.dtype, np.floating)
            or not np.isfinite(mesh_xyz).all() or not np.isfinite(normals).all()):
        raise ValueError("Native wall mesh points/normals are malformed or differ in count")
    lengths = np.linalg.norm(normals, axis=1)
    if not np.allclose(lengths, 1., rtol=0, atol=2e-5):
        raise ValueError("Native wall normals must be finite unit vectors")
    indices, alignment = match_mesh_points(wall_xyz, mesh_xyz, "wall")
    return normals[indices], alignment


def derive_wss(regions, mesh_xyz, normals):
    wall, interior = regions["wall"], regions["internal"]
    if len(interior) < 9:
        raise ValueError("Full-resolution WSS reconstruction needs at least nine interior points")
    if not np.allclose(wall[:, 4:7], 0., rtol=0, atol=1e-8):
        raise ValueError("Existing WSS reconstruction requires a no-slip wall velocity")
    normals, alignment = align_wall_normals(wall[:, :3], mesh_xyz, normals)
    k = min(96, len(interior))
    gradients = lsq_wall_gradient(wall[:, :3], normals, interior[:, :3], interior[:, 4:7],
                                  k=k, band=3e-4, order=2, weighted=False)
    magnitude, _ = wss_from_gradient(gradients, normals, mu=MU_BLOOD)
    if magnitude.shape != (len(wall),) or not np.isfinite(magnitude).all() or (magnitude < 0).any():
        raise ValueError("Derived WSS is nonfinite or not wall-aligned")
    return magnitude, {**alignment, "neighbors": k, "band_m": 3e-4, "order": 2,
                       "weighted": False, "source_interior_points": len(interior),
                       "source": "full-resolution raw interior velocity and native VTP normals",
                       "status": "derived_not_independently_validated"}


def _write_json(path, payload):
    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def prepare_dataset(raw_root, output_root, selection_plan, parent_map, *, mesh_reader=None,
                    inlet_reader=None):
    raw_root = Path(raw_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    selection_plan, parent_map = Path(selection_plan).resolve(), Path(parent_map).resolve()
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    if not raw_root.is_dir() or output_root.is_relative_to(raw_root):
        raise ValueError("Use an existing raw-root and an isolated output root outside it")
    selection = read_selection(selection_plan, parent_map)
    raw_report_path = raw_root.parent / "raw_acquisition_manifest.json"
    raw_records, raw_report_bytes = _acquisition(raw_report_path, selection["plan"],
                                                selection["plan_bytes"], selection["members"])
    all_records, mesh_sources = dict(raw_records), []
    for region in ("wall", "inlet"):
        mesh_plan_path = selection_plan.parent / f"{region}_vtp_acquisition_plan.json"
        mesh_plan, mesh_plan_bytes = _json_bytes(mesh_plan_path)
        expected_meshes = {f"{case}/VTK/m={flow}/{region}.vtp" for case in selection["cases"]
                           for flow in selection["conditions"]}
        mesh_members = {row["name"]: row for row in mesh_plan.get("members", [])}
        if (set(mesh_members) != expected_meshes or len(mesh_members) != len(mesh_plan.get("members", []))
                or mesh_plan.get("hf_revision") != selection["plan"]["hf_revision"]
                or mesh_plan.get("original_selection_plan_sha256") != _sha(selection["plan_bytes"])):
            raise ValueError(f"Native {region} plan must cover every selected case/flow at the same revision")
        for name, row in mesh_members.items():
            case = name.split("/")[0]
            if str(row.get("case_id")) != case or str(row.get("parent_id")) != selection["mapping"][case]["parent_id"]:
                raise ValueError(f"Native {region} member ancestry differs from selection")
        mesh_report_path = raw_root.parent / f"{region}_acquisition_manifest.json"
        mesh_records, mesh_report_bytes = _acquisition(mesh_report_path, mesh_plan, mesh_plan_bytes, mesh_members)
        all_records.update(mesh_records)
        mesh_sources.extend([(mesh_plan_path, mesh_plan_bytes), (mesh_report_path, mesh_report_bytes)])
    paths, inodes = {}, set()
    for name in all_records:
        path = _path(raw_root, name)
        identity = (path.stat().st_dev, path.stat().st_ino)
        if identity in inodes:
            raise ValueError("Raw acquisition contains aliased files")
        paths[name] = path
        inodes.add(identity)
    actual_npys = {p.relative_to(raw_root).as_posix() for p in raw_root.rglob("*.npy")}
    if actual_npys != set(raw_records):
        raise ValueError("Raw NPY inventory differs from the exact frozen selection")
    versions = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__}
    if mesh_reader is None or inlet_reader is None:
        try:
            import pyvista  # noqa: F401 - dependency check before reserving output.
        except ImportError as exc:
            raise RuntimeError("PyVista/VTK is required; no estimated-normal or fabricated-WSS fallback is permitted") from exc
        versions.update(pyvista=pyvista.__version__, vtk=str(pyvista.vtk_version_info))
        mesh_reader = mesh_reader or read_wall_mesh
        inlet_reader = inlet_reader or read_inlet_mesh
    else:
        versions["mesh_reader"] = "explicit injected reader for software verification"
    sources = [(selection_plan, selection["plan_bytes"]), (parent_map, selection["mapping_bytes"]),
               (raw_report_path, raw_report_bytes), *mesh_sources]
    if len({p.name for p, _ in sources}) != len(sources):
        raise ValueError("Source filenames must be distinct to preserve unambiguous provenance snapshots")
    metadata = {"schema_version": 1, "kind": "aneumo_ancestry_preprocessing", "complete": False,
                "created_at": datetime.now(timezone.utc).isoformat(), "raw_root": str(raw_root),
                "output_root": str(output_root), "claim_scope": "velocity-only; no WSS accuracy or physics-validation claim",
                "n_cases": len(selection["cases"]), "n_parents": len({r["parent_id"] for r in selection["mapping"].values()}),
                "ancestry_unit": "released original/base anatomy ID; not independently verified unique-patient identity",
                "conditions": selection["conditions"], "partitions_assigned": False,
                "versions": versions,
                "units": {"xyz": "m", "velocity": "m/s", "pressure": "kinematic m^2/s^2",
                          "wall_wss": "Pa, derived", "condition_m": "prescribed mass flow kg/s"},
                "fluid": {"rho_kg_m3": RHO_BLOOD, "mu_Pa_s": MU_BLOOD, "provenance": FLUID_PROVENANCE},
                "sampling": {"n_interior": 30000, "base_seed": 1234,
                             "seed_formula": "1234 + int(case)*17 + int(round(float(flow)*1e5))",
                             "method": "full permutation, first min(30000,N), sorted indices; all wall/inlet/outlet points"},
                "wss_limitation": "Full-resolution existing quadratic no-slip LSQ with native mesh normals; not independently validated against solver wall traction; excluded from velocity-only model claims.",
                "source_files": [{"path": str(p), "sha256": _sha(b), "snapshot": "sources/" + p.name}
                                 for p, b in sources],
                "implementation_sha256": {str(p.relative_to(ROOT)): _sha(p.read_bytes()) for p in
                                          (Path(__file__).resolve(), ROOT / "src/wss.py", ROOT / "src/constants.py")},
                "samples": []}
    output_root.mkdir(parents=True, exist_ok=False)
    (output_root / "sources").mkdir()
    for path, payload in sources:
        (output_root / "sources" / path.name).write_bytes(payload)
    _write_json(output_root / "preprocessing_started.json", metadata)
    try:
        for case in selection["cases"]:
            for flow in selection["conditions"]:
                names = {region: f"{case}/npy/m={flow}/array_{region}_{case}.npy" for region in REGIONS}
                regions = {region: load_region(verified_bytes(paths[name], raw_records[name]), name)
                           for region, name in names.items()}
                wall_name = f"{case}/VTK/m={flow}/wall.vtp"
                mesh_xyz, normals = mesh_reader(verified_bytes(paths[wall_name], all_records[wall_name]))
                wss, wss_metadata = derive_wss(regions, mesh_xyz, normals)
                inlet_name = f"{case}/VTK/m={flow}/inlet.vtp"
                inlet_xyz, inlet_area = inlet_reader(verified_bytes(paths[inlet_name], all_records[inlet_name]))
                _, inlet_alignment = match_mesh_points(regions["inlet"][:, :3], inlet_xyz, "inlet")
                geometry = inlet_geometry(regions["inlet"], inlet_area)
                geometry["native_inlet_alignment"] = inlet_alignment
                indices = interior_indices(len(regions["internal"]), case, flow)
                output = {"interior": regions["internal"][indices], "wall": regions["wall"],
                          "wall_wss": wss, "inlet": regions["inlet"], "outlet": regions["outlet"]}
                with np.errstate(over="ignore", invalid="ignore"):
                    output = {key: value.astype(np.float32) for key, value in output.items()}
                if not all(np.isfinite(value).all() for value in output.values()):
                    raise ValueError("Raw data/derived WSS cannot be represented as finite float32")
                ancestry = selection["mapping"][case]
                output.update(case=int(case), m=float(flow), Re=geometry["Re"],
                              inlet_diameter_m=geometry["diameter_m"],
                              parent_id=np.asarray(ancestry["parent_id"]),
                              wss_status=np.asarray("derived_not_independently_validated"),
                              idx_interior=indices)
                target = output_root / f"{case}_m{flow}.npz"
                with target.open("xb") as stream:
                    np.savez_compressed(stream, **output)
                metadata["samples"].append({"case_id": case, "condition": flow, **ancestry,
                    "output_path": target.name, "output_sha256": _sha(target.read_bytes()),
                    "output_size_bytes": target.stat().st_size, "geometry": geometry,
                    "raw_region_shapes": {r: list(a.shape) for r, a in regions.items()},
                    "output_interior_points": len(indices), "wall_points": len(wss),
                    "selected_indices_sha256": _sha(indices.astype("<i8").tobytes()),
                    "raw_files": [{"name": name, "sha256": all_records[name]["sha256"],
                                   "size_bytes": all_records[name]["uncompressed_bytes"]}
                                  for name in [*names.values(), wall_name, inlet_name]], "wss": wss_metadata})
                print(f"Prepared case {case}, flow {flow}; {len(metadata['samples'])} samples", flush=True)
    except Exception as exc:
        _write_json(output_root / "preprocessing_failed.json", {"complete": False,
                    "error": f"{type(exc).__name__}: {exc}", "completed_samples": len(metadata["samples"]),
                    "instruction": "Do not train from this partial output; use a new output root after fixing the input."})
        raise
    metadata["complete"] = True
    metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_json(output_root / "preprocessing_manifest.json", metadata)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--selection-plan", required=True)
    parser.add_argument("--parent-map", required=True)
    args = parser.parse_args(argv)
    result = prepare_dataset(args.raw_root, args.output_root, args.selection_plan, args.parent_map)
    print(json.dumps({key: result[key] for key in ("complete", "n_cases", "n_parents", "conditions", "output_root")}, indent=2))
    return result


if __name__ == "__main__":
    main()
