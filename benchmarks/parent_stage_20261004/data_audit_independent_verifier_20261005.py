"""Read-only, geometry-only independent verification; run via remote stdin.

Does not import project preprocessing code, open held-out target arrays, or
write anything on the host being checked. Source point/cell fields are disabled
in the VTK reader. The only NPZ arrays read are masks and source indices.
"""
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import pyvista as pv
from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def identities(manifest):
    return sorted((r["case_id"], r["condition"], r["parent_id"], r["partition"])
                  for r in manifest["rows"])


root = Path.cwd()
original_dir = root/"benchmarks/parent_stage_20261004"
active_dir = root/"benchmarks/parent_active_mesh_20261004"
native_root = root/"data/ancestry30_20261004/native_volume"
working = root/"data/ancestry30_20261004/working_set_active_mesh"
plan_path = original_dir/"data_audit_volume_acquisition_plan.json"
report_path = original_dir/"data_audit_volume_acquisition.json"
plan, acquisition = read(plan_path), read(report_path)
budget = read(original_dir/"data_audit_volume_network_budget.json")
initial_budget = read(root/"runs/parent_preparation_20261004/initial_native_network_budget.json")
main, original = read(active_dir/"main_manifest.json"), read(original_dir/"main_manifest.json")
prep = read(working/"preprocessing_manifest.json")
audit = read(active_dir/"data_audit.json")
assert acquisition["complete"] and not acquisition["failures"]
assert acquisition["plan_sha256"] == digest(plan_path) == budget["plan_sha256"]
assert acquisition["revision"] == plan["revision"] == prep["source_revision"]
assert acquisition["requested_network_bytes"] == budget["requested_bytes"] <= 2*1024**3
assert acquisition["requested_network_bytes"] == initial_budget["requested_bytes"]+acquisition["received_network_bytes"]
assert initial_budget["requested_bytes"] == 460257226+44846252+2097152
assert identities(main) == identities(original)
assert prep["complete"] and prep["field_values_used_for_eligibility"] is False
assert main["data_version"]["preprocessing_manifest_sha256"] == digest(working/"preprocessing_manifest.json")
assert audit["passed"] and audit["source_consistency_passed"] and audit["physical_volume_domain_validated"]
assert audit["partitions_opened"] == ["train"] and audit["training_cases"] == 54
assert audit["manifest_sha256"] == digest(active_dir/"main_manifest.json")
assert audit["inventory_sha256"] == main["inventory_sha256"]

members = {m["name"]: m for m in plan["members"]}
acquired = {m["name"]: m for m in acquisition["verified_files"]}
rows = {r["case_id"]: r for r in main["rows"]}
samples = {s["case_id"]: s for s in prep["samples"]}
assert len(members) == len(acquired) == len(rows) == len(samples) == 90
assert set(members) == set(acquired)
checked, dimensions_seen = [], set()
for case in sorted(rows, key=int):
    row, sample = rows[case], samples[case]
    name = f"{case}/VTK/m={row['condition']}/internal.vtu"
    member, record = members[name], acquired[name]
    for key, value in member.items():
        assert record[key] == value, (case, key)
    path = native_root/name
    payload = path.read_bytes()
    assert len(payload) == record["uncompressed_bytes"]
    assert zlib.crc32(payload)&0xffffffff == record["crc32"]
    assert hashlib.sha256(payload).hexdigest() == record["sha256"]
    del payload

    reader = vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    reader.GetPointDataArraySelection().DisableAllArrays()
    reader.GetCellDataArraySelection().DisableAllArrays()
    reader.Update()
    mesh = pv.wrap(reader.GetOutput())
    assert not list(mesh.point_data) and not list(mesh.cell_data)
    types = np.asarray(mesh.celltypes)
    kinds = np.unique(types)
    dims = {int(t): mesh.get_cell(int(np.flatnonzero(types == t)[0])).dimension for t in kinds}
    dimensions_seen.update(dims.values())
    connectivity, offsets = np.asarray(mesh.cell_connectivity), np.asarray(mesh.offset)
    mask = np.zeros(mesh.n_points, dtype=np.uint8)
    if all(d == 3 for d in dims.values()):
        mask[np.unique(connectivity)] = 1
    else:
        for i, cell_type in enumerate(types):
            if dims[int(cell_type)] == 3:
                mask[connectivity[offsets[i]:offsets[i+1]]] = 1
    geometry = sample["active_volume"]
    assert geometry["field_values_used_for_eligibility"] is False
    assert all(geometry["native_npy_alignment"][k] is True
               for k in ("xyz_exact", "velocity_exact", "pressure_exact", "row_order_identical"))
    assert hashlib.sha256(mask.tobytes()).hexdigest() == geometry["active_mask_sha256"]
    assert int(mask.sum()) == geometry["n_active_points"]
    assert mesh.n_points-int(mask.sum()) == geometry["n_excluded_points"]
    npz_path = working/row["path"]
    assert digest(npz_path) == row["sha256"] == sample["output_sha256"]
    assert npz_path.stat().st_size == row["size_bytes"] == sample["output_size_bytes"]
    with np.load(npz_path, allow_pickle=False) as data:
        stored_mask = data["active_source_point_mask"]
        indices = data["idx_interior"]
        assert np.array_equal(mask, stored_mask)
        assert np.all(mask[indices] == 1) and len(np.unique(indices)) == 30000
        eligible = np.flatnonzero(mask)
        seed = 1234+int(case)*17+int(round(float(row["condition"])*1e5))
        selected_positions = np.sort(np.random.default_rng(seed).permutation(len(eligible))[:30000])
        assert np.array_equal(indices, eligible[selected_positions])
        assert hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest() == sample["selected_indices_sha256"]
    checked.append({"case_id": case, "partition": row["partition"], "parent_id": row["parent_id"],
                    "source_points": mesh.n_points, "active_points": int(mask.sum()),
                    "excluded_points": int(mesh.n_points-mask.sum()),
                    "npz_sha256": row["sha256"], "native_sha256": record["sha256"],
                    "active_mask_sha256": geometry["active_mask_sha256"], "target_arrays_loaded": False})
    if len(checked)%15 == 0:
        print(f"Independently verified geometry, masks and artifact hashes: {len(checked)}/90", file=sys.stderr, flush=True)

new_diversity, old_diversity = read(active_dir/"diversity_plan.json"), read(original_dir/"diversity_plan.json")
assert new_diversity["selection_uses_field_values"] is False
selection_keys = ("replicate", "narrow_parents", "wide_train_cases", "narrow_train_cases")
extract = lambda value: [{k: r[k] for k in selection_keys} for r in value["replicates"]]
assert extract(new_diversity) == extract(old_diversity)
subset_checks = []
for replicate in new_diversity["replicates"]:
    for kind in ("wide", "narrow"):
        name = replicate[kind+"_manifest"]
        new_subset, old_subset = read(active_dir/name), read(original_dir/name)
        assert identities(new_subset) == identities(old_subset)
        assert len([r for r in new_subset["rows"] if r["partition"] == "train"]) == 18
        assert sorted((r["case_id"], r["partition"]) for r in new_subset["rows"] if r["partition"] != "train") == sorted(
            (r["case_id"], r["partition"]) for r in main["rows"] if r["partition"] != "train")
        assert all(r["sha256"] == rows[r["case_id"]]["sha256"] for r in new_subset["rows"])
        assert digest(active_dir/name) == replicate[kind+"_manifest_sha256"]
        subset_checks.append({"manifest": name, "roles_unchanged": True, "heldout_cases_unchanged": True,
                              "hashes_match_corrected_main": True})

totals = {key: sum(c[key] for c in checked) for key in ("source_points", "active_points", "excluded_points")}
assert totals["source_points"] == prep["active_volume_totals"]["n_source_points"]
assert totals["active_points"] == prep["active_volume_totals"]["n_active_points"]
assert totals["excluded_points"] == prep["active_volume_totals"]["n_excluded_points"]
metadata_paths = [plan_path, report_path, working/"preprocessing_manifest.json", active_dir/"main_manifest.json", active_dir/"data_audit.json", active_dir/"diversity_plan.json"]
result = {"passed": True, "remote_root": str(root), "n_cases": len(checked),
          "native_crc_sha_npz_sha_masks_sampling_verified": True,
          "parent_roles_unchanged": True, "diversity_selections_unchanged": True,
          "heldout_target_arrays_loaded": False, "vtk_point_cell_fields_disabled": True,
          "native_geometry_cell_dimensions": sorted(dimensions_seen), "geometry_totals": totals,
          "excluded_fraction": totals["excluded_points"]/totals["source_points"],
          "global_native_requested_bytes": budget["requested_bytes"], "global_native_limit_bytes": 2*1024**3,
          "global_native_remaining_bytes": 2*1024**3-budget["requested_bytes"],
          "initial_native_carry_bytes": initial_budget["requested_bytes"],
          "training_audit_passed": audit["passed"], "training_audit_partitions": audit["partitions_opened"],
          "checked_cases": checked, "subset_checks": subset_checks,
          "metadata_sha256": {p.relative_to(root).as_posix(): digest(p) for p in metadata_paths},
          "scope": "Independent geometry, mask, artifact and split verification; no heldout target distributions or model results inspected"}
print(json.dumps(result, indent=2, sort_keys=True))
