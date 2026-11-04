"""Meaningful failures for ancestry separation, row alignment and native flux."""
import numpy as np
import pytest

from scripts.audit_parent_training_data import train_rows, verify_prepared, triangle_flux, selected_cases, immutable_complement, coincident_field_conflicts


def test_train_only_and_parent_overlap_rejected():
    manifest = {"ready_for_parent_exclusive": True, "rows": [
        {"case_id": "1", "condition": "0.001", "partition": "train", "parent_id": "A"},
        {"case_id": "2", "condition": "0.001", "partition": "val", "parent_id": "B"},
        {"case_id": "3", "condition": "0.001", "partition": "test", "parent_id": "C"}]}
    assert [r["case_id"] for r in train_rows(manifest)] == ["1"]
    manifest["rows"][2]["parent_id"] = "A"
    with pytest.raises(ValueError, match="multiple partitions"):
        train_rows(manifest)


def test_prepared_row_alignment_rejects_velocity_shuffle():
    raw = {name: np.arange(42, dtype=np.float64).reshape(6, 7)+i
           for i, name in enumerate(("internal", "wall", "inlet", "outlet"))}
    indices = np.array([4, 0, 2])
    prepared = {name: values.astype(np.float32) for name, values in raw.items() if name != "internal"}
    prepared["interior"] = raw["internal"][indices].astype(np.float32)
    assert verify_prepared(raw, prepared, indices)
    prepared["interior"][:, 4:7] = prepared["interior"][::-1, 4:7]
    with pytest.raises(ValueError, match="XYZ/pressure/velocity"):
        verify_prepared(raw, prepared, indices)


def test_native_flux_linear_field_and_orientation():
    # Unit right triangle, normal +z, nodal speeds 1, 2, 3 -> flux (1+2+3)/3 * 0.5 = 1.
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    velocity = np.array([[0., 0., 1.], [0., 0., 2.], [0., 0., 3.]])
    forward = triangle_flux(points, [[0, 1, 2]], velocity)
    reverse = triangle_flux(points, [[0, 2, 1]], velocity)
    assert forward["signed_volume_flux_m3_s"] == 1.
    assert reverse["signed_volume_flux_m3_s"] == -1.
    assert reverse["absolute_volume_flux_m3_s"] == forward["absolute_volume_flux_m3_s"]
    assert forward["area_weighted_tangential_speed_m_s"] == 0.


def test_detailed_selection_cannot_include_reserved_case():
    rows = [{"case_id": str(i)} for i in range(1, 5)]
    metadata = {"samples": [{"case_id": str(i), "wall_points": 100+i} for i in range(1, 6)]}
    assert selected_cases(rows, metadata) == ["1", "2", "4"]


def test_large_mask_inversion_cannot_mutate_source():
    mask = np.ones(296750, dtype=bool)
    mask[::3] = False
    original = mask.copy()
    complement = immutable_complement(mask)
    assert np.array_equal(mask, original)
    assert np.all(complement != original)


def test_coordinate_conflict_oracle_has_declared_scope():
    xyz = np.array([[0., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    velocity = np.array([[0., 0., 0.], [2., 0., 0.], [0., 0., 0.]])
    result = coincident_field_conflicts(xyz, velocity)
    assert result["groups_with_different_velocity"] == 1
    assert result["coordinate_only_oracle_relative_l2_floor"] == pytest.approx(np.sqrt(.5))
    assert "not a lower bound" in result["floor_scope"]
