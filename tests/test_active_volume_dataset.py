"""Connectivity eligibility must preserve valid zeros and exact native point order."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from scripts import prepare_active_volume_dataset as active
from scripts.prepare_ancestry_dataset import interior_indices
from tests.test_prepare_ancestry_dataset import PreprocessFixture, fixture_regions


class ActiveFixture(PreprocessFixture):
    def __init__(self, root):
        regions = fixture_regions(47)
        regions["internal"][0, 4:7] = 0  # A valid zero remains incident to a volume cell.
        regions["internal"][2, :3] = regions["internal"][1, :3]  # Duplicate coordinates are allowed.
        super().__init__(root, regions)
        self.volume_root = self.raw.parent / "native_volume"
        self.volume_plan = self.root / "volume_plan.json"
        self.volume_report = self.root / "volume_acquisition.json"
        self.volume = {"points": regions["internal"][:, :3].tolist(),
                       "velocity": regions["internal"][:, 4:7].tolist(),
                       "pressure": regions["internal"][:, 3].tolist(),
                       "cell_types": [42, 5], "cell_dimensions": {"42": 3, "5": 2},
                       "offsets": [0, 40, 43], "connectivity": list(range(40)) + [40, 41, 42]}
        self.write_volume()

    def write_volume(self):
        name = "7/VTK/m=0.001/internal.vtu"
        payload = json.dumps(self.volume).encode()
        path = self.volume_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        member = {"name": name, "archive": "synthetic.zip", "crc32": zlib.crc32(payload) & 0xFFFFFFFF,
                  "uncompressed_bytes": len(payload), "compressed_bytes": len(payload),
                  "archive_directory_sha256": "f" * 64}
        plan = {"revision": "a" * 40, "cases": ["7"], "members": [member]}
        self.volume_plan.write_text(json.dumps(plan))
        record = dict(member, sha256=hashlib.sha256(payload).hexdigest(),
                      source_url="https://huggingface.co/datasets/SAIS-Life-Science/Aneumo/resolve/" + "a" * 40 + "/synthetic.zip")
        self.volume_report.write_text(json.dumps({"complete": True, "revision": "a" * 40,
                "plan_sha256": hashlib.sha256(self.volume_plan.read_bytes()).hexdigest(), "verified_files": [record]}))

    @staticmethod
    def volume_reader(payload):
        result = json.loads(payload)
        result["cell_dimensions"] = {int(key): value for key, value in result["cell_dimensions"].items()}
        return {key: np.asarray(value) if key != "cell_dimensions" else value for key, value in result.items()}

    def prepare(self, n_interior=30000):
        return active.prepare_active_dataset(self.raw, self.volume_root, self.root / "prepared", self.plan_path,
                   self.map_path, self.volume_plan, self.volume_report, mesh_reader=self.mesh_reader,
                   inlet_reader=self.inlet_reader, volume_reader=self.volume_reader, n_interior=n_interior)


class ActiveVolumeTests(unittest.TestCase):
    def test_unsupported_numeric_runtime_is_refused_before_processing(self):
        with patch.object(active.sys, "version_info", (3, 14, 0)), patch.object(active.np, "__version__", "2.2.6"):
            with self.assertRaisesRegex(RuntimeError, "corrupts boolean"):
                active.check_numeric_runtime()
        self.assertTrue(active.check_numeric_runtime()["boolean_inversion_preserves_input"])

    def test_only_three_dimensional_cell_incidence_defines_membership(self):
        mask, report = active.active_point_mask(8, np.array([10, 5]), {10: 3, 5: 2},
                                                np.array([0, 4, 7]), np.array([0, 1, 2, 3, 3, 4, 5]))
        np.testing.assert_array_equal(mask, [1, 1, 1, 1, 0, 0, 0, 0])
        self.assertEqual(mask.dtype, np.uint8)
        self.assertFalse(mask.flags.writeable)
        self.assertEqual(report["n_volume_cells"], 1)
        self.assertEqual(report["active_mask_sha256"], hashlib.sha256(mask.tobytes()).hexdigest())
        with self.assertRaises(ValueError):
            mask.setflags(write=True)

    def test_invalid_connectivity_dimensions_and_no_volume_fail_closed(self):
        cases = [(np.array([0, 4]), np.array([0, 1, 2, 8]), {10: 3}),
                 (np.array([1, 5]), np.array([0, 1, 2, 3]), {10: 3}),
                 (np.array([0, 4]), np.array([0, 1, 2, 3]), {}),
                 (np.array([0, 4]), np.array([0, 1, 2, 3]), {10: 2})]
        for offsets, connectivity, dimensions in cases:
            with self.subTest(offsets=offsets, dimensions=dimensions), self.assertRaises(ValueError):
                active.active_point_mask(8, np.array([10]), dimensions, offsets, connectivity)

    def test_duplicate_coordinates_are_accepted_but_reordered_fields_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = ActiveFixture(directory)
            volume = fixture.volume_reader(json.dumps(fixture.volume).encode())
            indices, mask, info = active.align_and_select_volume(fixture.regions["internal"], volume)
            np.testing.assert_array_equal(indices, np.arange(40))
            self.assertTrue(info["native_npy_alignment"]["row_order_identical"])
            # Neither valid zero velocity nor excluded nonzero velocity decides membership.
            self.assertEqual(mask[0], 1)
            self.assertTrue(np.all(fixture.regions["internal"][0, 4:7] == 0))
            self.assertEqual(mask[46], 0)
            self.assertNotEqual(fixture.regions["internal"][46, 4], 0)
            for key in ("points", "velocity", "pressure"):
                changed = copy.deepcopy(volume)
                changed[key][0] += 1e-12
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "exactly row-aligned"):
                    active.align_and_select_volume(fixture.regions["internal"], changed)

    def test_field_changes_do_not_change_active_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = ActiveFixture(directory)
            volume = fixture.volume_reader(json.dumps(fixture.volume).encode())
            original = active.align_and_select_volume(fixture.regions["internal"], volume)[1]
            changed = fixture.regions["internal"].copy()
            changed[:, 3:7] = np.arange(len(changed))[:, None]
            volume["pressure"], volume["velocity"] = changed[:, 3], changed[:, 4:7]
            actual = active.align_and_select_volume(changed, volume)[1]
            np.testing.assert_array_equal(actual, original)

    def test_full_preprocessing_preserves_sources_and_reconstructs_from_all_active_points(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = ActiveFixture(directory)
            before = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in fixture.raw.rglob("*") if path.is_file()}
            with patch("builtins.print"), patch.object(active, "derive_wss", wraps=active.derive_wss) as derive:
                report = fixture.prepare(n_interior=13)
            reconstruction_regions = derive.call_args.args[0]
            self.assertEqual(len(reconstruction_regions["internal"]), 40)
            np.testing.assert_array_equal(reconstruction_regions["internal"], fixture.regions["internal"][:40])
            self.assertTrue(report["complete"])
            self.assertFalse(report["field_values_used_for_eligibility"])
            self.assertEqual(report["samples"][0]["wss"]["source_interior_points"], 40)
            self.assertEqual(report["samples"][0]["active_volume"]["n_excluded_points"], 7)
            self.assertEqual(report["samples"][0]["raw_region_shapes"]["internal"], [47, 7])
            with np.load(Path(directory) / "prepared/7_m0.001.npz", allow_pickle=False) as result:
                expected = interior_indices(40, "7", "0.001", n_interior=13)
                np.testing.assert_array_equal(result["idx_interior"], expected)
                np.testing.assert_array_equal(result["interior"], fixture.regions["internal"][expected].astype(np.float32))
                for region in ("wall", "inlet", "outlet"):
                    np.testing.assert_array_equal(result[region], fixture.regions[region].astype(np.float32))
                self.assertTrue(np.all(result["active_source_point_mask"][expected] == 1))
                self.assertEqual(str(result["active_mask_sha256"]), report["samples"][0]["active_volume"]["active_mask_sha256"])
                self.assertEqual(str(result["wss_status"]), "derived_not_independently_validated")
            self.assertEqual(before, {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in fixture.raw.rglob("*") if path.is_file()})
            with self.assertRaises(FileExistsError):
                fixture.prepare()

    def test_noncontiguous_original_indices_remain_original_after_sampling(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = ActiveFixture(directory)
            eligible = np.arange(0, 47, 2)
            fixture.volume.update(cell_types=[42], cell_dimensions={"42": 3}, offsets=[0, len(eligible)], connectivity=eligible.tolist())
            fixture.write_volume()
            with patch("builtins.print"):
                fixture.prepare(n_interior=11)
            with np.load(Path(directory) / "prepared/7_m0.001.npz") as result:
                expected = eligible[interior_indices(len(eligible), "7", "0.001", n_interior=11)]
                np.testing.assert_array_equal(result["idx_interior"], expected)

    def test_changed_native_bytes_and_wrong_plan_fail_without_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = ActiveFixture(directory)
            with (fixture.volume_root / "7/VTK/m=0.001/internal.vtu").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "size/CRC/SHA"):
                fixture.prepare()
            self.assertTrue((Path(directory) / "prepared/preprocessing_failed.json").exists())
            self.assertFalse((Path(directory) / "prepared/preprocessing_manifest.json").exists())
        with tempfile.TemporaryDirectory() as directory:
            fixture = ActiveFixture(directory)
            report = json.loads(fixture.volume_report.read_text())
            report["plan_sha256"] = "0" * 64
            fixture.volume_report.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "incomplete or inconsistent"):
                fixture.prepare()
            self.assertFalse((Path(directory) / "prepared").exists())

    def test_native_vtk_reader_uses_real_cell_dimensions_and_keeps_orphans(self):
        try:
            import pyvista as pv
        except ImportError:
            self.skipTest("Native VTK reader integration requires PyVista")
        points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [8, 8, 8]], dtype=float)
        mesh = pv.UnstructuredGrid(np.array([4, 0, 1, 2, 3]), np.array([10], dtype=np.uint8), points)
        mesh.point_data["U"] = np.zeros((5, 3))
        mesh.point_data["p"] = np.arange(5, dtype=float)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native.vtu"
            mesh.save(path)
            volume = active.read_volume_mesh(path.read_bytes())
        raw = np.column_stack([points, np.arange(5), np.zeros((5, 3))])
        _, mask, report = active.align_and_select_volume(raw, volume)
        np.testing.assert_array_equal(mask, [1, 1, 1, 1, 0])
        self.assertEqual(report["cell_types"], {"10": {"count": 1, "dimension": 3}})


if __name__ == "__main__":
    unittest.main()
