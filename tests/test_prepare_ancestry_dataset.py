"""Immutable ancestry preprocessing with real LSQ and synthetic acquisition fixtures."""
import csv
import hashlib
import io
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zlib

import numpy as np

from scripts.prepare_ancestry_dataset import (
    align_wall_normals, derive_wss, inlet_geometry, interior_indices,
    load_region, prepare_dataset, read_selection, read_wall_mesh, read_inlet_mesh,
)


def fixture_regions(n=47):
    rng = np.random.default_rng(812)
    interior = np.zeros((n, 7), dtype=np.float64)
    interior[:, :3] = rng.uniform(-0.001, 0.001, (n, 3))
    interior[:, 1] = rng.uniform(1e-5, 0.002, n)
    interior[:, 4] = 3. * interior[:, 1]  # Analytic no-slip linear shear, tau=3*mu.
    wall = np.zeros((4, 7), dtype=np.float64)
    wall[:, :3] = [[0., 0., 0.], [0.001, 0., 0.], [0.001, 0., 0.001], [0., 0., 0.001]]
    inlet = np.zeros((9, 7), dtype=np.float64)
    inlet[:, :3] = [[x, y, -0.001] for x in [-0.001, 0., 0.001] for y in [0., 0.0005, 0.001]]
    inlet[:, 4] = 0.1
    outlet = inlet.copy()
    outlet[:, 2] = 0.001
    return {"internal": interior, "wall": wall, "inlet": inlet, "outlet": outlet}


def encoded_array(array):
    stream = io.BytesIO()
    np.save(stream, array)
    return stream.getvalue()


class PreprocessFixture:
    def __init__(self, root, regions=None):
        self.root, self.raw = Path(root), Path(root) / "acquired" / "raw"
        self.raw.mkdir(parents=True)
        self.plan_path = self.root / "selection.json"
        self.map_path = self.root / "parents.csv"
        self.wall_plan_path = self.root / "wall_vtp_acquisition_plan.json"
        self.regions = regions or fixture_regions()
        self.plan = {"hf_revision": "a" * 40, "parents_to_cases": {"parent-a": [7]}, "members": []}
        raw_records = []
        for region, array in self.regions.items():
            name = f"7/npy/m=0.001/array_{region}_7.npy"
            member, record = self.add(name, encoded_array(array))
            self.plan["members"].append(member)
            raw_records.append(record)
        self.plan_path.write_text(json.dumps(self.plan))
        with self.map_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
            writer.writerow([7, "parent-a", "Independent synthetic software fixture; no patient claim"])
        mesh = json.dumps({"points": self.regions["wall"][:, :3].tolist(),
                           "normals": [[0., -1., 0.]] * len(self.regions["wall"])}).encode()
        wall_member, wall_record = self.add("7/VTK/m=0.001/wall.vtp", mesh)
        wall_plan = {"hf_revision": "a" * 40, "members": [wall_member],
                     "original_selection_plan_sha256": hashlib.sha256(self.plan_path.read_bytes()).hexdigest()}
        self.wall_plan_path.write_text(json.dumps(wall_plan))
        self.write_report("raw_acquisition_manifest.json", self.plan_path, raw_records)
        self.write_report("wall_acquisition_manifest.json", self.wall_plan_path, [wall_record])
        inlet = json.dumps({"points": self.regions["inlet"][:, :3].tolist(), "area": 2e-6}).encode()
        inlet_member, inlet_record = self.add("7/VTK/m=0.001/inlet.vtp", inlet)
        inlet_plan_path = self.root / "inlet_vtp_acquisition_plan.json"
        inlet_plan_path.write_text(json.dumps({"hf_revision": "a" * 40, "members": [inlet_member],
            "original_selection_plan_sha256": hashlib.sha256(self.plan_path.read_bytes()).hexdigest()}))
        self.write_report("inlet_acquisition_manifest.json", inlet_plan_path, [inlet_record])

    def add(self, name, payload):
        path = self.raw / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        member = {"name": name, "case_id": "7", "parent_id": "parent-a",
                  "uncompressed_bytes": len(payload), "crc32": zlib.crc32(payload) & 0xFFFFFFFF,
                  "archive": "synthetic.zip"}
        record = dict(member, sha256=hashlib.sha256(payload).hexdigest(), source_revision="a" * 40)
        return member, record

    def write_report(self, filename, plan_path, records):
        (self.raw.parent / filename).write_text(json.dumps({"complete": True, "failures": [],
            "source_revision": "a" * 40, "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
            "verified_files": records}))

    @staticmethod
    def mesh_reader(payload):
        mesh = json.loads(payload)
        return np.asarray(mesh["points"]), np.asarray(mesh["normals"])

    @staticmethod
    def inlet_reader(payload):
        mesh = json.loads(payload)
        return np.asarray(mesh["points"]), mesh["area"]

    def prepare(self, output=None):
        return prepare_dataset(self.raw, output or self.root / "prepared", self.plan_path,
                               self.map_path, mesh_reader=self.mesh_reader, inlet_reader=self.inlet_reader)


class AncestryPreparationTests(unittest.TestCase):
    def test_sampling_matches_legacy_seed_permutation_and_sorted_order(self):
        expected = np.sort(np.random.default_rng(1234 + 7 * 17 + 100).permutation(200)[:31])
        actual = interior_indices(200, "7", "0.001", n_interior=31)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(interior_indices(12, "7", "0.001"), np.arange(12))

    def test_full_resolution_wss_then_sampling_produces_loader_compatible_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = PreprocessFixture(directory, fixture_regions(30017))
            with mock.patch("builtins.print"), mock.patch(
                    "scripts.prepare_ancestry_dataset.derive_wss", wraps=derive_wss) as reconstruction:
                metadata = fixture.prepare()
            self.assertTrue(metadata["complete"])
            self.assertEqual(metadata["n_cases"], 1)
            self.assertEqual(metadata["n_parents"], 1)
            self.assertFalse(metadata["partitions_assigned"])
            self.assertIn("velocity-only", metadata["claim_scope"])
            self.assertEqual(len(reconstruction.call_args.args[0]["internal"]), 30017)
            with np.load(Path(directory) / "prepared/7_m0.001.npz", allow_pickle=False) as saved:
                sample = {key: saved[key] for key in saved.files}
            self.assertEqual(sample["interior"].shape, (30000, 7))
            self.assertEqual(sample["wall"].shape, (4, 7))
            self.assertEqual(sample["interior"].dtype, np.dtype(np.float32))
            np.testing.assert_allclose(sample["wall_wss"], 3 * 0.0035, rtol=1e-6)
            idx = interior_indices(30017, 7, "0.001")
            np.testing.assert_array_equal(sample["interior"], fixture.regions["internal"][idx].astype(np.float32))
            record = metadata["samples"][0]
            self.assertEqual(record["wss"]["source_interior_points"], 30017)
            self.assertEqual(record["parent_id"], "parent-a")
            self.assertEqual(record["output_sha256"], hashlib.sha256(
                (Path(directory) / "prepared/7_m0.001.npz").read_bytes()).hexdigest())
            with self.assertRaises(FileExistsError):
                fixture.prepare()

    @unittest.skipUnless(find_spec("torch"), "Shared training loader needs its separate Torch environment")
    def test_prepared_npz_is_accepted_by_shared_training_loader(self):
        from src.dataset import load_sample
        with tempfile.TemporaryDirectory() as directory:
            fixture = PreprocessFixture(directory)
            with mock.patch("builtins.print"):
                fixture.prepare()
            sample = load_sample(Path(directory) / "prepared/7_m0.001.npz")
            self.assertEqual(sample["case"], 7)
            self.assertEqual(len(sample["wall_wss"]), len(sample["wall"]))

    def test_missing_raw_or_wall_file_fails_before_output_is_created(self):
        for filename in ("7/npy/m=0.001/array_internal_7.npy", "7/VTK/m=0.001/wall.vtp", "7/VTK/m=0.001/inlet.vtp"):
            with self.subTest(filename=filename), tempfile.TemporaryDirectory() as directory:
                fixture = PreprocessFixture(directory)
                (fixture.raw / filename).unlink()
                with self.assertRaisesRegex(ValueError, "Missing raw member"):
                    fixture.prepare()
                self.assertFalse((Path(directory) / "prepared").exists())

    def test_tampered_bytes_rejected_and_partial_output_is_not_marked_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = PreprocessFixture(directory)
            path = fixture.raw / "7/npy/m=0.001/array_internal_7.npy"
            path.write_bytes(path.read_bytes() + b"tampering")
            with self.assertRaisesRegex(ValueError, "verification"):
                fixture.prepare()
            output = Path(directory) / "prepared"
            self.assertTrue((output / "preprocessing_failed.json").exists())
            self.assertFalse((output / "preprocessing_manifest.json").exists())
            self.assertEqual(list(output.glob("*.npz")), [])

    def test_verified_but_malformed_or_nonfinite_raw_arrays_are_rejected(self):
        for invalid in (np.empty((0, 7)), np.ones((3, 6)), np.full((9, 7), np.nan), np.ones((9, 7), dtype=int)):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype), tempfile.TemporaryDirectory() as directory:
                regions = fixture_regions()
                regions["internal"] = invalid
                fixture = PreprocessFixture(directory, regions)
                with self.assertRaisesRegex(ValueError, "finite, nonempty floating"):
                    fixture.prepare()
                self.assertFalse((Path(directory) / "prepared/preprocessing_manifest.json").exists())
        with self.assertRaises(ValueError):
            load_region(encoded_array(np.asarray([[object()] * 7])), "object fixture")

    def test_parent_mismatch_and_duplicate_selection_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = PreprocessFixture(directory)
            fixture.map_path.write_text("case_id,parent_id,ancestry_evidence\n7,wrong-parent,fixture\n")
            with self.assertRaisesRegex(ValueError, "ancestry disagrees"):
                read_selection(fixture.plan_path, fixture.map_path)
            fixture.plan["parents_to_cases"]["other"] = [7]
            fixture.plan_path.write_text(json.dumps(fixture.plan))
            with self.assertRaisesRegex(ValueError, "Duplicate selected"):
                read_selection(fixture.plan_path, fixture.map_path)

    def test_incomplete_acquisition_and_unselected_raw_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = PreprocessFixture(directory)
            report_path = fixture.raw.parent / "raw_acquisition_manifest.json"
            original = report_path.read_text()
            report = json.loads(original)
            report["complete"] = False
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                fixture.prepare()
            report_path.write_text(original)
            (fixture.raw / "unselected.npy").write_bytes(encoded_array(np.ones((3, 7))))
            with self.assertRaisesRegex(ValueError, "exact frozen selection"):
                fixture.prepare()

    def test_native_mesh_matching_preserves_npy_order_and_rejects_bad_geometry(self):
        wall = fixture_regions()["wall"][:, :3]
        normals = np.asarray([[0., -1., 0.]] * 4)
        order = np.asarray([2, 0, 3, 1])
        aligned, metadata = align_wall_normals(wall, wall[order], normals[order])
        np.testing.assert_array_equal(aligned, normals)
        self.assertFalse(metadata["mesh_order_identical"])
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            align_wall_normals(wall, wall + 0.1, normals)
        with self.assertRaisesRegex(ValueError, "unit"):
            align_wall_normals(wall, wall, normals * 2)
        with self.assertRaisesRegex(ValueError, "no-slip"):
            regions = fixture_regions()
            regions["wall"][:, 4] = 0.01
            derive_wss(regions, wall, normals)

    def test_inlet_diameter_and_re_use_prescribed_velocity_not_flow_as_viscosity(self):
        inlet = fixture_regions()["inlet"]
        result = inlet_geometry(inlet, 2e-6)
        self.assertAlmostEqual(result["area_m2"], 2e-6)
        self.assertAlmostEqual(result["diameter_m"], 2 * np.sqrt(2e-6 / np.pi))
        self.assertAlmostEqual(result["Re"], 1060 * 0.1 * result["diameter_m"] / 0.0035)
        with self.assertRaises(ValueError):
            inlet_geometry(np.zeros((9, 7)), 2e-6)
        with self.assertRaises(ValueError):
            inlet_geometry(inlet, 0.)

    @unittest.skipUnless(find_spec("pyvista"), "PyVista is isolated in the preprocessing environment")
    def test_real_native_vtp_reader_computes_unit_point_normals(self):
        payload = b'''<?xml version="1.0"?>
<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian"><PolyData>
<Piece NumberOfPoints="4" NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="1">
<Points><DataArray type="Float64" NumberOfComponents="3" format="ascii">0 0 0 .001 0 0 .001 0 .001 0 0 .001</DataArray></Points>
<Polys><DataArray type="Int64" Name="connectivity" format="ascii">0 1 2 3</DataArray>
<DataArray type="Int64" Name="offsets" format="ascii">4</DataArray></Polys>
</Piece></PolyData></VTKFile>'''
        points, normals = read_wall_mesh(payload)
        self.assertEqual(points.shape, (4, 3))
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.)
        inlet_points, area = read_inlet_mesh(payload)
        np.testing.assert_array_equal(inlet_points, points)
        self.assertAlmostEqual(area, 1e-6)


if __name__ == "__main__":
    unittest.main()
