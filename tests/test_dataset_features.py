"""Physical feature contracts: target isolation, rotations and flow units."""
import copy
import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from src.dataset import Normalizer, build_tensors, load_sample, local_eig_features


def vascular_sample():
    """Small, asymmetric vessel cloud with a prescribed non-axis-aligned inflow."""
    rng = np.random.default_rng(17)

    def region(n, offset):
        values = np.zeros((n, 7), dtype=np.float64)
        values[:, :3] = rng.normal(size=(n, 3)) * 0.001 + np.asarray(offset)
        values[:, 3] = rng.normal(size=n)
        values[:, 4:7] = rng.normal(size=(n, 3)) * 0.08
        return values

    sample = {"interior": region(20, [0.002, 0.001, 0.003]),
              "wall": region(12, [0.002, 0.002, 0.003]),
              "inlet": region(8, [0., 0., 0.]),
              "outlet": region(8, [0.004, 0.001, 0.006]),
              "wall_wss": np.linspace(0.2, 1.3, 12),
              "Re": 130.0, "m": 0.001, "case": 1, "name": "1_m0.001"}
    sample["inlet"][:, 4:7] = np.array([0.12, -0.08, 0.2])
    return sample


class DatasetFeatureTests(unittest.TestCase):
    def setUp(self):
        self.sample = vascular_sample()
        # This training-fitted normalizer is held fixed when changing held-out labels.
        self.norm = Normalizer().fit([self.sample])

    def batch(self, sample=None, **kwargs):
        return build_tensors(sample or self.sample, self.norm, use_boundary=True,
                             frame="center", **kwargs)

    def test_boundary_inputs_do_not_read_unknown_solution_targets(self):
        changed = copy.deepcopy(self.sample)
        for region in ("interior", "wall", "outlet"):
            changed[region][:, 3:] += 1000.0
        changed["wall_wss"] *= 100.0
        changed["inlet"][:, 3] += 1000.0  # Inlet pressure is not prescribed here.
        for field_norm in ("global", "persample"):
            with self.subTest(field_norm=field_norm):
                before = self.batch(field_norm=field_norm, use_sdf=True)
                after = self.batch(changed, field_norm=field_norm, use_sdf=True)
                for key in ("feat", "abgatr_pos", "abgatr_scalars", "abgatr_vectors"):
                    torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
                self.assertEqual(before["scales"], after["scales"])
                self.assertFalse(torch.equal(before["t_v"], after["t_v"]))
                self.assertFalse(torch.equal(before["t_wss"], after["t_wss"]))

    def test_prescribed_inlet_velocity_is_an_input(self):
        changed = copy.deepcopy(self.sample)
        changed["inlet"][:, 4:7] *= 1.7
        before, after = self.batch(), self.batch(changed)
        self.assertFalse(torch.equal(before["abgatr_vectors"], after["abgatr_vectors"]))
        torch.testing.assert_close(before["abgatr_scalars"], after["abgatr_scalars"])

    def test_rotation_and_translation_preserve_scalar_features_and_rotate_vectors(self):
        axis = np.array([1., 2., -1.])
        axis /= np.linalg.norm(axis)
        angle = 0.63
        cross = np.array([[0., -axis[2], axis[1]],
                          [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]])
        rotation = (np.eye(3) * np.cos(angle) + (1 - np.cos(angle)) * np.outer(axis, axis)
                    + np.sin(angle) * cross)
        rotated = copy.deepcopy(self.sample)
        shift = np.array([0.01, -0.03, 0.02])
        for region in ("interior", "wall", "inlet", "outlet"):
            rotated[region][:, :3] = rotated[region][:, :3] @ rotation.T + shift
            rotated[region][:, 4:7] = rotated[region][:, 4:7] @ rotation.T
        before, after = self.batch(), self.batch(rotated)
        matrix = torch.tensor(rotation.T, dtype=before["feat"].dtype)
        torch.testing.assert_close(after["abgatr_scalars"], before["abgatr_scalars"], rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(after["abgatr_vectors"], before["abgatr_vectors"] @ matrix,
                                   rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(after["abgatr_pos"], before["abgatr_pos"] @ matrix,
                                   rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(after["t_v"], before["t_v"] @ matrix, rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(after["t_wss"], before["t_wss"])
        for key in ("eig_interior", "eig_wall"):
            np.testing.assert_allclose(local_eig_features(copy.deepcopy(rotated))[key],
                                       local_eig_features(copy.deepcopy(self.sample))[key],
                                       rtol=2e-6, atol=2e-6)

    def test_mass_flow_is_conditioning_not_viscosity(self):
        changed = copy.deepcopy(self.sample)
        changed["m"] = 0.004
        fluid = {"rho": 1050., "mu": 0.00345}
        before = self.batch(field_norm="persample", fluid=fluid)
        after = self.batch(changed, field_norm="persample", fluid=fluid)
        # Isolate the role of m: fixed U and Re imply unchanged physical scales.
        self.assertEqual(before["scales"], after["scales"])
        self.assertFalse(torch.equal(before["abgatr_scalars"], after["abgatr_scalars"]))
        speed = np.linalg.norm(self.sample["inlet"][:, 4:7], axis=1).mean() + 1e-9
        self.assertAlmostEqual(before["scales"][3], fluid["rho"] * speed ** 2 / self.sample["Re"])

    def test_invalid_fluid_density_and_empty_training_normalizer_fail(self):
        for rho in (0., -1., np.nan):
            with self.subTest(rho=rho), self.assertRaises(ValueError):
                self.batch(fluid={"rho": rho})
        with self.assertRaises(ValueError):
            Normalizer().fit([])

    def test_npz_validation_rejects_nonfinite_missing_and_misaligned_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1_m0.001.npz"

            def save_and_load(sample):
                np.savez(path, **{key: value for key, value in sample.items() if key != "name"})
                return load_sample(path)

            valid = save_and_load(self.sample)
            self.assertEqual(valid["case"], 1)
            mutations = [
                ("interior", np.full((2, 7), np.nan)),
                ("wall", np.ones((2, 6))),
                ("outlet", np.empty((0, 7))),
                ("wall_wss", np.ones(3)),
                ("wall_wss", np.full(12, np.inf)),
                ("Re", 0.), ("m", -0.001),
            ]
            for field, value in mutations:
                changed = dict(self.sample, **{field: value})
                with self.subTest(field=field, shape=np.shape(value)), self.assertRaises(ValueError):
                    save_and_load(changed)
            missing = dict(self.sample)
            del missing["inlet"]
            with self.assertRaises(KeyError):
                save_and_load(missing)

    def test_verified_load_rejects_changed_contents_before_parsing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1_m0.001.npz"
            fields = {key: value for key, value in self.sample.items() if key != "name"}
            np.savez(path, **fields)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            loaded = load_sample(path, expected_sha256=expected)
            self.assertEqual(loaded["source_sha256"], expected)
            fields["wall_wss"] = fields["wall_wss"] + 7.
            np.savez(path, **fields)
            with mock.patch("src.dataset.np.load") as parser:
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    load_sample(path, expected_sha256=expected)
                parser.assert_not_called()

    def test_replacement_after_verification_cannot_change_parsed_tensors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1_m0.001.npz"
            fields = {key: value for key, value in self.sample.items() if key != "name"}
            np.savez(path, **fields)
            expected = hashlib.sha256(path.read_bytes()).hexdigest()
            original_load = np.load

            def replace_before_parse(source, **kwargs):
                self.assertIsInstance(source, io.BytesIO)
                replacement = dict(fields, wall_wss=fields["wall_wss"] + 7.)
                np.savez(path, **replacement)
                return original_load(source, **kwargs)

            with mock.patch("src.dataset.np.load", side_effect=replace_before_parse):
                loaded = load_sample(path, expected_sha256=expected)
            self.assertEqual(loaded["source_sha256"], expected)
            np.testing.assert_array_equal(loaded["wall_wss"], fields["wall_wss"])
            self.assertNotEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
