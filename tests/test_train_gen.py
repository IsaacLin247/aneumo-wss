"""CPU checks for experiment selection, persisted predictions, and physical units."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from src import train_gen as trainer
from src.dataset import Normalizer, build_tensors


def sample(name, case, sign=1.0, parent=None):
    rng = np.random.default_rng(case)
    interior = np.zeros((18, 7), np.float32)
    interior[:, :3] = rng.uniform(0.001, 0.01, (18, 3))
    interior[:, 3] = np.linspace(1, 3, 18)
    interior[:, 4] = sign
    interior[:, 5] = sign * 0.2
    wall = np.zeros((8, 7), np.float32)
    wall[:, :3] = rng.uniform(0, 0.01, (8, 3))
    inlet = np.zeros((4, 7), np.float32)
    inlet[:, 4] = 0.5
    result = {"name": name, "case": case, "m": 0.001, "Re": 200.0,
              "interior": interior, "wall": wall, "inlet": inlet,
              "outlet": inlet.copy(), "wall_wss": np.linspace(1, 2, 8).astype(np.float32)}
    if parent is not None:
        result["parent_id"] = parent
    return result


def config(iters=2, targets="velocity"):
    return {"device": "cpu", "seed": 1234,
            "model": {"kind": "transolver", "hidden": 8, "heads": 2,
                      "layers": 1, "slice_num": 2, "out_dim": 5},
            "train": {"targets": targets, "iters": iters, "eval_every": 1,
                      "lr": 0.1, "lr_min": 0.01},
            "augment": {"enabled": False, "n_sensors": 5}}


class ConstantModel(torch.nn.Module):
    """A controllable predictor: training toward +u makes -u validation worse."""
    def __init__(self):
        super().__init__()
        self.value = torch.nn.Parameter(torch.zeros(5))

    def forward(self, features):
        return self.value[None].expand(len(features), -1)


class FluidTests(unittest.TestCase):
    def test_flow_parameter_does_not_change_viscosity_or_implied_diameter(self):
        fluid = {"rho": 1050.0, "mu": 0.00345, "provenance": "synthetic units test"}
        first = sample("one", 1)
        second = copy.deepcopy(first)
        second["name"] = "two"
        second["m"] *= 4
        second["Re"] *= 2
        second["inlet"][:, 4:7] *= 2
        u1, d1 = trainer._sample_UD(first, fluid)
        u2, d2 = trainer._sample_UD(second, fluid)
        self.assertAlmostEqual(u2, 2 * u1)
        self.assertAlmostEqual(d1, d2)
        self.assertAlmostEqual(d1, 200 * 0.00345 / (1050 * 0.5))
        stencil = {"idx": np.zeros((1, 1), dtype=int), "Wg": np.zeros((1, 3, 1)),
                   "Wl": np.zeros((1, 1)), "accel": 1., "strain": 1.}
        with patch.object(trainer, "precompute_stencils", return_value=stencil):
            st1 = trainer._phys_stencils(first, {}, "cpu", {}, fluid)
            st2 = trainer._phys_stencils(second, {}, "cpu", {}, fluid)
        self.assertAlmostEqual(st1["nu"], 0.00345 / 1050)
        self.assertEqual(st1["nu"], st2["nu"])

    def test_invalid_fluid_is_rejected(self):
        for key in ("rho", "mu"):
            for value in (0, -1, float("nan"), float("inf"), True):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    trainer.resolve_fluid({key: value})

    def test_zero_inlet_is_rejected(self):
        s = sample("zero", 1)
        s["inlet"][:, 4:7] = 0
        with self.assertRaisesRegex(ValueError, "inlet"):
            trainer._sample_UD(s)

    def test_trainer_rejects_overrides_inconsistent_with_stored_re(self):
        cfg = config()
        cfg["fluid"] = {"rho": 1050, "mu": 0.00345}
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "stored Re"):
                trainer.train_generalization(cfg, [sample("a", 1)],
                                             [sample("b", 2)], directory)


class TrainingTests(unittest.TestCase):
    def test_velocity_loss_cannot_train_pressure_or_wss(self):
        s = sample("train", 1)
        batch = build_tensors(s, Normalizer().fit([s]))
        out = torch.ones((len(batch["feat"]), 5), requires_grad=True)
        loss = trainer._supervised_loss(out, batch, {"targets": "velocity"})
        loss.backward()
        self.assertGreater(float(out.grad[:, :3].abs().sum()), 0)
        self.assertEqual(float(out.grad[:, 3:].abs().sum()), 0)
        batch["t_p"].fill_(100000)
        batch["t_wss"].fill_(-100000)
        second = trainer._supervised_loss(out.detach(), batch, {"targets": "velocity"})
        self.assertEqual(float(loss.detach()), float(second))

    def test_best_is_reloaded_test_is_once_and_sampling_is_honored(self):
        train = [sample(f"train-{i}", i + 1, parent=f"p{i}") for i in range(8)]
        val = [sample("val", 20, sign=-1, parent="validation")]
        test = [sample("test", 30, sign=-1, parent="test")]
        calls, sampled_sizes = [], []
        real_evaluate = trainer.evaluate
        real_augment = trainer.augment_sample

        def record_evaluation(model, cohort, *args, **kwargs):
            calls.append([s["name"] for s in cohort])
            return real_evaluate(model, cohort, *args, **kwargs)

        def record_augmentation(s, *args, **kwargs):
            augmented = real_augment(s, *args, **kwargs)
            sampled_sizes.append(len(augmented["interior"]))
            return augmented

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run"
            path.mkdir()
            (path / "manifest.json").write_text('{"reserved": true}')
            with patch.object(trainer, "build_model", side_effect=lambda *args: ConstantModel()), \
                    patch.object(trainer, "evaluate", side_effect=record_evaluation), \
                    patch.object(trainer, "augment_sample", side_effect=record_augmentation):
                selected, result = trainer.train_generalization(config(), train, val, path, test)
            best = torch.load(path / "best.pt", weights_only=True)
            last = torch.load(path / "last.pt", weights_only=True)
            self.assertEqual(best["it"], 0)
            self.assertEqual(last["it"], 2)
            self.assertEqual(result["iter"], 0)
            self.assertTrue(result["reload_verified"])
            self.assertTrue(torch.equal(selected.value.detach(), best["model"]["value"]))
            self.assertFalse(torch.equal(last["model"]["value"], best["model"]["value"]))
            self.assertEqual(sum(names == ["test"] for names in calls), 1)
            self.assertEqual(calls[-1], ["test"])
            self.assertEqual(sampled_sizes, [5, 5])
            self.assertEqual(result["train"]["n_samples"], 8)
            self.assertNotIn("wss", result["test"])
            self.assertNotIn("p", result["test"])
            cases = json.loads((path / "per_case_metrics.json").read_text())
            self.assertEqual(len(cases["train"]), 8)
            prediction = np.load(path / cases["test"][0]["prediction_file"])
            np.testing.assert_array_equal(prediction["velocity"], 0)
            self.assertNotIn("wss", prediction.files)
            metadata = json.loads((path / "run_metadata.json").read_text())
            self.assertEqual(metadata["test_evaluations"], 1)
            self.assertEqual(metadata["selection"]["partition"], "val")
            self.assertEqual(metadata["status"], "complete")
            self.assertIn("provenance", metadata["fluid"])
            self.assertAlmostEqual(best["norm"]["v_sd"], Normalizer().fit(train).v_sd)
            with self.assertRaises(FileExistsError):
                trainer.train_generalization(config(), train, val, path)

    def test_group_macro_prevents_variant_count_domination(self):
        samples = [sample(f"a-{i}", i + 1, parent="a") for i in range(9)]
        samples.append(sample("b", 20, parent="b"))
        def measured(_model, s, *_args, **_kwargs):
            return {"vel": 0.1 if s["parent_id"] == "a" else 0.9,
                    "vel_by_dist": [0.1] * 6, "dist_edges_mm": list(range(7))}
        with patch.object(trainer, "_eval_one", side_effect=measured):
            result = trainer.evaluate(ConstantModel(), samples, None, "cpu", targets="velocity")
        self.assertAlmostEqual(result["vel"], 0.18)
        self.assertAlmostEqual(result["group_macro"]["vel"], 0.5)
        self.assertEqual(result["n_groups"], 2)

    def test_unsafe_task_physics_and_sampling_combinations_rejected(self):
        train, val = [sample("train", 1)], [sample("val", 2)]
        with tempfile.TemporaryDirectory() as directory:
            cfg = config()
            cfg["train"]["selection_metric"] = "wss"
            with self.assertRaisesRegex(ValueError, "trained target"):
                trainer.train_generalization(cfg, train, val, directory)
            cfg = config(targets="all")
            cfg["physics"] = {"weight": 0.01}
            with self.assertRaisesRegex(ValueError, "subsampling"):
                trainer.train_generalization(cfg, train, val, directory)
            cfg["augment"]["n_sensors"] = 0
            cfg["train"]["targets"] = "velocity"
            with self.assertRaisesRegex(ValueError, "velocity-only"):
                trainer.train_generalization(cfg, train, val, directory)

    def test_direct_api_rejects_siblings_across_cohorts(self):
        train = [sample("a", 1, parent="same-parent")]
        val = [sample("b", 2, parent="same-parent")]
        with self.assertRaisesRegex(ValueError, "parent_id overlap"):
            trainer._validate_cohorts(train, val, None)
        val[0]["parent_id"] = "different-parent"
        val[0]["case"] = 1
        with self.assertRaisesRegex(ValueError, "case overlap"):
            trainer._validate_cohorts(train, val, None)
        val[0]["case"] = 2
        train[0]["group_id"] = val[0]["group_id"] = "inferred-group"
        with self.assertRaisesRegex(ValueError, "group_id overlap"):
            trainer._validate_cohorts(train, val, None)

    def test_nonselected_trained_channel_cannot_hide_nan(self):
        s = sample("validation", 1)
        norm = Normalizer().fit([s])
        model = ConstantModel()
        with torch.no_grad():
            model.value[3] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "pressure/WSS"):
            trainer.evaluate(model, [s], norm, "cpu", targets="all")
        # An explicitly untrained pressure channel is omitted in velocity-only mode.
        result = trainer.evaluate(model, [s], norm, "cpu", targets="velocity")
        self.assertTrue(np.isfinite(result["vel"]))

    def test_nonfinite_metric_is_rejected_even_when_output_is_finite(self):
        s = sample("validation", 1)
        norm = Normalizer().fit([s])
        with patch.object(trainer, "relative_l2", return_value=float("inf")):
            with self.assertRaisesRegex(FloatingPointError, "primary metric"):
                trainer.evaluate(ConstantModel(), [s], norm, "cpu", targets="velocity")

    def test_actual_transolver_cpu_roundtrip_without_test(self):
        cfg = config(iters=1, targets="all")
        cfg["train"]["lr"] = 1e-3
        cfg["train"]["lr_min"] = 1e-4
        cfg["model"]["use_sdf"] = True
        with tempfile.TemporaryDirectory() as directory:
            model, result = trainer.train_generalization(
                cfg, [sample("train", 1)], [sample("val", 2)], directory)
            self.assertFalse(model.training)
            self.assertNotIn("test", result)
            self.assertIn("wss", result["val"])
            self.assertTrue(result["reload_verified"])
            metadata = json.loads((Path(directory) / "run_metadata.json").read_text())
            self.assertEqual(metadata["test_evaluations"], 0)
            self.assertFalse((Path(directory) / "predictions" / "test").exists())


if __name__ == "__main__":
    unittest.main()
