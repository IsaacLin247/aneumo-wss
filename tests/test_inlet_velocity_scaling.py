"""Inference-valid inlet scaling, physical exports, and the executed trainer path.

Held-out target isolation is covered in test_dataset_features. These checks cover
the output-scaling intervention itself: model inputs and sampled loss points stay
fixed, while dimensional velocity errors receive a case weight proportional to
1 / U**2. Upstream integration runs only where the pinned AB-GATr is installed.
"""
import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts import run_generalization as entrypoint
from src import train_gen as trainer
from src.abgatr_adapter import ABGATrAdapter, _load_upstream
from src.dataset import Normalizer, build_tensors, relative_l2
from src.geometry_cache import GeometryFeatureCache
from src.models import forward_model
from tests.test_context_training import context_config
from tests.test_train_gen import sample


def inlet_speed(case):
    return float(np.linalg.norm(case["inlet"][:, 4:7], axis=1).mean()) + 1e-9


class PrescribedOutput(torch.nn.Module):
    """Fixed normalized prediction, independent of the batch's solution labels."""

    def __init__(self, velocity):
        super().__init__()
        self.register_buffer("velocity", torch.as_tensor(velocity, dtype=torch.float32))

    def forward(self, features):
        output = features.new_zeros((len(features), 5))
        output[:, :3] = self.velocity
        return output


class InletVelocityScalingTests(unittest.TestCase):
    def setUp(self):
        self.case = sample("inlet-scale", 1, parent="train-parent")
        # Different directions distinguish mean(speed) from speed(mean velocity).
        self.case["inlet"][:, 4:7] = np.asarray(
            [[0.3, 0.4, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.5], [2.0, 0.0, 0.0]])
        self.norm = Normalizer().fit([self.case])
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

    def test_training_config_changes_output_scale_without_inputs_or_sampling(self):
        speed = inlet_speed(self.case)
        self.assertGreater(abs(speed - np.linalg.norm(
            self.case["inlet"][:, 4:7].mean(0))), 0.1)
        for context in ("sampled", "full"):
            for cached in (False, True):
                with self.subTest(context=context, cached=cached):
                    batches, indices, rngs = {}, {}, {}
                    for mode in ("global", "persample"):
                        cfg = context_config(context, "sampled", cached)
                        cfg["train"]["field_norm"] = mode
                        rngs[mode] = np.random.default_rng(1234)
                        batches[mode], indices[mode] = trainer.prepare_training_batch(
                            self.case, self.norm, cfg, rngs[mode],
                            geometry_cache=GeometryFeatureCache() if cached else None)
                    global_batch, scaled_batch = batches["global"], batches["persample"]
                    np.testing.assert_array_equal(indices["global"], indices["persample"])
                    self.assertEqual(rngs["global"].bit_generator.state,
                                     rngs["persample"].bit_generator.state)
                    for key in ("feat", "xyz", "abgatr_pos", "abgatr_scalars",
                                "abgatr_vectors", "interior_mask", "wall_mask",
                                "supervision_indices"):
                        torch.testing.assert_close(global_batch[key], scaled_batch[key],
                                                   rtol=0, atol=0)
                    self.assertEqual(scaled_batch["scales"][0], speed)
                    self.assertEqual(global_batch["scales"][0], self.norm.v_sd)
                    supervised = scaled_batch["supervision_indices"]
                    dimensional = scaled_batch["t_v"][supervised].numpy() * speed
                    np.testing.assert_allclose(dimensional,
                                               self.case["interior"][indices["persample"], 4:7],
                                               rtol=2e-7, atol=1e-7)
                    # A single scalar scales all Cartesian velocity components.
                    self.assertIsInstance(scaled_batch["scales"][0], float)

    def test_equal_physical_errors_receive_inverse_squared_inlet_speed_weights(self):
        cases = [copy.deepcopy(self.case), copy.deepcopy(self.case)]
        cases[1]["inlet"][:, 4:7] *= 2.0
        dimensional_error = np.asarray([0.04, -0.03, 0.02], dtype=np.float32)
        losses = {}
        for mode in ("global", "persample"):
            losses[mode] = []
            for case in cases:
                batch = build_tensors(case, self.norm, field_norm=mode)
                scale = batch["scales"][0]
                output = torch.zeros((len(batch["feat"]), 5), requires_grad=True)
                # The same nonzero error in m/s is imposed in every case.
                with torch.no_grad():
                    output[:, :3] = batch["t_v"] + torch.as_tensor(dimensional_error / scale)
                loss = trainer._supervised_loss(output, batch, {"targets": "velocity"})
                expected = float(np.square(dimensional_error).sum()) / scale**2
                self.assertAlmostEqual(float(loss.detach()), expected, delta=expected * 5e-6)
                loss.backward()
                self.assertTrue(torch.isfinite(output.grad).all())
                self.assertEqual(float(output.grad[batch["wall_mask"]].abs().sum()), 0.0)
                self.assertEqual(float(output.grad[:, 3:].abs().sum()), 0.0)
                losses[mode].append(float(loss.detach()))
        self.assertAlmostEqual(losses["global"][1] / losses["global"][0], 1.0)
        self.assertAlmostEqual(losses["persample"][1] / losses["persample"][0],
                               (inlet_speed(cases[0]) / inlet_speed(cases[1]))**2,
                               delta=1e-6)

    def test_evaluation_exports_identical_physical_predictions_under_both_scales(self):
        physical_velocity = np.asarray([0.7, -0.1, 0.3], dtype=np.float32)
        expected_prediction = np.broadcast_to(physical_velocity, (len(self.case["interior"]), 3))
        expected_error = relative_l2(expected_prediction, self.case["interior"][:, 4:7])
        results = {}
        with tempfile.TemporaryDirectory() as directory:
            for mode, scale in (("global", self.norm.v_sd),
                                ("persample", inlet_speed(self.case))):
                model = PrescribedOutput(physical_velocity / scale).train()
                output = Path(directory) / mode
                results[mode] = trainer.evaluate(
                    model, [self.case], self.norm, "cpu", frame="center",
                    field_norm=mode, use_boundary=True, targets="velocity",
                    prediction_dir=output)
                self.assertTrue(model.training)
                with np.load(output / "000000.npz") as saved:
                    np.testing.assert_allclose(saved["velocity"], expected_prediction,
                                               rtol=2e-7, atol=1e-7)
                    np.testing.assert_allclose(saved["true_velocity"],
                                               self.case["interior"][:, 4:7],
                                               rtol=2e-7, atol=1e-7)
                    self.assertNotIn("wss", saved.files)
                self.assertAlmostEqual(results[mode]["group_macro"]["vel"],
                                       expected_error, delta=2e-7)
        self.assertAlmostEqual(results["global"]["vel"], results["persample"]["vel"],
                               delta=2e-7)

    def test_cli_real_training_and_checkpoint_reload_execute_prescribed_scale(self):
        validation = sample("validation-scale", 9, parent="validation-parent")
        validation["inlet"][:, 4:7] *= 3.0
        cfg = entrypoint.configuration(entrypoint.parser().parse_args([
            "--manifest", "unused-synthetic-manifest.json", "--device", "cpu",
            "--field-norm", "persample", "--iters", "1", "--eval-every", "1",
            "--log-every", "1", "--input-context", "sampled", "--centroid-mode", "sampled",
            "--cache-geometry", "--boundary-features", "--n-sensors", "5",
            "--hidden", "8", "--layers", "1", "--slices", "2", "--report-last"]))
        tensor_builds = []
        original_build = trainer.build_tensors

        def checked_build(case, normalizer, *args, **options):
            self.assertEqual(options["field_norm"], "persample")
            batch = original_build(case, normalizer, *args, **options)
            self.assertEqual(batch["scales"][0], inlet_speed(case))
            tensor_builds.append((case["name"], len(case["interior"])))
            return batch

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "scaled"
            with patch.object(trainer, "build_tensors", side_effect=checked_build), \
                    redirect_stdout(io.StringIO()):
                model, result = trainer.train_generalization(
                    cfg, [self.case], [validation], run)
            self.assertIn((self.case["name"], 5), tensor_builds)  # Actual optimizer batch.
            self.assertIn((validation["name"], 18), tensor_builds)  # Full evaluation cloud.
            self.assertTrue(result["reload_verified"])
            self.assertEqual(result["sampling"]["updates"], 1)
            self.assertEqual(result["last"]["iter"], 1)
            for checkpoint_name in ("best.pt", "last.pt"):
                checkpoint = torch.load(run / checkpoint_name, weights_only=True)
                self.assertEqual(checkpoint["cfg"]["train"]["field_norm"], "persample")
                self.assertEqual(checkpoint["norm"], self.norm.state())
            metadata = json.loads((run / "run_metadata.json").read_text())
            self.assertEqual(metadata["test_evaluations"], 0)
            self.assertEqual(set(metadata["cohorts"]), {"train", "val"})
            for partition, case in (("train", self.case), ("val", validation)):
                batch = build_tensors(case, self.norm, **trainer._tensor_options(cfg))
                with torch.no_grad():
                    physical = forward_model(model, batch)[batch["interior_mask"], :3]
                    physical = physical.numpy() * inlet_speed(case)
                with np.load(run / "predictions" / partition / "000000.npz") as saved:
                    np.testing.assert_allclose(saved["velocity"], physical, rtol=2e-6, atol=1e-7)
                    np.testing.assert_allclose(saved["true_velocity"], case["interior"][:, 4:7],
                                               rtol=2e-7, atol=1e-7)
            self.assertFalse((run / "predictions" / "test").exists())


class InletScalingABGATrIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            _load_upstream()
        except ImportError as exc:
            raise unittest.SkipTest(str(exc))

    def test_real_adapter_accepts_both_scalar_scales_with_identical_inputs(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)
        case = sample("abgatr-scale", 1)
        norm = Normalizer().fit([case])
        batches = {mode: build_tensors(case, norm, frame="center", use_boundary=True,
                                      field_norm=mode)
                   for mode in ("global", "persample")}
        torch.manual_seed(8)
        model = ABGATrAdapter(d_model=8, blocks="s", num_surface_blocks=1,
                             num_volume_blocks=1, surface_anchors=4, volume_anchors=4,
                             pooling_radius=10.0).eval()
        global_prediction = model(batches["global"])
        scaled_prediction = model(batches["persample"])
        torch.testing.assert_close(global_prediction, scaled_prediction, rtol=0, atol=0)
        loss = trainer._supervised_loss(scaled_prediction, batches["persample"],
                                       {"targets": "velocity"})
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0.0)


if __name__ == "__main__":
    unittest.main()
