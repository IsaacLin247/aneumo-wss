"""Fit diagnostics must never masquerade as validation or inspect test fields."""
import copy
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

from scripts import run_parent_fit_gate as gate
from src.benchmark import build_benchmark, load_benchmark, write_benchmark
from src.dataset import Normalizer
from src.geometry_cache import GeometryFeatureCache
from src.train_gen import _supervised_loss, prepare_training_batch
from tests.test_train_gen import ConstantModel, sample


class ParentFitGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.dataset = self.base / "data"
        self.dataset.mkdir()
        # Median wall count is 6; cases 2 and 3 are equally close, so numeric 2 wins.
        for case, walls in ((1, 2), (2, 4), (3, 8), (4, 10), (5, 14), (6, 18)):
            fixture = sample(str(case), case)
            fixture["wall"] = np.resize(fixture["wall"], (walls, 7))
            fixture["wall_wss"] = np.linspace(1, 2, walls).astype(np.float32)
            np.savez(self.dataset / f"{case}_m0.001.npz", **{key: value for key, value in fixture.items() if key != "name"})
        mapping = self.base / "parents.csv"
        with mapping.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
            for case in range(1, 7):
                writer.writerow([case, str(case), "Synthetic test source"])
        split = self.base / "split.json"
        split.write_text(json.dumps({"train": ["1", "2", "3", "4"], "val": ["5"], "test": ["6"]}))
        self.manifest_path = write_benchmark(build_benchmark(self.dataset, mapping, split), self.base / "manifest.json")
        self.manifest = load_benchmark(self.manifest_path)

    def args(self, arm="control", run="fit"):
        return ["--manifest", str(self.manifest_path), "--arm", arm, "--run-dir", str(self.base / run),
                "--device", "cpu", "--iters", "2", "--eval-every", "1", "--n-sensors", "5", "--lr", "0.1"]

    def test_selection_is_training_only_geometry_based_and_stable(self):
        row, selection = gate.select_training_case(self.manifest)
        self.assertEqual(row["case_id"], "2")
        self.assertIn(row, self.manifest["rows"])
        self.assertEqual(selection["median_training_wall_points"], 6)
        self.assertEqual(selection["candidate_partition"], "train")
        reordered = dict(self.manifest, rows=list(reversed(self.manifest["rows"])))
        self.assertEqual(gate.select_training_case(reordered)[1], selection)
        altered = copy.deepcopy(self.manifest)
        next(row for row in altered["rows"] if row["case_id"] == "2")["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "changed"):
            gate.select_training_case(altered)

    def test_gate_requires_both_absolute_error_and_relative_improvement(self):
        self.assertTrue(gate.gate_result(0.8, 0.25)["passed"])
        self.assertFalse(gate.gate_result(0.8, 0.3)["passed"])
        self.assertFalse(gate.gate_result(0.3, 0.2)["passed"])
        self.assertAlmostEqual(gate.gate_result(0.8, 0.2)["relative_reduction"], 0.75)
        for bad in (float("nan"), float("inf")):
            with self.assertRaises(FloatingPointError):
                gate.gate_result(0.8, bad)

    def test_configs_reuse_current_models_and_explicit_controls(self):
        for arm in ("control", "full_fixed", "abgatr"):
            args = gate.parser().parse_args(self.args(arm))
            args.lr = None
            cfg = gate.make_configuration(args)
            self.assertEqual(cfg["train"]["lr"], 1e-4 if arm == "abgatr" else 1e-3)
            self.assertEqual(cfg["model"]["kind"], "abgatr" if arm == "abgatr" else "transolver")
            self.assertTrue(cfg["model"]["use_boundary"])
            self.assertFalse(cfg["augment"]["enabled"])
            self.assertEqual(cfg["physics"]["weight"], 0)
            self.assertEqual(cfg["train"]["input_context"], "full" if arm == "full_fixed" else "sampled")
            self.assertEqual(cfg["train"]["centroid_mode"], "fixed" if arm == "full_fixed" else "sampled")
            if arm != "abgatr":
                self.assertEqual((cfg["model"]["hidden"], cfg["model"]["layers"], cfg["model"]["slice_num"]), (256, 5, 32))

    def test_full_input_still_supervises_only_exact_4096_queries(self):
        fixture = sample("large", 12)
        fixture["interior"] = np.resize(fixture["interior"], (5000, 7))
        args = gate.parser().parse_args(self.args("full_fixed"))
        args.n_sensors = 4096
        cfg = gate.make_configuration(args)
        batch, indices = prepare_training_batch(fixture, Normalizer().fit([fixture]), cfg,
                                                np.random.default_rng(1234), "cpu", GeometryFeatureCache())
        self.assertEqual(len(batch["feat"]), 5008)
        self.assertEqual(len(indices), 4096)
        output = batch["t_v"].new_zeros((5008, 5), requires_grad=True)
        _supervised_loss(output, batch, cfg["train"]).backward()
        selected = np.zeros(5008, bool)
        selected[indices] = True
        self.assertTrue(torch.equal(output.grad[~selected], torch.zeros_like(output.grad[~selected])))
        self.assertTrue((output.grad[selected, :3].norm(dim=1) > 0).all())

    def test_fit_only_loads_train_and_reports_no_validation(self):
        loaded = []
        evaluated = []
        original_load, original_eval = gate.load_sample, gate.evaluate

        def guarded_load(path, **kwargs):
            self.assertEqual(Path(path).name, "2_m0.001.npz")
            loaded.append(str(path))
            return original_load(path, **kwargs)

        def guarded_eval(model, samples, *args, **kwargs):
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0]["partition"], "train")
            evaluated.append(samples[0]["name"])
            return original_eval(model, samples, *args, **kwargs)

        with patch.object(gate, "build_model", return_value=ConstantModel()), \
                patch.object(gate, "load_sample", side_effect=guarded_load), \
                patch.object(gate, "evaluate", side_effect=guarded_eval), redirect_stdout(io.StringIO()):
            result = gate.main(self.args())
        self.assertEqual(len(loaded), 1)
        self.assertEqual(len(evaluated), 3)
        self.assertEqual(result["normalization_fit_samples"], ["2_m0.001"])
        self.assertEqual(result["validation_evaluations"], 0)
        self.assertEqual(result["test_evaluations"], 0)
        self.assertEqual(result["best"]["iteration"], 2)
        self.assertLess(result["last"]["vel"], result["initial"]["vel"])
        self.assertEqual(result["sampling_updates"], 2)
        self.assertFalse(result["benchmark_initialization_allowed"])
        completion = json.loads((self.base / "fit/completion.json").read_text())
        loaded_rows = json.loads((self.base / "fit/loaded_samples.json").read_text())
        self.assertIn(loaded_rows[0], self.manifest["rows"])
        self.assertEqual(completion["status"], "complete")
        self.assertEqual(completion["result_sha256"], gate.sha256_file(self.base / "fit/result.json"))
        checkpoint = torch.load(self.base / "fit/best.pt", weights_only=False)
        self.assertEqual(checkpoint["selection_partition"], "train")
        self.assertFalse(checkpoint["benchmark_initialization_allowed"])
        before = (self.base / "fit/result.json").read_bytes()
        with self.assertRaises(FileExistsError):
            gate.main(self.args())
        self.assertEqual((self.base / "fit/result.json").read_bytes(), before)

    def test_preflight_never_loads_test_or_scores_validation(self):
        loaded = []
        original = gate.load_sample

        def guarded(path, **kwargs):
            case = int(Path(path).name.split("_")[0])
            self.assertNotEqual(case, 6)
            loaded.append(case)
            return original(path, **kwargs)

        with patch.object(gate, "build_model", return_value=ConstantModel()), \
                patch.object(gate, "load_sample", side_effect=guarded), \
                patch.object(gate, "evaluate", side_effect=AssertionError("Preflight must not score")), \
                redirect_stdout(io.StringIO()):
            result = gate.main(self.args(run="preflight") + ["--preflight"])
        self.assertEqual(sorted(loaded), [1, 2, 3, 4, 5])
        self.assertTrue(result["preflight_passed"])
        self.assertEqual(result["backward_sample"], "4_m0.001")
        self.assertEqual(result["backward_nodes"], 15)
        self.assertEqual(result["supervised_interior_nodes"], 5)
        self.assertEqual(result["checked_forward"][1]["sample"], "5_m0.001")
        self.assertFalse((self.base / "preflight/best.pt").exists())

    def test_nonfinite_gradients_fail_closed_with_failure_artifact(self):
        model = ConstantModel()
        model.value.register_hook(lambda gradient: gradient * float("nan"))
        with patch.object(gate, "build_model", return_value=model), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(FloatingPointError, "gradient"):
                gate.main(self.args())
        self.assertTrue((self.base / "fit/failure.json").is_file())
        self.assertFalse((self.base / "fit/completion.json").exists())
        self.assertFalse((self.base / "fit/result.json").exists())

    def test_rejects_nontraining_fit_and_forbids_test_loading(self):
        row = next(row for row in self.manifest["rows"] if row["partition"] == "test")
        with self.assertRaisesRegex(ValueError, "cannot load"):
            gate.load_row(row, ("test",))
        fixture = sample("wrong", 1)
        fixture["partition"] = "val"
        with self.assertRaisesRegex(ValueError, "only real training"):
            gate.fit_one({}, fixture, self.base, {}, "control")


if __name__ == "__main__":
    unittest.main()
