"""Real tiny checkpoint forwards verify physical scaling and training-only queries."""
import io
import json
from contextlib import redirect_stdout
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import analyze_context_queue as analysis
from src.dataset import Normalizer, build_tensors, load_sample
from src.models import build_model
from src.train_gen import _save_checkpoint
from tests import test_context_queue as queue_tests
from tests.test_train_gen import sample


class ContextAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.fixture = queue_tests.ContextQueueTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f = self.fixture
        code, self.status = f.run_queue()
        self.assertEqual(code, 0)
        self.output = f.root / "analysis"
        manifest = json.loads((f.output / "frozen_pilot_manifest.json").read_text())
        rows, samples = [], []
        for case in range(1, 18):
            s = sample(f"{case}_m0.001", case)
            if case == 1:
                s["interior"] = np.tile(s["interior"], (228, 1))[:4097]
            path = f.data / f"{case}_m0.001.npz"
            np.savez_compressed(path, **s)
            rows.append({"case_id": str(case), "partition": "train" if case <= 16 else "val",
                         "condition": "0.001", "path": str(path), "sha256": analysis.digest(path)})
            if case <= 16:
                samples.append(s)
        manifest["rows"] = rows
        f.write(f.output / "frozen_pilot_manifest.json", manifest)
        norm = Normalizer().fit(samples)
        norm.v_sd = 3.0  # Nonunit scale makes incorrect physical-unit inversion visible.
        configs = json.loads((f.output / "frozen_job_configs.json").read_text())
        for job in self.status["jobs"]:
            run = f.output / job["name"]
            f.write(run / "pilot_manifest.json", manifest)
            cfg = json.loads((run / "config.json").read_text())
            # All 15 fake runs use real tiny Transolvers; this fixture checks the
            # analyzer, not AB-GATr equivalence or the scientific queue's capacity.
            cfg["model"] = {"kind": "transolver", "hidden": 8, "heads": 2,
                            "layers": 1, "slice_num": 2, "frame": "center",
                            "use_boundary": True, "out_dim": 5}
            cfg["pilot"]["manifest_sha256"] = analysis.digest(run / "pilot_manifest.json")
            f.write(run / "config.json", cfg)
            configs[job["name"]] = {key: value for key, value in cfg.items() if key != "pilot"}
            batch = build_tensors(samples[1], norm, frame="center", use_boundary=True)
            model = build_model(cfg, batch["feat"].shape[1])
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
                model.head[-1].bias[:3] = torch.tensor([1.0, 0.2, 0.0]) / norm.v_sd
            _save_checkpoint(run / "last.pt", model, norm, cfg, 2000, 0.8, "vel")
            meta = json.loads((run / "run_metadata.json").read_text())
            meta["checkpoint_sha256"]["last.pt"] = analysis.digest(run / "last.pt")
            f.write(run / "run_metadata.json", meta)
            (run / "log.csv").write_text("iter,val_vel\n0,1.0\n")
            result = json.loads((run / "result.json").read_text())
            score = {"sampled_sampled": 1.0, "sampled_fixed": 0.8,
                     "full_sampled": 0.7, "full_fixed": 0.6, "abgatr_reference": 0.9}[job["arm"]]
            for metrics in (result["train"], result["val"], result["last"]["train"], result["last"]["val"]):
                metrics["vel"] = metrics["group_macro"]["vel"] = score
            result["selection_score"] = score
            result["geometry_cache_preparation_s"] = 0.1
            f.write(run / "result.json", result)
        f.write(f.output / "frozen_job_configs.json", configs)

    def invoke(self):
        with patch.object(analysis, "ROOT", self.fixture.repo), redirect_stdout(io.StringIO()):
            return analysis.main(["--queue-root", str(self.fixture.output),
                                  "--output-dir", str(self.output), "--device", "cpu"])

    def test_actual_checkpoint_forwards_restore_norm_and_load_only_training(self):
        loaded = []
        real_prepare = analysis.prepare_training_batch
        prepared = []

        def checked_load(path, **kwargs):
            loaded.append(path)
            self.assertLessEqual(int(path.split("/")[-1].split("_")[0]), 16)
            return load_sample(path, **kwargs)

        def checked_prepare(s, norm, cfg, rng, **kwargs):
            self.assertEqual(norm.coord_mu.dtype, np.dtype("float32"))
            self.assertEqual(norm.coord_sd.dtype, np.dtype("float32"))
            self.assertEqual(norm.v_sd, 3.0)
            batch, indices = real_prepare(s, norm, cfg, rng, **kwargs)
            if s["case"] == 1:
                self.assertEqual(len(indices), 4096)
                prepared.append(indices.copy())
            return batch, indices

        with patch.object(analysis, "load_sample", side_effect=checked_load), \
                patch.object(analysis, "prepare_training_batch", side_effect=checked_prepare):
            summary = self.invoke()
        self.assertEqual(len(loaded), 16)
        self.assertEqual(len(summary["jobs"]), 15)
        self.assertEqual(summary["test_evaluations"], 0)
        self.assertTrue(all(np.array_equal(prepared[0], indices) for indices in prepared))
        for job in summary["jobs"]:
            for error in job["same_query_means"].values():
                self.assertLess(abs(error), 1e-6)
        for contrast in summary["paired_contrasts"]:
            for metric in ("selected_val", "last_val", "last_train"):
                self.assertAlmostEqual(contrast[metric]["fixed_center_effect_sampled_input"], -0.2)
                self.assertAlmostEqual(contrast[metric]["full_input_effect_sampled_center"], -0.3)
                self.assertAlmostEqual(contrast[metric]["interaction"], 0.1)
                self.assertAlmostEqual(contrast[metric]["combined_full_fixed_minus_control"], -0.4)
        first = json.loads((self.output / "seed1234_sampled_sampled_mechanism.json").read_text())
        self.assertEqual(first[0]["n_queries"], 4096)
        self.assertEqual(len(first[0]["ordered_query_sha256"]), 64)

    def test_bad_checkpoint_or_schedule_refused_before_output(self):
        path = self.fixture.output / self.status["jobs"][0]["name"] / "last.pt"
        path.write_bytes(path.read_bytes() + b"changed weights")
        with self.assertRaisesRegex(RuntimeError, "checkpoint checksum"):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_changed_validation_bytes_are_hash_checked_without_loading_labels(self):
        manifest = json.loads((self.fixture.output / "frozen_pilot_manifest.json").read_text())
        validation_path = next(row["path"] for row in manifest["rows"] if row["partition"] == "val")
        with open(validation_path, "ab") as handle:
            handle.write(b"changed")
        with patch.object(analysis, "load_sample") as loader, \
                self.assertRaisesRegex(ValueError, "dataset bytes changed"):
            self.invoke()
        loader.assert_not_called()
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
