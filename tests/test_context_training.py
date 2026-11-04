"""Controlled context comparisons must hold loss queries and evaluation fixed."""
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

from src import train_gen as trainer
from src.augment import augment_sample
from src.dataset import Normalizer, build_tensors
from src.geometry_cache import GeometryFeatureCache
from tests.test_train_gen import config, sample


def context_config(input_context="sampled", centroid="sampled", cache=False, iters=2):
    cfg = config(iters=iters)
    cfg["model"].update(frame="center", use_sdf=True, use_boundary=True)
    cfg["train"].update(input_context=input_context, centroid_mode=centroid,
                        geometry_cache=cache, lr=1e-3, lr_min=1e-4, log_every=1)
    return cfg


class ContextBatchTests(unittest.TestCase):
    def setUp(self):
        self.samples = [sample(f"train-{i}", i + 1) for i in range(3)]
        self.norm = Normalizer().fit(self.samples)

    def test_all_arms_preserve_historical_draws_and_supervision_order(self):
        historical_rng = np.random.default_rng(927)
        historical_order = np.arange(3)
        expected = []
        for step in range(8):
            if step % 3 == 0:
                historical_rng.shuffle(historical_order)
            s = self.samples[historical_order[step % 3]]
            idx = historical_rng.choice(len(s["interior"]), 5, replace=False)
            expected.append((s, idx))
        self.assertTrue(any(not np.array_equal(idx, np.sort(idx)) for _, idx in expected))
        for mode in ("sampled", "full"):
            for center in ("sampled", "fixed"):
                for cached in (False, True):
                    with self.subTest(mode=mode, center=center, cached=cached):
                        cfg = context_config(mode, center, cached)
                        cache = GeometryFeatureCache() if cached else None
                        rng = np.random.default_rng(927)
                        order = np.arange(3)
                        for step, (s, idx) in enumerate(expected):
                            if step % 3 == 0:
                                rng.shuffle(order)
                            self.assertIs(s, self.samples[order[step % 3]])
                            batch, actual = trainer.prepare_training_batch(
                                s, self.norm, cfg, rng, geometry_cache=cache)
                            np.testing.assert_array_equal(actual, idx)
                            selected = batch["supervision_indices"]
                            np.testing.assert_array_equal(selected, np.arange(5) if mode == "sampled" else idx)
                            np.testing.assert_array_equal(
                                batch["t_v"][selected].numpy(), s["interior"][idx, 4:7] / self.norm.v_sd)
                            self.assertEqual(len(batch["feat"]), (5 if mode == "sampled" else 18) + 8)
                            center_xyz = (s["interior"][idx, :3].mean(0) if center == "sampled"
                                          else s["interior"][:, :3].mean(0))
                            xyz = s["interior"][idx, :3] if mode == "sampled" else s["interior"][:, :3]
                            np.testing.assert_array_equal(batch["feat"][:len(xyz), :3].numpy(),
                                                          (xyz - center_xyz) / self.norm.coord_scale)
                        self.assertEqual(rng.bit_generator.state, historical_rng.bit_generator.state)

    def test_controlled_sampled_batch_is_bit_exact_legacy_with_or_without_cache(self):
        s = self.samples[0]
        cfg = context_config()
        old_sample = augment_sample(s, cfg["augment"], np.random.default_rng(1234))
        old_batch = build_tensors(old_sample, self.norm, need_dist=True,
                                  **trainer._tensor_options(cfg))
        cfg["train"]["nearwall_weight"] = 2.0
        for cached in (False, True):
            cfg["train"]["geometry_cache"] = cached
            batch, _ = trainer.prepare_training_batch(
                s, self.norm, cfg, np.random.default_rng(1234),
                geometry_cache=GeometryFeatureCache() if cached else None)
            for key, value in old_batch.items():
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(value, batch[key]), key)
                else:
                    self.assertEqual(value, batch[key])
            torch.manual_seed(57)
            old_out = torch.randn(len(batch["feat"]), 5, requires_grad=True)
            new_out = old_out.detach().clone().requires_grad_()
            old_loss = trainer._supervised_loss(old_out, old_batch, cfg["train"])
            new_loss = trainer._supervised_loss(new_out, batch, cfg["train"])
            self.assertTrue(torch.equal(old_loss, new_loss))
            old_loss.backward()
            new_loss.backward()
            self.assertTrue(torch.equal(old_out.grad, new_out.grad))

    def test_full_context_loss_uses_only_ordered_queries_including_nearwall_weights(self):
        cfg = context_config("full")
        cfg["train"].update(nearwall_weight=2.0, nearwall_d0=0.003)
        batch, indices = trainer.prepare_training_batch(
            self.samples[0], self.norm, cfg, np.random.default_rng(15))
        torch.manual_seed(92)
        out = torch.randn(len(batch["feat"]), 5, requires_grad=True)
        selected = torch.as_tensor(indices)
        weights = 1 + 2 * torch.exp(-batch["dist"][selected] / 0.003)
        expected = (weights * ((out[selected, :3] - batch["t_v"][selected]) ** 2).sum(1)).sum() / weights.sum()
        loss = trainer._supervised_loss(out, batch, cfg["train"])
        self.assertTrue(torch.equal(loss, expected))
        loss.backward()
        unsupervised = torch.ones(len(out), dtype=torch.bool)
        unsupervised[selected] = False
        self.assertEqual(out.grad[unsupervised].abs().sum(), 0)
        self.assertEqual(out.grad[:, 3:].abs().sum(), 0)
        batch["t_v"][unsupervised] = 1e20
        batch["t_p"].fill_(1e20)
        batch["t_wss"].fill_(1e20)
        self.assertTrue(torch.equal(loss, trainer._supervised_loss(out, batch, cfg["train"])))

    def test_no_subsample_consumes_no_rng_and_fixed_center_keeps_original_sample(self):
        for ns in (0, 18, 30):
            cfg = context_config("full", "fixed", True)
            cfg["augment"]["n_sensors"] = ns
            rng = np.random.default_rng(99)
            before_rng = copy.deepcopy(rng.bit_generator.state)
            before_sample = copy.deepcopy(self.samples[0])
            _, indices = trainer.prepare_training_batch(
                self.samples[0], self.norm, cfg, rng, geometry_cache=GeometryFeatureCache())
            np.testing.assert_array_equal(indices, np.arange(18))
            self.assertEqual(before_rng, rng.bit_generator.state)
            for key, value in self.samples[0].items():
                np.testing.assert_array_equal(value, before_sample[key])

    def test_explicit_controls_reject_incompatible_protocols_but_legacy_remains(self):
        mutations = [("model", "frame", "global"), ("model", "frame", "centerscale"),
                     ("train", "targets", "all"), ("physics", "weight", 0.1),
                     ("augment", "enabled", True), ("augment", "rotate", True),
                     ("augment", "reflect", True), ("augment", "jitter_frac", 0.01),
                     ("augment", "translate", 0.01)]
        for group, key, value in mutations:
            cfg = context_config()
            cfg.setdefault(group, {})[key] = value
            with self.subTest(group=group, key=key), self.assertRaisesRegex(ValueError, "context controls"):
                trainer.prepare_training_batch(self.samples[0], self.norm, cfg, np.random.default_rng(2))
        for key, value in (("input_context", "other"), ("centroid_mode", "global"), ("geometry_cache", 1)):
            cfg = context_config()
            cfg["train"][key] = value
            with self.assertRaises(ValueError):
                trainer._context_options(cfg)
        # Old callers can still use global coordinates and all five targets.
        cfg = config(targets="all")
        with patch.object(trainer, "augment_sample", wraps=augment_sample) as old_path:
            _, indices = trainer.prepare_training_batch(self.samples[0], self.norm, cfg, np.random.default_rng(2))
        self.assertIsNone(indices)
        old_path.assert_called_once()


class ContextTrainingTests(unittest.TestCase):
    def test_real_training_legacy_parity_sampling_digest_evaluation_and_last_metrics(self):
        train = [sample("train-1", 1), sample("train-2", 2)]
        val = [sample("validation", 9, sign=-1)]
        configs = [context_config("sampled", "sampled", False, 3),
                   context_config("sampled", "sampled", True, 3),
                   context_config("full", "sampled", True, 3),
                   context_config("sampled", "fixed", True, 3),
                   context_config("full", "fixed", True, 3)]
        legacy = copy.deepcopy(configs[0])
        for key in ("input_context", "centroid_mode", "geometry_cache"):
            del legacy["train"][key]
        configs.insert(0, legacy)
        results, checkpoints, metadata = [], [], []
        with tempfile.TemporaryDirectory() as directory:
            for arm, cfg in enumerate(configs):
                cfg["train"]["report_last"] = True
                path = Path(directory) / str(arm)
                real_evaluate = trainer.evaluate
                evaluated = []

                def evaluation(model, samples, norm, device, **options):
                    self.assertNotIn("coordinate_center", options)
                    self.assertNotIn("geometry_features", options)
                    self.assertTrue(all(len(s["interior"]) == 18 for s in samples))
                    evaluated.append([s["name"] for s in samples])
                    return real_evaluate(model, samples, norm, device, **options)

                with patch.object(trainer, "evaluate", side_effect=evaluation), redirect_stdout(io.StringIO()):
                    _, result = trainer.train_generalization(cfg, train, val, path)
                results.append(result)
                checkpoints.append(torch.load(path / "last.pt", weights_only=True))
                meta = json.loads((path / "run_metadata.json").read_text())
                metadata.append(meta)
                self.assertEqual(result["last"]["iter"], 3)
                self.assertEqual(result["last"]["train"]["n_samples"], 2)
                self.assertEqual(result["last"]["val"]["n_samples"], 1)
                self.assertEqual(meta["test_evaluations"], 0)
                self.assertEqual(meta["checkpoint_sha256"]["last.pt"],
                                 trainer.hashlib.sha256((path / "last.pt").read_bytes()).hexdigest())
                self.assertTrue((path / "last_per_case_metrics.json").is_file())
                self.assertFalse((path / "predictions" / "test").exists())
                progress = [json.loads(line) for line in (path / "progress.jsonl").read_text().splitlines()]
                self.assertEqual([entry["iter"] for entry in progress], [1, 2, 3])
                self.assertGreaterEqual(result["wall_s"], result["geometry_cache_preparation_s"])
                self.assertEqual(meta["wall_s"], result["wall_s"])
                self.assertEqual(len(evaluated), 8)  # init, three updates, LAST val/train, BEST val/train
            for other in (1, 2):
                for key, value in checkpoints[0]["model"].items():
                    self.assertTrue(torch.equal(value, checkpoints[other]["model"][key]), key)
                self.assertEqual(results[0]["last"]["val"]["vel"], results[other]["last"]["val"]["vel"])
            self.assertIsNone(results[0]["sampling"]["sha256"])
            self.assertEqual(len({r["sampling"]["sha256"] for r in results[1:]}), 1)
            self.assertTrue(all(r["sampling"]["updates"] == 3 for r in results[1:]))
            self.assertEqual(metadata[1]["geometry_cache_preparation_s"], 0.0)
            self.assertGreater(metadata[2]["geometry_cache_preparation_s"], 0.0)

    def test_invalid_options_fail_before_reserving_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory) / "should-not-exist"
            for key, value in (("log_every", -1), ("log_every", True), ("report_last", "yes")):
                cfg = context_config()
                cfg["train"][key] = value
                with self.assertRaises(ValueError):
                    trainer.train_generalization(cfg, [sample("train", 1)], [sample("val", 2)], run)
                self.assertFalse(run.exists())


if __name__ == "__main__":
    unittest.main()
