"""Allocator contracts and a real-AdamW sentinel on the original-length schedule."""
import copy
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("memory_recovery_probe", ROOT / "benchmarks/parent_recovery_20261012/memory_probe.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)
from benchmarks.parent_replication_20261010.evaluate_anchor_policies import fingerprint


def fixture_core(fail_at=None):
    core = SimpleNamespace()
    core.build_model = lambda: torch.nn.Linear(1, 1)
    core.prepare_training_batch = lambda sample, **kwargs: (torch.tensor([[1.], [2.]]), np.array([9, 3]))
    core._eval_one = lambda model, sample: {"vel": .5}
    core.evaluate = lambda model, samples: {"group_macro": {"vel": np.mean([core._eval_one(model, sample)["vel"] for sample in samples])}}
    def train(cfg, samples, val, path, test_samples=None):
        assert test_samples is None
        core.observed_cfg = copy.deepcopy(cfg)
        torch.manual_seed(1234)
        model = core.build_model()
        core.observed_model = model
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
        minimum = 1e-6 / cfg["train"]["lr"]
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: minimum + (1-minimum)*.5*(1+np.cos(np.pi*step/cfg["train"]["iters"])))
        core.schedule = schedule
        for iteration in range(cfg["train"]["iters"] + 1):
            if iteration:
                batch, _ = core.prepare_training_batch(samples[(iteration-1) % len(samples)])
                if fail_at == iteration:
                    raise torch.cuda.OutOfMemoryError("injected native fragmentation")
                loss = model(batch).square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
            if iteration % 450 == 0:
                core.evaluate(model, val)
    core.train_generalization = train
    return core


class MemoryProbeTests(unittest.TestCase):
    def test_allocator_contract_rejects_extra_settings_and_wrong_arm(self):
        probe.validate_allocator_environment("native", {})
        probe.validate_allocator_environment("native", {"PYTORCH_CUDA_ALLOC_CONF": "backend:native"})
        probe.validate_allocator_environment("expandable", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
        for arm, env in (("native", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}),
                         ("expandable", {}), ("native", {"PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync"}),
                         ("expandable", {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128"}),
                         ("native", {"PYTORCH_ALLOC_CONF": "anything"})):
            with self.subTest(arm=arm, env=env), self.assertRaises(ValueError):
                probe.validate_allocator_environment(arm, env)

    def execute_fixture(self, fail_at=None):
        core = fixture_core(fail_at)
        cfg = {"device": "cpu", "train": {"iters": 6750, "lr": .0003}}
        train = [{"name": f"train{i}", "case": i, "partition": "train"} for i in range(54)]
        val = [{"name": f"val{i}", "case": 100+i, "partition": "val"} for i in range(18)]
        original_step = torch.optim.AdamW.step
        original_prepare = core.prepare_training_batch
        with tempfile.TemporaryDirectory() as tmp, patch.object(probe, "memory_stats", return_value={"allocated_bytes": 0}):
            result = probe.production(cfg, train, val, Path(tmp), {"train": core, "torch": torch, "fingerprint": fingerprint})
            events = [probe.json.loads(line) for line in (Path(tmp)/"events.jsonl").read_text().splitlines()]
        self.assertIs(torch.optim.AdamW.step, original_step)
        self.assertIs(core.prepare_training_batch, original_prepare)
        return result, events, core

    def test_500_actual_optimizer_steps_keep_6750_schedule_and_two_complete_evaluations(self):
        result, events, core = self.execute_fixture()
        self.assertTrue(result["passed"])
        self.assertTrue(result["discarded"])
        self.assertFalse(result["training_complete"])
        self.assertEqual(result["optimizer_updates"], 500)
        self.assertEqual(result["attempted_updates"], 500)
        self.assertEqual([x["after_updates"] for x in result["evaluations"]], [0, 450])
        self.assertEqual(len(result["visited_train_case_ids"]), 54)
        self.assertEqual(core.observed_cfg["train"]["iters"], 6750)
        self.assertEqual(core.schedule.last_epoch, 499)
        expected_lr = 1e-6 + (.0003-1e-6)*.5*(1+math.cos(math.pi*499/6750))
        self.assertAlmostEqual(result["last_learning_rates_used"][0], expected_lr, places=15)
        self.assertEqual(sum(row["phase"] == "optimizer_step_complete" for row in events), 500)
        self.assertNotEqual(result["initial_weight_sha256"], result["final_model_state_sha256"])

    def test_native_oom_has_completed_prepared_attempted_counts_and_no_fake_completion(self):
        result, events, core = self.execute_fixture(37)
        self.assertFalse(result["passed"])
        self.assertEqual(result["status"], "failed_oom")
        self.assertEqual(result["optimizer_updates"], 36)
        self.assertEqual(result["prepared_batches"], 37)
        self.assertEqual(result["attempted_updates"], 37)
        self.assertNotEqual(result["completed_sampling_sha256"], result["prepared_sampling_sha256"])
        self.assertEqual(result["last_case_id"], "36")
        self.assertFalse(result["training_complete"])

    def test_query_hash_is_order_sensitive_and_matches_training_encoding(self):
        sample = {"name": "case1005"}
        indices = np.array([3, 7, 1])
        actual = probe.query_payload(sample, indices)
        identity = sample["name"].encode()
        expected = np.asarray([len(identity),len(indices)], dtype="<u8").tobytes()+identity+indices.astype("<i8").tobytes()
        self.assertEqual(actual, expected)
        self.assertNotEqual(actual, probe.query_payload(sample, indices[::-1]))

    def test_equivalence_requires_exact_inputs_and_meaningful_gradients(self):
        native = {"mode": "equivalence", "status": "complete_equivalence", "passed": True,
                  "allocator": {"arm": "native"}, "optimizer_updates": 0, "loss": .5,
                  "initial_weight_sha256": "same", "batch_sha256": "same"}
        candidate = dict(native, allocator={"arm": "expandable"})
        arrays = {key: np.arange(6, dtype=np.float64)+1 for key in ("prediction", "gradient", "post_clip_gradient")}
        self.assertTrue(probe.compare_equivalence(candidate, native, arrays, arrays)["passed"])
        with self.assertRaisesRegex(ValueError, "identity"):
            probe.compare_equivalence(dict(candidate, initial_weight_sha256="different"), native, arrays, arrays)
        changed = dict(arrays, gradient=arrays["gradient"]+1e-2)
        self.assertFalse(probe.compare_equivalence(candidate, native, changed, arrays)["passed"])
        self.assertFalse(probe.compare_equivalence(dict(candidate, loss=.6), native, arrays, arrays)["passed"])


if __name__ == "__main__":
    unittest.main()
