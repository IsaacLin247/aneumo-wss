"""Compare queue expectations with configuration persisted by the real trainer."""
import copy
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
import yaml

from scripts import run_generalization as entrypoint
from scripts import run_parent_queue as queue
from src import train_gen as trainer


def sample(case, parent, partition):
    rng = np.random.default_rng(case)
    interior = np.zeros((18, 7), np.float32)
    interior[:, :3] = rng.uniform(0.001, 0.01, (18, 3))
    interior[:, 3] = np.linspace(1, 3, 18)
    interior[:, 4:6] = [1.0, 0.2]
    wall = np.zeros((8, 7), np.float32)
    wall[:, :3] = rng.uniform(0, 0.01, (8, 3))
    inlet = np.zeros((4, 7), np.float32)
    inlet[:, 4] = 0.5
    return {"name": f"{case}_m0.001", "case": case, "m": 0.001, "Re": 200.0,
            "parent_id": parent, "partition": partition, "source_sha256": "a" * 64,
            "interior": interior, "wall": wall, "inlet": inlet,
            "outlet": inlet.copy(), "wall_wss": np.linspace(1, 2, 8).astype(np.float32)}


class ParentConfigResolutionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest_path = self.root / "manifest.json"
        self.samples = {"train": [sample(1, "training-parent", "train")],
                        "val": [sample(2, "validation-parent", "val")]}
        self.manifest = {"mode": "parent_exclusive", "conditions": ["0.001"],
                         "rows": [{"case_id": str(s["case"]), "condition": "0.001",
                                   "parent_id": s["parent_id"], "partition": role,
                                   "path": str(self.root / (s["name"] + ".npz")),
                                   "sha256": s["source_sha256"]}
                                  for role, samples in self.samples.items() for s in samples]}
        queue.write(self.manifest_path, self.manifest)
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous_threads)

    def command(self, arm="control"):
        job = {"name": arm, "arm": arm, "manifest": str(self.manifest_path),
               "seed": 1234, "iters": 1}
        command = queue._command(queue.ROOT, self.root, job, 0.0003)
        for option, value in (("--device", "cpu"), ("--eval-every", "1"),
                              ("--log-every", "1"), ("--n-sensors", "5")):
            command[command.index(option) + 1] = value
        # Real Transolver, forward/backward, serialization, and selection; only
        # synthetic sample loading and the model size/budget differ from the CLI.
        return command + ["--hidden", "8", "--layers", "1", "--slices", "2"]

    def run_training(self, command):
        def load_samples(_manifest, partition, *_args):
            if partition not in self.samples:
                raise AssertionError("The fixture must never load test fields")
            return copy.deepcopy(self.samples[partition])

        with patch.object(entrypoint, "load_benchmark", return_value=self.manifest), \
                patch.object(entrypoint, "samples_from_manifest", side_effect=load_samples), \
                redirect_stdout(io.StringIO()):
            entrypoint.main(command[3:])
        return Path(command[command.index("--run-dir") + 1])

    def test_real_trainer_saved_config_equals_frozen_velocity_candidate(self):
        for arm in ("control", "full_fixed"):
            with self.subTest(arm=arm):
                command = self.command(arm)
                raw = entrypoint.configuration(entrypoint.parser().parse_args(command[3:]))
                self.assertNotIn("selection_metric", raw["train"])
                expected = queue._resolved_config(command, self.manifest)
                run = self.run_training(command)
                self.assertEqual(queue.read(run / "config.json"), expected)
                self.assertEqual(expected["train"]["selection_metric"], "vel")
                self.assertEqual(queue.read(run / "run_metadata.json")["status"], "complete")
                self.assertEqual(queue.read(run / "run_metadata.json")["test_evaluations"], 0)

    def test_explicit_invalid_selection_is_preserved_and_rejected_by_trainer(self):
        command = self.command()
        source = yaml.safe_load((queue.ROOT / "configs/transolver.yaml").read_text())
        path = self.root / "explicit.yaml"
        for selection in ("wss", "VEL", None):
            with self.subTest(selection=selection):
                source["train"]["selection_metric"] = selection
                path.write_text(yaml.safe_dump(source))
                candidate = queue._resolved_config(command + ["--config", str(path)], self.manifest)
                self.assertEqual(candidate["train"]["selection_metric"], selection)
                with self.assertRaisesRegex(ValueError, "trained target"):
                    trainer.train_generalization(candidate, self.samples["train"],
                                                 self.samples["val"], self.root / "invalid")
                self.assertFalse((self.root / "invalid").exists())

    def test_checker_still_rejects_any_saved_configuration_drift(self):
        command = self.command()
        expected = queue._resolved_config(command, self.manifest)
        run = self.run_training(command)
        saved = queue.read(run / "config.json")
        self.assertEqual(saved, expected)
        variants = {}
        for name in ("learning_rate", "seed", "context", "missing_selection", "wrong_selection"):
            changed = variants[name] = copy.deepcopy(saved)
            if name == "learning_rate":
                changed["train"]["lr"] *= 2
            elif name == "seed":
                changed["seed"] += 1
            elif name == "context":
                changed["train"]["centroid_mode"] = "fixed"
            elif name == "missing_selection":
                del changed["train"]["selection_metric"]
            else:
                changed["train"]["selection_metric"] = "wss"
        for name, changed in variants.items():
            with self.subTest(drift=name):
                queue.write(run / "config.json", changed)
                with self.assertRaisesRegex(RuntimeError, "resolved configuration differs"):
                    queue._check_result(run, {"stage": "screen"}, expected, self.manifest, {})


if __name__ == "__main__":
    unittest.main()
