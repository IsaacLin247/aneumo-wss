"""The bounded CLI preflight must preserve native point identities."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import run_generalization as entrypoint
from tests.test_dataset_features import vascular_sample


class NativeIdentityPreflightTests(unittest.TestCase):
    def test_cli_subsets_geometry_and_identity_metadata_together(self):
        sample = vascular_sample()
        for region in ("interior", "wall"):
            sample[region] = np.tile(sample[region], (12, 1))
            sample[f"{region}_source_ids"] = np.arange(len(sample[region]), dtype=np.int64) * 3
            sample[f"{region}_canonical_xyz"] = sample[region][:, :3].astype(np.float64)
        sample["wall_wss"] = np.tile(sample["wall_wss"], 12)
        observed = []

        def forward(model, batch):
            self.assertEqual(len(batch["feat"]), 256)
            self.assertEqual(batch["abgatr_canonical_xyz"].shape, (256, 3))
            expected = np.concatenate([
                sample[f"{r}_source_ids"][np.linspace(0, len(sample[r])-1, 128, dtype=int)]
                for r in ("interior", "wall")])
            np.testing.assert_array_equal(batch["abgatr_source_ids"].numpy(), expected)
            observed.append(True)
            return torch.zeros((256, 5))

        with tempfile.TemporaryDirectory() as temp:
            manifest = Path(temp) / "manifest.json"
            manifest.write_text("{}")
            with patch.object(entrypoint, "load_benchmark", return_value={
                    "mode": "parent_exclusive", "conditions": ["0.001"]}), \
                    patch.object(entrypoint, "samples_from_manifest", return_value=[sample]), \
                    patch.object(entrypoint, "build_model", return_value=torch.nn.Linear(1, 1)), \
                    patch.object(entrypoint, "forward_model", side_effect=forward), \
                    contextlib.redirect_stdout(io.StringIO()):
                entrypoint.main(["--manifest", str(manifest), "--model", "abgatr",
                                 "--device", "cpu", "--frame", "center", "--preflight"])
        self.assertEqual(observed, [True])


if __name__ == "__main__":
    unittest.main()
