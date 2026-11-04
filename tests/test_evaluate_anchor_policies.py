"""Frozen weights, validation-only loading, source binding and paired metrics."""
from contextlib import ExitStack, redirect_stdout
import copy
import csv
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("same_weight_anchors", ROOT / "benchmarks/parent_replication_20261010/evaluate_anchor_policies.py")
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)

from scripts import evaluate_benchmark, run_parent_queue
from scripts.smoke_benchmark import pipe_fixture
from src import dataset, models
from src.abgatr_anchors import geometry_fps_provenance
from src.benchmark import build_benchmark, load_benchmark, write_benchmark


class TinyPolicyModel(torch.nn.Module):
    """Only a test double: changing evaluation policy changes the known output."""
    accepts_batch = True

    def __init__(self, policy="eval_indices"):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(.4))
        self.eval_anchor_policy = policy
        self.calls = []

    def provenance(self):
        value = {"implementation": "test-double", "pooling_neighbors": "nearest32_radius",
                 "evaluation_anchors": "deterministic evenly spaced point indices"}
        if self.eval_anchor_policy == "geometry_fps":
            value.update(evaluation_anchors="deterministic geometry-only farthest-point sampling",
                         eval_anchor_policy="geometry_fps", evaluation_anchor_policy=geometry_fps_provenance())
        return value

    def forward(self, batch):
        self.calls.append(self.eval_anchor_policy)
        factor = 1.0 if self.eval_anchor_policy == "eval_indices" else .9
        velocity = (batch["abgatr_pos"] * self.weight * .1 + batch["abgatr_vectors"][:, 2, :] * .75) * factor
        return torch.cat([velocity, velocity.new_zeros((len(velocity), 2))], dim=1)


class PairMechanismTests(unittest.TestCase):
    def batch(self):
        return {"abgatr_pos": torch.arange(15, dtype=torch.float32).reshape(5, 3),
                "abgatr_vectors": torch.ones((5, 3, 3)),
                "interior_mask": torch.tensor([True, True, True, False, False]), "scales": (2., 0., 1., 1.)}

    def test_same_tensor_and_weight_pair_with_native_repeat_and_restore(self):
        model = TinyPolicyModel("geometry_fps").eval()
        batch = self.batch()
        before = probe.fingerprint({"state": model.state_dict(), "batch": batch})
        values, provenance, repeat = probe.compare_batch(model, batch, models.forward_model, "geometry_fps")
        self.assertEqual(model.calls, ["geometry_fps", "eval_indices", "geometry_fps"])
        self.assertEqual(model.eval_anchor_policy, "geometry_fps")
        self.assertEqual(repeat, 0.)
        np.testing.assert_allclose(values["geometry_fps"], .9 * values["eval_indices"], rtol=1e-6)
        self.assertEqual(probe.fingerprint({"state": model.state_dict(), "batch": batch}), before)
        probe.validate_policy_provenance(provenance, model.provenance(), "geometry_fps", geometry_fps_provenance())
        bad = copy.deepcopy(provenance)
        bad["eval_indices"]["pooling_neighbors"] = "upstream"
        with self.assertRaisesRegex(ValueError, "beyond evaluation"):
            probe.validate_policy_provenance(bad, model.provenance(), "geometry_fps", geometry_fps_provenance())

    def test_policy_restored_on_exception_and_training_mode_rejected(self):
        model = TinyPolicyModel().eval()
        with self.assertRaisesRegex(RuntimeError, "injected"):
            with probe.evaluation_policy(model, "geometry_fps"):
                raise RuntimeError("injected")
        self.assertEqual(model.eval_anchor_policy, "eval_indices")
        model.train()
        with self.assertRaisesRegex(ValueError, "evaluation-only"):
            with probe.evaluation_policy(model, "geometry_fps"):
                pass

    def test_mutated_input_is_rejected(self):
        model, batch = TinyPolicyModel().eval(), self.batch()
        def mutate(model, batch):
            batch["abgatr_pos"][0, 0] += 1
            return model(batch)
        with self.assertRaisesRegex(ValueError, "repeat|changed"):
            probe.compare_batch(model, batch, mutate, "eval_indices")

    def test_weight_mutation_is_rejected_even_when_predictions_unchanged(self):
        model, batch = TinyPolicyModel().eval(), self.batch()
        model.register_buffer("untouched", torch.zeros(1))
        def mutate(model, batch):
            model.untouched.add_(1)
            return model(batch)
        with self.assertRaisesRegex(ValueError, "changed model weights"):
            probe.compare_batch(model, batch, mutate, "eval_indices")

    def test_nonfinite_prediction_fails(self):
        with self.assertRaisesRegex(ValueError, "Invalid model output"):
            probe.compare_batch(TinyPolicyModel().eval(), self.batch(),
                                lambda model, batch: torch.full((5, 5), float("nan")), "eval_indices")

    def test_source_exception_cannot_change_normalization_or_pooling(self):
        old = {"src/dataset.py": "same", "src/abgatr_adapter.py": "old", "src/abgatr_pooling.py": "same"}
        new = dict(old, **{"src/abgatr_adapter.py": "new", "src/abgatr_anchors.py": "new"})
        probe.source_changes(old, new)
        for key in ("src/dataset.py", "src/abgatr_pooling.py", "scripts/unreviewed.py"):
            with self.assertRaisesRegex(ValueError, "beyond"):
                probe.source_changes(old, dict(new, **{key: "changed"}))

    def test_relocation_cannot_reassign_parent_or_modify_file_identity(self):
        saved = {"dataset_root": "/old/data", "rows": [{"path": "/old/data/1.npz", "parent_id": "1", "sha256": "fixed"}]}
        current = {"dataset_root": "/new/data", "rows": [{"path": "/new/data/1.npz", "parent_id": "1", "sha256": "fixed"}]}
        probe.relocated_snapshot(saved, current)
        for key, value in (("parent_id", "2"), ("sha256", "changed"), ("path", "/new/data/2.npz")):
            bad = copy.deepcopy(current)
            bad["rows"][0][key] = value
            with self.assertRaisesRegex(ValueError, "beyond dataset-root"):
                probe.relocated_snapshot(saved, bad)

    def test_equal_parent_weighting_does_not_overweight_more_siblings(self):
        cases = []
        for parent, error in (("A", .1), ("A", .3), ("B", .8)):
            records = {}
            for policy, shift in (("eval_indices", 0), ("geometry_fps", -.05)):
                spatial = {key: None if key == "direction_mean_degrees" else 0. for key in probe.SPATIAL_KEYS}
                records[policy] = {"velocity_relative_l2": error + shift, "spatial": spatial}
            cases.append({"parent_id": parent, "policies": records})
        result = probe.summarize_cases(cases)
        self.assertAlmostEqual(result["parent_macro"]["eval_indices"]["velocity_relative_l2"], .5)
        self.assertAlmostEqual(result["error_change_geometry_minus_index"], -.05)
        self.assertIsNone(result["parent_macro"]["geometry_fps"]["direction_mean_degrees"])


class FrozenRunFixture(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.data = self.base / "data"
        self.data.mkdir()
        for case in range(1, 4):
            np.savez_compressed(self.data / f"{case}_m0.001.npz", **pipe_fixture(case, .003 + case * .0002, seed=case))
        mapping = self.base / "mapping.csv"
        with mapping.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["case_id", "parent_id", "ancestry_evidence"])
            for case in range(1, 4):
                writer.writerow([case, str(case), "Independent analytic software fixture"])
        split = self.base / "split.json"
        probe.write(split, {"train": ["1"], "val": ["2"], "test": ["3"]})
        self.manifest_path = self.base / "manifest.json"
        write_benchmark(build_benchmark(self.data, mapping, split), self.manifest_path)
        self.manifest = load_benchmark(self.manifest_path)
        self.sources = probe.source_inventory(ROOT)
        self.norm = dataset.Normalizer().fit([dataset.load_sample(self.data / "1_m0.001.npz")])
        self.run_dirs = []
        for seed in probe.SEEDS:
            path = self.base / f"seed{seed}"
            path.mkdir()
            self.run_dirs.append(path)
            cfg = {"seed": seed, "device": "cpu", "model": {"kind": "abgatr", "use_boundary": True,
                    "frame": "center", "pooling_neighbors": "nearest32_radius", "eval_anchor_policy": "eval_indices"},
                   "train": {"field_norm": "global", "targets": "velocity", "selection_metric": "vel", "report_last": True, "iters": 2},
                   "physics": {"weight": 0}, "fluid": {"rho": 1060.},
                   "benchmark": {"mode": "parent_exclusive", "manifest_sha256": probe.sha(self.manifest_path),
                                 "manifest_path": str(self.manifest_path), "selected_condition": "0.001"}}
            model = TinyPolicyModel().eval()
            selected, final = self.write_checkpoint(path, model, cfg, "best.pt", 1), self.write_checkpoint(path, model, cfg, "last.pt", 2)
            result = {"reload_verified": True, "checkpoint": "best.pt", "iter": 1, "last_iter": 2,
                      "selection_metric": "vel", "selection_aggregation": "group_macro", "selection_score": selected,
                      "val": {"group_macro": {"vel": selected}},
                      "last": {"iter": 2, "checkpoint": "last.pt", "val": {"group_macro": {"vel": final}}}}
            cohort_rows = [row for row in self.manifest["rows"] if row["partition"] in {"train", "val"}]
            metadata = {"status": "complete", "reload_verified": True, "test_evaluations": 0,
                        "cohorts": {role: [Path(row["path"]).stem for row in cohort_rows if row["partition"] == role] for role in ("train", "val")},
                        "source_sha256": {key.removeprefix("src/"): value for key, value in self.sources.items() if key.startswith("src/")},
                        "selection": {"partition": "val", "metric": "vel", "aggregation": "group_macro", "direction": "min"},
                        "best_iter": 1, "last_iter": 2, "model_provenance": model.provenance(),
                        "checkpoint_sha256": {name: probe.sha(path / name) for name in probe.CHECKPOINTS}}
            provenance = {"command": ["fixture"], "source_sha256": {key: value for key, value in self.sources.items()
                          if key.startswith("src/") or key == "scripts/run_generalization.py"}}
            for name, value in (("config.json", cfg), ("result.json", result), ("run_metadata.json", metadata),
                                ("source_provenance.json", provenance), ("loaded_manifest.json", self.manifest), ("loaded_samples.json", cohort_rows)):
                probe.write(path / name, value)

    def write_checkpoint(self, path, model, cfg, filename, iteration):
        records = {"train": [], "val": []}
        for row in self.manifest["rows"]:
            if row["partition"] == "test":
                continue
            sample = dataset.load_sample(row["path"])
            batch = dataset.build_tensors(sample, self.norm, use_boundary=True, frame="center")
            with torch.no_grad():
                prediction = model(batch)[batch["interior_mask"], :3].numpy() * self.norm.v_sd
            truth = batch["t_v"][batch["interior_mask"]].numpy() * self.norm.v_sd
            records[row["partition"]].append({"case": int(row["case_id"]), "parent_id": row["parent_id"], "source_sha256": row["sha256"],
                "name": Path(row["path"]).stem, "vel": dataset.relative_l2(prediction.reshape(-1), truth.reshape(-1))})
        score = records["val"][0]["vel"]
        torch.save({"model": model.state_dict(), "cfg": cfg, "it": iteration, "selection_score": score,
                    "selection_metric": "vel", "selection_aggregation": "group_macro", "norm": self.norm.state(),
                    "norm_dtypes": {"coord_mu": str(self.norm.coord_mu.dtype), "coord_sd": str(self.norm.coord_sd.dtype)}}, path / filename)
        probe.write(path / ("per_case_metrics.json" if filename == "best.pt" else "last_per_case_metrics.json"), records)
        return score

    def state(self):
        return probe.validate_run(self.run_dirs[0], self.manifest, probe.sha(self.manifest_path), self.sources)

    def test_complete_mock_execution_loads_only_validation_and_never_optimizes_or_refits(self):
        args = SimpleNamespace(repo_root=str(ROOT), reference_repo=None, manifest=str(self.manifest_path),
                               run_dir=list(map(str, self.run_dirs)), output_dir=str(self.base / "comparison"), device="cpu")
        original = {str(path): probe.sha(path) for directory in self.run_dirs for path in directory.iterdir()}
        original_loader = dataset.load_sample
        loaded = []
        def validation_only(path, **kwargs):
            self.assertEqual(Path(path).name, "2_m0.001.npz")
            loaded.append(str(path))
            return original_loader(path, **kwargs)
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(run_parent_queue, "_validate_manifest"))  # tiny three-parent fixture only
            stack.enter_context(patch.object(models, "build_model", side_effect=lambda cfg, _: TinyPolicyModel(cfg["model"]["eval_anchor_policy"])))
            stack.enter_context(patch.object(dataset, "load_sample", side_effect=validation_only))
            stack.enter_context(patch.object(dataset.Normalizer, "fit", side_effect=AssertionError("must not refit")))
            stack.enter_context(patch.object(torch.optim, "AdamW", side_effect=AssertionError("must not optimize")))
            stack.enter_context(patch.object(evaluate_benchmark, "evaluate_run", side_effect=AssertionError("must not final-test")))
            stack.enter_context(patch.object(evaluate_benchmark, "_verify_state", side_effect=AssertionError("must not final-test")))
            result = probe.run(args)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(result["field_loads"], {"train": 0, "val": 1, "test": 0})
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertEqual(len(result["records"]), 6)
        self.assertEqual(set(result["comparison"]), set(probe.CHECKPOINTS))
        self.assertEqual({str(path): probe.sha(path) for directory in self.run_dirs for path in directory.iterdir()}, original)
        self.assertTrue(all(probe.sha(Path(args.output_dir) / path) == digest for path, digest in result["output_artifact_sha256"].items()))
        with self.assertRaisesRegex(ValueError, "Output must be new"):
            probe.run(args)

    def test_artifact_mutations_are_rejected(self):
        mutations = [("run_metadata.json", lambda x: x.update(test_evaluations=1)),
                     ("run_metadata.json", lambda x: x.update(status="running")),
                     ("run_metadata.json", lambda x: x["source_sha256"].update({"dataset.py": "changed"})),
                     ("config.json", lambda x: x["train"].update(field_norm="persample")),
                     ("config.json", lambda x: x["benchmark"].update(manifest_sha256="changed")),
                     ("per_case_metrics.json", lambda x: x["val"][0].update(parent_id="wrong")),
                     ("loaded_samples.json", lambda x: x.pop()),
                     ("result.json", lambda x: x.update(last_iter=999))]
        self.state()
        for filename, mutate in mutations:
            with self.subTest(filename=filename, mutate=mutate):
                path = self.run_dirs[0] / filename
                payload = path.read_bytes()
                value = json.loads(payload)
                mutate(value)
                probe.write(path, value)
                with self.assertRaises(ValueError):
                    self.state()
                path.write_bytes(payload)
        path = self.run_dirs[0] / "last.pt"
        path.write_bytes(path.read_bytes() + b"altered")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.state()

    def test_checkpoint_mutation_after_admission_is_rejected(self):
        state = self.state()
        path = self.run_dirs[0] / "best.pt"
        path.write_bytes(path.read_bytes() + b"altered")
        with self.assertRaisesRegex(ValueError, "changed after"):
            probe.load_checkpoint(state, "best.pt", evaluate_benchmark._restore_normalizer)

    def test_partial_seed_inventory_and_cross_recipe_pairing_are_rejected(self):
        states = [probe.validate_run(path, self.manifest, probe.sha(self.manifest_path), self.sources) for path in self.run_dirs]
        probe.validate_run_set(states)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            probe.validate_run_set(states[:2])
        bad = copy.deepcopy(states)
        bad[1]["cfg"]["train"]["iters"] = 100
        with self.assertRaisesRegex(ValueError, "same scientific"):
            probe.validate_run_set(bad)


if __name__ == "__main__":
    unittest.main()
