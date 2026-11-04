"""Matched-LR attribution preserves scientific sources, references, and pairing."""
import copy
from contextlib import ExitStack, redirect_stderr
import io
from pathlib import Path
import shutil
import signal
import unittest
from unittest.mock import Mock, patch

from benchmarks.parent_followup_20261007 import run_matched_lr as matched
from benchmarks.parent_followup_20261006 import run_pooling_comparison as pooling
from scripts import run_parent_queue as queue
from tests import test_parent_queue as queue_fixtures
from tests import test_pooling_comparison as pooling_fixtures


class MatchedLRQueueTests(unittest.TestCase):
    def setUp(self):
        self.fixture = queue_fixtures.ParentQueueTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root, self.repo = self.fixture.root, self.fixture.repo
        # Real config and helper bytes make the original-checkout binding real.
        for relative in ("configs/abgatr.yaml", "scripts/run_parent_queue.py", "scripts/analyze_parent_queue.py"):
            shutil.copyfile(matched.ROOT / relative, self.repo / relative)
        self.fixture.mutation = self.enrich_environment
        self.assertEqual(self.fixture._run()[0], 0)
        self.original = self.fixture.output
        nearest = pooling_fixtures.PoolingComparisonTests()
        nearest.fixture, nearest.old_repo = self.fixture, self.repo
        nearest.root, nearest.reference = self.root, self.original
        nearest.repo = self.root / "nearest_repo"
        shutil.copytree(self.repo, nearest.repo)
        nearest.config = nearest.repo / "configs/abgatr_nearest32.yaml"
        shutil.copyfile(matched.ROOT / "configs/abgatr_nearest32.yaml", nearest.config)
        shutil.copyfile(matched.ROOT / "src/abgatr_pooling.py", nearest.repo / "src/abgatr_pooling.py")
        nearest.output, nearest.protocol = self.root / "nearest_queue", self.root / "nearest_protocol.json"
        queue.write(nearest.protocol, queue.read(matched.ROOT /
                    "benchmarks/parent_followup_20261006/pooling_comparison_protocol.json"))
        nearest.proofs = {}
        for name in ("diagnostic", "preflight", "fit"):
            nearest.proofs[name] = self.root / f"{name}_proof.json"
            queue.write(nearest.proofs[name], {"fixture": name})
        nearest.mutation, nearest.tie = None, False
        self.fixture.output, self.fixture.commands = nearest.output, []
        self.assertEqual(nearest.run_comparison()[0], 0)
        self.nearest = nearest.output
        self.output, self.protocol = self.root / "matched", self.root / "matched_protocol.json"
        queue.write(self.protocol, dict(matched.REQUIRED_PROTOCOL, claim_scope="development attribution"))
        self.original_hashes = queue._artifact_inventory(self.original)
        self.nearest_hashes = queue._artifact_inventory(self.nearest)
        self.source_hashes = queue._source_hashes(self.repo)
        self.fixture.output, self.fixture.commands = self.output, []
        self.fixture.failed_child = None
        self.fixture.mutation = None

    def enrich_environment(self, run, job):
        if job["stage"] == "retrieval":
            return
        payload = queue.read(run / "run_metadata.json")
        payload["versions"] = {"python": "fixture", "torch": "fixture", "numpy": "fixture"}
        provenance = {"implementation": "pinned_fixture", "dependency_versions": {"torch": "fixture"}}
        if queue.read(run / "config.json")["model"].get("pooling_neighbors") == "nearest32_radius":
            from src.abgatr_pooling import NearestRadiusPooling
            provenance.update(pooling_neighbors="nearest32_radius",
                              pooling_neighbor_policy=NearestRadiusPooling().provenance())
        payload["model_provenance"] = provenance
        queue.write(run / "run_metadata.json", payload)

    def run_matched(self, *, mesh=None, popen=None):
        mutation = self.fixture.mutation
        def enriched_mutation(run, job):
            self.enrich_environment(run, job)
            if mutation:
                mutation(run, job)
        self.fixture.mutation = enriched_mutation
        with ExitStack() as stack:
            stack.enter_context(patch.object(queue, "load_benchmark", side_effect=queue.read))
            stack.enter_context(patch.object(matched.subprocess, "Popen", side_effect=popen or self.fixture._child))
            stack.enter_context(patch.object(matched, "_terminate"))
            stack.enter_context(patch.object(matched, "_verify_runtime"))
            stack.enter_context(patch.object(matched, "_make_summary", return_value={
                "analysis_status": "complete", "test_evaluations": 0}))
            stack.enter_context(patch.object(matched, "_markdown", return_value="synthetic spatial fixture\n"))
            stack.enter_context(redirect_stderr(io.StringIO()))
            argv = ["--protocol", str(self.protocol), "--manifest", str(self.fixture.manifest_path),
                    "--scientific-repo", str(self.repo), "--reference-queue", str(self.original),
                    "--nearest-queue", str(self.nearest), "--output-root", str(self.output)]
            if mesh is not None:
                argv += ["--mesh-diagnostic", str(mesh)]
            code = matched.main(argv)
        return code, queue.read(self.output / "status.json")

    def test_exact_three_jobs_original_checkout_and_reference_preservation(self):
        self.fixture.timeout = True
        code, status = self.run_matched()
        self.assertEqual(code, 0)
        self.assertEqual(status["status"], "complete")
        self.assertEqual(len(self.fixture.commands), 3)
        self.assertEqual([j["seed"] for j in status["jobs"]], matched.SEEDS)
        self.assertEqual(sum(j["iters"] for j in status["jobs"]), 20250)
        for job, command in zip(status["jobs"], self.fixture.commands):
            self.assertEqual(job["lr"], 0.0003)
            self.assertEqual(command[2], str(self.repo / "scripts/run_generalization.py"))
            self.assertEqual(command[command.index("--config") + 1], str(self.repo / "configs/abgatr.yaml"))
            self.assertNotIn("--evaluate-test", command)
            self.assertFalse(any("checkpoint" in value or "resume" in value for value in command))
            cfg = queue.read(self.output / job["name"] / "config.json")
            self.assertEqual(cfg["train"]["field_norm"], "global")
            self.assertEqual(cfg["model"].get("pooling_neighbors", "upstream"), "upstream")
        self.assertEqual(queue._artifact_inventory(self.original), self.original_hashes)
        self.assertEqual(queue._artifact_inventory(self.nearest), self.nearest_hashes)
        self.assertEqual(queue._source_hashes(self.repo), self.source_hashes)
        self.assertEqual(status["summary_sha256"], queue.sha(self.output / "summary.json"))

    def test_failed_child_stops_without_retry_or_summary(self):
        self.fixture.failed_child = "confirm_seed2345_upstream_lr0.0003"
        code, status = self.run_matched()
        self.assertEqual(code, 1)
        self.assertEqual(len(self.fixture.commands), 1)
        self.assertEqual([j["status"] for j in status["jobs"]],
                         ["failed", "not_run_after_failure", "not_run_after_failure"])
        self.assertFalse((self.output / "summary.json").exists())

    def test_loaded_test_case_is_rejected(self):
        self.fixture.mutation = lambda run, job: queue.write(run / "loaded_samples.json", self.fixture.manifest["rows"])
        code, status = self.run_matched()
        self.assertEqual(code, 1)
        self.assertIn("held-out test", status["error"])

    def test_query_digest_must_match_both_historical_conditions(self):
        def mutate(run, job):
            for name in ("run_metadata.json", "result.json"):
                payload = queue.read(run / name)
                payload["sampling"]["sha256"] = "a" * 64
                queue.write(run / name, payload)
        self.fixture.mutation = mutate
        code, status = self.run_matched()
        self.assertEqual(code, 1)
        self.assertIn("three paired conditions", status["error"])

    def test_reference_checkpoint_mutation_during_training_halts(self):
        self.fixture.mutation = lambda run, job: (self.nearest / "confirm_seed2345_nearest/best.pt").write_bytes(b"changed")
        code, status = self.run_matched()
        self.assertEqual(code, 1)
        self.assertIn("reference artifact", status["error"])

    def test_new_child_environment_drift_is_rejected(self):
        def mutate(run, job):
            metadata = queue.read(run / "run_metadata.json")
            metadata["model_provenance"]["dependency_versions"]["torch"] = "changed"
            queue.write(run / "run_metadata.json", metadata)
        self.fixture.mutation = mutate
        code, status = self.run_matched()
        self.assertEqual(code, 1)
        self.assertIn("runtime versions or upstream model provenance", status["error"])

    def test_nearest_requires_exact_core_inventory(self):
        payload = queue.read(self.nearest / "status.json")
        payload["core_sha256"] = {}
        queue.write(self.nearest / "status.json", payload)
        with self.assertRaisesRegex(ValueError, "exact nonempty"):
            self.run_matched()
        self.assertEqual(self.fixture.commands, [])

    def test_previous_new_result_mutation_halts(self):
        def mutate(run, job):
            if job["seed"] == 3456:
                (self.output / "confirm_seed2345_upstream_lr0.0003/best.pt").write_bytes(b"changed")
        self.fixture.mutation = mutate
        code, status = self.run_matched()
        self.assertEqual(code, 1)
        self.assertIn("Previously completed", status["error"])

    def test_original_source_mutation_after_last_child_prevents_summary(self):
        def mutate(run, job):
            if job["seed"] == 4567:
                (self.repo / "src/train_gen.py").write_text("changed")
        self.fixture.mutation = mutate
        code, status = self.run_matched()
        self.assertEqual(code, 1)
        self.assertIn("original scientific checkout changed", status["error"])
        self.assertFalse((self.output / "summary.json").exists())

    def test_mesh_instability_is_recorded_without_gating_attribution(self):
        path = self.root / "mesh_diagnostic.json"
        diagnostic = {"status": "complete", "gate": {"status": "material_instability"}}
        queue.write(path, diagnostic)
        code, _ = self.run_matched(mesh=path)
        self.assertEqual(code, 0)
        context = queue.read(self.output / "mesh_context.json")
        self.assertFalse(context["training_gate"])
        self.assertEqual(context["reported_result"], diagnostic)

    def test_signal_marks_halt_and_restores_handler(self):
        before = signal.getsignal(signal.SIGTERM)
        def interrupted(command, **kwargs):
            child = self.fixture._child(command, **kwargs)
            def wait(timeout):
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            child.wait = wait
            return child
        code, status = self.run_matched(popen=interrupted)
        self.assertEqual(code, 1)
        self.assertIn("SIGTERM", status["error"])
        self.assertEqual(signal.getsignal(signal.SIGTERM), before)

    def test_existing_output_and_changed_reference_lr_are_rejected(self):
        self.output.mkdir()
        with self.assertRaisesRegex(ValueError, "new"):
            self.run_matched()
        self.output.rmdir()
        payload = queue.read(self.nearest / "status.json")
        payload["selected_learning_rate"]["lr"] = 0.0001
        queue.write(self.nearest / "status.json", payload)
        with self.assertRaisesRegex(ValueError, "historical LR"):
            self.run_matched()
        self.assertEqual(self.fixture.commands, [])


class MatchedLRAttributionTests(unittest.TestCase):
    def test_source_allowlist_rejects_training_algorithm_drift(self):
        original = {"src/train_gen.py": "old", "src/abgatr_adapter.py": "before"}
        nearest = dict(original, **{"src/abgatr_adapter.py": "after", "src/abgatr_pooling.py": "added"})
        matched._source_changes(original, nearest)
        with self.assertRaisesRegex(ValueError, "beyond"):
            matched._source_changes(original, dict(nearest, **{"src/train_gen.py": "changed"}))

    def test_runtime_version_guard_rejects_drift(self):
        environment = {"versions": {"python": "3.11.13", "torch": "2.5.1", "numpy": "1.24.4"},
                       "model_provenance": {"dependency_versions": {"xformers": "old"}}}
        versions = {"torch": "2.5.1", "numpy": "1.24.4", "xformers": "old"}
        with patch.object(matched.platform, "python_version", return_value="3.11.13"), \
                patch.object(matched.package_metadata, "version", side_effect=versions.__getitem__):
            matched._verify_runtime(environment)
            versions["xformers"] = "new"
            with self.assertRaisesRegex(ValueError, "optional dependency"):
                matched._verify_runtime(environment)

    def test_protocol_fixes_budget_seeds_and_does_not_gate_on_mesh(self):
        protocol = dict(matched.REQUIRED_PROTOCOL, claim_scope="attribution")
        matched._validate_protocol(protocol)
        for name, value in (("confirmation_seeds", [1234, 3456, 4567]), ("learning_rate", 0.0001),
                            ("iters", 9000), ("field_norm", "persample"),
                            ("mesh_diagnostic_is_training_gate", True), ("test_evaluations", 1)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                matched._validate_protocol(dict(protocol, **{name: value}))

    def test_configuration_guard_keeps_seed_budget_and_normalization_fixed(self):
        base = {"seed": 2345, "model": {"kind": "abgatr"},
                "train": {"lr": .0001, "field_norm": "global", "iters": 6750},
                "benchmark": {"manifest_path": "old", "manifest_sha256": "fixed"}}
        candidate = copy.deepcopy(base)
        candidate["train"]["lr"] = .0003
        matched._same_science(candidate, base)
        nearest = copy.deepcopy(candidate)
        nearest["model"]["pooling_neighbors"] = "nearest32_radius"
        matched._same_science(candidate, nearest, nearest=True)
        for name, value in (("field_norm", "persample"), ("iters", 9000)):
            changed = copy.deepcopy(candidate)
            changed["train"][name] = value
            with self.assertRaises(ValueError):
                matched._same_science(changed, base)
        changed = dict(candidate, seed=3456)
        with self.assertRaises(ValueError):
            matched._same_science(changed, base)

    def test_recipe_gain_decomposes_into_lr_and_support_gains(self):
        records = [{"arm": arm, "seed": seed, "selected_parent_macro": value,
                    "last_parent_macro": value + .02}
                   for seed in matched.SEEDS
                   for arm, value in ((matched.ORIGINAL, .61), (matched.MATCHED, .58), (matched.NEAREST, .52))]
        result = matched._attribution(records)
        for values in result["means"].values():
            self.assertAlmostEqual(values["previous_recipe_gain"], .09)
            self.assertAlmostEqual(values["upstream_lr_gain"], .03)
            self.assertAlmostEqual(values["support_gain_at_lr0.0003"], .06)
            self.assertAlmostEqual(values["additive_residual"], 0)
        with self.assertRaises(ValueError):
            matched._attribution(records[:-1])

    def test_summary_reports_all_paired_scores_and_compact_instability_context(self):
        jobs = [{"name": str(seed), "seed": seed, "status": "complete"} for seed in matched.SEEDS]
        references = {arm: {"root": "/fixture", "jobs": {str(j["seed"]): j for j in jobs},
                            "results": {str(j["seed"]): {} for j in jobs}}
                      for arm in (matched.ORIGINAL, matched.NEAREST)}
        def record(run, job, result, manifest, arm):
            value = {matched.ORIGINAL: .61, matched.MATCHED: .58, matched.NEAREST: .52}[arm]
            parents = {str(parent): value for parent in range(6)}
            return {"name": job["name"], "arm": arm, "seed": job["seed"],
                    "selected_parent_macro": value, "last_parent_macro": value,
                    "selected_geometry_mean": value, "last_geometry_mean": value,
                    "selected_parent_errors": parents, "last_parent_errors": parents,
                    "initial_parent_macro": 1., "last_train_parent_macro": .2,
                    "last_train_geometry_mean": .2, "wall_s": 5., "geometry_cache_preparation_s": .1,
                    "selected_initialization": False, "final_improved_over_initialization": True,
                    "last_below_zero_baseline": True,
                    "spatial": {"parent_macro": {"fast_speed_ratio": .6, "direction_deg": 30.}}}
        raw = {"status": "complete", "gate": {"status": "material_instability",
               "material_natural_trials": [{"case": "large_payload"}] * 50},
               "cases": [{"trials": [{"natural": {"relative_prediction_disagreement": .2},
                                      "remapped_control": {"relative_prediction_disagreement": 1e-7}}]}]}
        context = {"path": "/mesh.json", "sha256": "abc", "training_gate": False, "reported_result": raw}
        with patch.object(matched, "_record", side_effect=record), patch.object(queue, "read", return_value={}):
            summary = matched._make_summary(Path("/out"), {"jobs": jobs}, {}, references, context)
        self.assertEqual(len(summary["records"]), 9)
        self.assertEqual(summary["new_optimizer_updates"], 20250)
        self.assertEqual(summary["new_child_wall_s"], 15.)
        self.assertEqual(summary["historical_reference_wall_s"], 30.)
        self.assertAlmostEqual(summary["paired"]["support_at_matched_lr"]["selected_delta"]["mean"], -.06)
        self.assertAlmostEqual(summary["confirmation"][matched.NEAREST]["selected_spatial_parent_macro"]["direction_deg"]["mean"], 30.)
        rendered = matched._markdown(summary)
        self.assertIn("material_instability", rendered)
        self.assertIn("maximum_natural_relative_prediction_disagreement", rendered)
        self.assertNotIn("large_payload", rendered)


if __name__ == "__main__":
    unittest.main()
