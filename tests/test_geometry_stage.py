"""Frozen six-run phase ordering, failure boundaries and isolated target scaling."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch


PATH = Path(__file__).resolve().parents[1] / "benchmarks/parent_followup_20261008/run_geometry_stage.py"
SPEC = importlib.util.spec_from_file_location("geometry_stage", PATH)
stage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(stage)


def config(seed, phase="global", geometry=False):
    value = {"device": "cuda", "seed": seed, "model": {"kind": "abgatr", "pooling_neighbors": "nearest32_radius"},
             "train": {"lr": stage.LR, "field_norm": phase, "targets": "velocity"},
             "benchmark": {"manifest_path": "/historical/manifest.json", "manifest_sha256": "bound"}}
    if geometry:
        value["model"]["eval_anchor_policy"] = "geometry_fps"
    return value


class ScientificContractTests(unittest.TestCase):
    def test_exact_six_jobs_no_screening_fixed_seeds_and_lr(self):
        jobs = stage._jobs(Path("/frozen/manifest.json"))
        self.assertEqual(len(jobs), 6)
        self.assertEqual([job["phase"] for job in jobs], ["global"] * 3 + ["persample"] * 3)
        self.assertEqual([job["seed"] for job in jobs], stage.SEEDS * 2)
        for job in jobs:
            command = stage._command(Path("/new"), job, Path("/new/config.yaml"))
            self.assertNotIn("--evaluate-test", command)
            self.assertNotIn("--resume", command)
            self.assertEqual(command[command.index("--field-norm") + 1], job["phase"])
            self.assertEqual(command[command.index("--lr") + 1], "0.0003")
            self.assertEqual(command[command.index("--iters") + 1], "6750")
            self.assertEqual(command[command.index("--n-sensors") + 1], "4096")

    def test_only_eval_policy_and_declared_scale_change(self):
        baseline = config(2345)
        for phase in stage.PHASES:
            candidate = config(2345, phase, True)
            stage._same_science(candidate, baseline, phase)
            for key, value in (("lr", .001), ("targets", "all")):
                bad = copy.deepcopy(candidate)
                bad["train"][key] = value
                with self.assertRaises(ValueError):
                    stage._same_science(bad, baseline, phase)
            bad = copy.deepcopy(candidate)
            bad["seed"] = 3456
            with self.assertRaises(ValueError):
                stage._same_science(bad, baseline, phase)

    def test_frozen_protocol_rejects_shorter_budgets_or_result_gated_phase(self):
        protocol = dict(stage.REQUIRED, claim_scope="fixture")
        stage._validate_protocol(protocol)
        for key, value in (("iters", 100), ("auto_persample_after_verified_global_summary", False),
                           ("learning_rate", .0001), ("retry", True), ("stages", ["global"])):
            with self.assertRaises(ValueError):
                stage._validate_protocol(dict(protocol, **{key: value}))

    def test_source_changes_cannot_touch_training_normalization_or_pooling(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = root / "configs/abgatr_geometry_fps.yaml"
            old = {"src/train_gen.py": "same", "src/dataset.py": "same", "src/abgatr_pooling.py": "same",
                   "src/abgatr_adapter.py": "old", "src/models.py": "old"}
            new = dict(old, **{"src/abgatr_anchors.py": "new", "src/abgatr_adapter.py": "new",
                              "src/models.py": "new", "configs/abgatr_geometry_fps.yaml": "new"})
            with patch.object(stage, "ROOT", root):
                stage._source_changes(old, new, cfg)
                for name in ("src/train_gen.py", "src/dataset.py", "src/abgatr_pooling.py"):
                    with self.assertRaises(ValueError):
                        stage._source_changes(old, dict(new, **{name: "changed"}), cfg)

    def test_resolved_persample_preflight_does_not_revert_to_cli_global_default(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg_path, manifest_path, output = root / "cfg.json", root / "manifest.json", root / "result"
            cfg_path.write_text(json.dumps(config(1234, "persample", True)))
            manifest_path.write_text("{}")
            seen = []
            def check(cfg, manifest):
                seen.append(copy.deepcopy(cfg))
                return {"kind": "aneumo_parent_cohort_preflight", "preflight_passed": True}
            with patch.object(stage.queue, "load_benchmark", return_value={"rows": []}), \
                    patch.object(stage.queue, "_validate_manifest"), \
                    patch.object(stage.queue, "_source_hashes", return_value={}), \
                    patch("scripts.run_parent_fit_gate.preflight", side_effect=check):
                self.assertEqual(stage._preflight_main(["--preflight-config", str(cfg_path), "--manifest", str(manifest_path),
                                                       "--output-dir", str(output)]), 0)
            self.assertEqual(seen[0]["train"]["field_norm"], "persample")
            self.assertEqual(stage.queue.read(output / "result.json")["field_norm"], "persample")
            self.assertEqual(stage.queue.read(output / "config.json"), seen[0])

    def test_resolved_preflight_config_mutation_rejects_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg_path, manifest_path, output = root / "cfg.json", root / "manifest.json", root / "result"
            cfg_path.write_text(json.dumps(config(1234, "persample", True)))
            manifest_path.write_text("{}")
            def change(cfg, manifest):
                cfg_path.write_text("{}")
                return {"preflight_passed": True}
            with patch.object(stage.queue, "load_benchmark", return_value={"rows": []}), \
                    patch.object(stage.queue, "_validate_manifest"), \
                    patch.object(stage.queue, "_source_hashes", return_value={}), \
                    patch("scripts.run_parent_fit_gate.preflight", side_effect=change), \
                    self.assertRaisesRegex(RuntimeError, "changed"):
                stage._preflight_main(["--preflight-config", str(cfg_path), "--manifest", str(manifest_path),
                                      "--output-dir", str(output)])
            self.assertFalse((output / "completion.json").exists())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output, self.reference_root = self.root / "output", self.root / "reference"
        self.reference_root.mkdir()
        self.put(self.reference_root / "status.json", {"complete": True})
        self.paths = {key: self.root / (key + ".json") for key in ("protocol", "manifest", "config", "diagnostic-proof", "coverage-proof")}
        for key, path in self.paths.items():
            self.put(path, dict(stage.REQUIRED, claim_scope="fixture") if key == "protocol" else {})
        self.manifest = {"dataset_root": str(self.root / "data"), "rows": []}
        self.environment = {"versions": {}, "model_provenance": {}}
        self.reference = {"root": str(self.reference_root), "repo_root": str(self.root / "oldrepo"),
            "source_sha256": {}, "configs": {str(seed): config(seed) for seed in stage.SEEDS},
            "sampling_by_seed": {str(seed): f"digest{seed}" for seed in stage.SEEDS},
            "environments": {str(seed): self.environment for seed in stage.SEEDS},
            "artifact_sha256": {str(self.reference_root / "status.json"): stage.queue.sha(self.reference_root / "status.json")}}
        self.commands = []

    def put(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def resolved(self, command, manifest):
        return config(int(command[command.index("--seed") + 1]), command[command.index("--field-norm") + 1], True)

    def child_result(self, run, job, cfg, manifest, frozen):
        return stage.queue.read(run / "result.json"), f"digest{job['seed']}"

    def summary(self, output, phase, jobs, manifest, reference, global_summary):
        self.assertTrue(all(job["status"] == "complete" for job in jobs if job["phase"] == phase))
        if phase == "persample":
            self.assertEqual(global_summary["phase"], "global")
        # Deliberately poor global performance must not prevent the declared next phase.
        return {"analysis_status": "complete", "phase": phase, "selected_error": 2.0,
                "records": [{"seed": seed} for seed in stage.SEEDS]}

    def popen(self, command, **kwargs):
        self.commands.append(command)
        self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(kwargs["cwd"], self.root)
        if "--preflight-config" in command:
            cfg_path = Path(command[command.index("--preflight-config") + 1])
            cfg = stage.queue.read(cfg_path)
            directory = Path(command[command.index("--output-dir") + 1])
            phase = cfg["train"]["field_norm"]
            if phase == "persample":
                summary = stage.queue.read(self.output / "summary_global.json")
                status = stage.queue.read(self.output / "status.json")
                self.assertEqual(summary["analysis_status"], "complete")
                self.assertEqual(status["phase_summaries"]["global"]["sha256"], stage.queue.sha(self.output / "summary_global.json"))
            self.put(directory / "config.json", cfg)
            self.put(directory / "result.json", {"kind": "aneumo_parent_cohort_preflight", "preflight_passed": True,
                "field_norm": phase, "config_sha256": stage.queue.sha(cfg_path), "source_sha256": {},
                "manifest_sha256": stage.queue.sha(self.paths["manifest"]), "test_arrays_loaded": 0,
                "validation_evaluations": 0, "test_evaluations": 0, "optimizer_state_discarded": True,
                "device": "cuda", "supervised_interior_nodes": 4096,
                "checked_forward": [{"partition": "train"}, {"partition": "val"}], "loss": .5,
                "artifact_sha256": {str(path): stage.queue.sha(path) for path in
                    (cfg_path, self.paths["manifest"], Path(stage.__file__).resolve())}})
            self.put(directory / "completion.json", {"status": "complete", "passed": True,
                "result_sha256": stage.queue.sha(directory / "result.json")})
        else:
            directory = Path(command[command.index("--run-dir") + 1])
            self.put(directory / "config.json", self.resolved(command, self.manifest))
            self.put(directory / "result.json", {"selection_score": .6, "iter": 4950})
        child = Mock(pid=12000 + len(self.commands))
        child.wait.return_value = 0
        return child

    def run_stage(self, *, popen=None, result=None, summary=None, cleanup=None):
        with ExitStack() as stack:
            for obj, name, value in ((stage, "ROOT", self.root),):
                stack.enter_context(patch.object(obj, name, value))
            stack.enter_context(patch.object(stage.queue, "load_benchmark", return_value=self.manifest))
            stack.enter_context(patch.object(stage.queue, "_validate_manifest"))
            stack.enter_context(patch.object(stage.queue, "_source_hashes", return_value={}))
            stack.enter_context(patch.object(stage.queue, "_resolved_config", side_effect=self.resolved))
            stack.enter_context(patch.object(stage.queue, "_check_result", side_effect=result or self.child_result))
            stack.enter_context(patch.object(stage.queue, "sha", wraps=stage.queue.sha))
            stack.enter_context(patch.object(stage.historical, "_reference", return_value=self.reference))
            stack.enter_context(patch.object(stage.historical, "_verify_runtime"))
            stack.enter_context(patch.object(stage, "_source_changes", return_value={}))
            stack.enter_context(patch.object(stage, "_coverage_proof", return_value={}))
            stack.enter_context(patch.object(stage, "_diagnostic_proof", return_value={}))
            stack.enter_context(patch.object(stage, "_environment", return_value=self.environment))
            stack.enter_context(patch.object(stage, "_summary", side_effect=summary or self.summary))
            stack.enter_context(patch.object(stage, "_markdown", return_value="summary\n"))
            stack.enter_context(patch.object(stage.subprocess, "Popen", side_effect=popen or self.popen))
            stack.enter_context(patch.object(stage.historical, "_terminate", cleanup or Mock()))
            # Imported source identity guards are genuine; supply their exact current hashes.
            sources = {"scripts/run_parent_queue.py": stage.queue.sha(stage.queue.__file__),
                       "scripts/analyze_parent_queue.py": stage.queue.sha(stage.analysis.__file__)}
            # Source reads need the same fixture inventory for current and historical directories.
            stage.queue._source_hashes.return_value = sources
            self.reference["source_sha256"] = sources
            old_popen = popen or self.popen
            def with_sources(command, **kwargs):
                child = old_popen(command, **kwargs)
                if "--preflight-config" in command:
                    directory = Path(command[command.index("--output-dir") + 1])
                    if (directory / "result.json").exists():
                        payload = stage.queue.read(directory / "result.json")
                        payload["source_sha256"] = sources
                        self.put(directory / "result.json", payload)
                        self.put(directory / "completion.json", {"status": "complete", "passed": True,
                            "result_sha256": stage.queue.sha(directory / "result.json")})
                return child
            stage.subprocess.Popen.side_effect = with_sources
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            argv = ["--output-root", str(self.output), "--reference-queue", str(self.reference_root)]
            for key, path in self.paths.items():
                argv += ["--" + key, str(path)]
            return stage.main(argv)

    def test_all_phases_fresh_paired_and_summary_precedes_normalization(self):
        self.assertEqual(self.run_stage(), 0)
        self.assertEqual(len(self.commands), 8)  # Two discarded preflights, six new training runs.
        status = stage.queue.read(self.output / "status.json")
        self.assertEqual(status["status"], "complete")
        self.assertEqual(status["new_optimizer_updates_planned"], 40500)
        self.assertEqual(len(status["jobs"]), 6)
        self.assertEqual(set(status["phase_summaries"]), {"global", "persample"})
        self.assertTrue(all(job["status"] == "complete" for job in status["jobs"]))
        self.assertFalse(any("--evaluate-test" in command or "--resume" in command for command in self.commands))

    def test_nonzero_exit_stops_without_retry(self):
        child = Mock(pid=12111)
        child.wait.return_value = 7
        popen, cleanup = Mock(return_value=child), Mock()
        self.assertEqual(self.run_stage(popen=popen, cleanup=cleanup), 1)
        popen.assert_called_once()
        cleanup.assert_called_once_with(child)

    def test_bad_query_digest_halts_after_first_training_run(self):
        def bad(*args):
            return {"selection_score": .6, "iter": 4950}, "different-draws"
        self.assertEqual(self.run_stage(result=bad), 1)
        self.assertEqual(len(self.commands), 2)

    def test_summary_failure_blocks_normalization_before_its_preflight(self):
        self.assertEqual(self.run_stage(summary=Mock(side_effect=ValueError("incomplete global analysis"))), 1)
        self.assertEqual(len(self.commands), 4)
        self.assertFalse((self.output / "preflight_persample").exists())

    def test_global_summary_mutation_during_persample_preflight_halts(self):
        def mutate(command, **kwargs):
            child = self.popen(command, **kwargs)
            if len(self.commands) == 5:
                self.put(self.output / "summary_global.json", {"tampered": True})
            return child
        self.assertEqual(self.run_stage(popen=mutate), 1)
        self.assertEqual(len(self.commands), 5)

    def test_completed_global_child_mutation_halts_next_phase(self):
        def mutate(command, **kwargs):
            child = self.popen(command, **kwargs)
            if len(self.commands) == 5:
                self.put(self.output / "global_seed2345_geometry_fps/result.json", {"tampered": True})
            return child
        self.assertEqual(self.run_stage(popen=mutate), 1)
        self.assertEqual(len(self.commands), 5)

    def test_heartbeat_uses_fifteen_seconds(self):
        def timed(command, **kwargs):
            child = self.popen(command, **kwargs)
            if len(self.commands) == 1:
                child.wait.side_effect = [subprocess.TimeoutExpired(command, 15), 0]
                self.first_child = child
            return child
        self.assertEqual(self.run_stage(popen=timed), 0)
        self.assertTrue(all(call.kwargs == {"timeout": 15} for call in self.first_child.wait.call_args_list))

    def test_signal_halts_and_restores_handlers(self):
        original = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        child, cleanup = Mock(pid=12111), Mock()
        child.wait.side_effect = lambda timeout: signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)
        self.assertEqual(self.run_stage(popen=Mock(return_value=child), cleanup=cleanup), 1)
        cleanup.assert_called_once_with(child)
        self.assertEqual({sig: signal.getsignal(sig) for sig in original}, original)

    def test_existing_output_rejected_before_any_child(self):
        self.output.mkdir()
        popen = Mock()
        with self.assertRaises(ValueError):
            self.run_stage(popen=popen)
        popen.assert_not_called()


class CoverageProofTests(unittest.TestCase):
    def setUp(self):
        from src.abgatr_anchors import geometry_fps_provenance
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.reference = self.root / "confirm_seed2345_nearest"
        self.reference.mkdir()
        (self.reference / "best.pt").write_bytes(b"frozen checkpoint")
        self.manifest_path = self.root / "manifest.json"
        self.manifest = {"rows": [{"case_id": "1", "parent_id": "10", "partition": "train", "sha256": "a" * 64},
                                  {"case_id": "2", "parent_id": "20", "partition": "val", "sha256": "b" * 64},
                                  {"case_id": "3", "parent_id": "30", "partition": "test", "sha256": "c" * 64}]}
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.path = self.root / "coverage.json"
        self.sources = {"src/abgatr_anchors.py": "source"}
        self.proof = {"schema_version": 1, "kind": "abgatr_geometry_anchor_coverage", "status": "complete",
            "passed": True, "source_sha256": self.sources, "selector": geometry_fps_provenance(),
            "manifest_sha256": stage.queue.sha(self.manifest_path),
            "checkpoint_sha256": stage.queue.sha(self.reference / "best.pt"),
            "test_evaluations": 0, "test_fields_loaded": 0, "model_forwards": 0, "optimizer_updates": 0,
            "artifact_sha256": {str(path): stage.queue.sha(path) for path in (self.reference / "best.pt", self.manifest_path)},
            "case_records": [{"case_id": row["case_id"], "parent_id": row["parent_id"], "partition": row["partition"],
                "source_sha256": row["sha256"], "inlet_speed_mps": .3, "passed": True,
                "regions": {region: {"points": 30000, "anchors": 256, "ordered_indices_sha256": "d" * 64}
                            for region in ("surface", "volume")}} for row in self.manifest["rows"][:2]]}

    def check(self):
        self.path.write_text(json.dumps(self.proof))
        return stage._coverage_proof(self.path, self.manifest_path, self.manifest, self.sources,
            reference_run=self.reference, model_cfg={"surface_anchors": 256, "volume_anchors": 256})

    def test_accepts_complete_bound_selector_and_inlet_coverage(self):
        accepted = self.check()
        self.assertIn(str(self.reference / "best.pt"), accepted)
        self.assertIn(str(self.path), accepted)

    def test_rejects_missing_regions_counts_or_index_fingerprint(self):
        original = copy.deepcopy(self.proof)
        for mutation in ("regions", "volume", "points", "anchors", "hash"):
            self.proof = copy.deepcopy(original)
            record = self.proof["case_records"][0]
            if mutation == "regions":
                record.pop("regions")
            elif mutation == "volume":
                record["regions"].pop("volume")
            elif mutation == "points":
                record["regions"]["volume"]["points"] = 0
            elif mutation == "anchors":
                record["regions"]["volume"]["anchors"] = 255
            else:
                record["regions"]["volume"]["ordered_indices_sha256"] = "not-a-hash"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.check()

    def test_rejects_selector_checkpoint_counters_and_nonpositive_speed(self):
        original = copy.deepcopy(self.proof)
        for key, value in (("selector", {}), ("checkpoint_sha256", "changed"), ("model_forwards", 1),
                           ("test_fields_loaded", 1), ("optimizer_updates", 1)):
            self.proof = dict(original, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check()
        for speed in (0, -1, float("nan"), float("inf")):
            self.proof = copy.deepcopy(original)
            self.proof["case_records"][0]["inlet_speed_mps"] = speed
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                self.check()

    def test_rejects_omitted_duplicate_or_test_case_coverage(self):
        original = copy.deepcopy(self.proof)
        for mutation in ("missing", "duplicate", "test"):
            self.proof = copy.deepcopy(original)
            if mutation == "missing":
                self.proof["case_records"].pop()
            elif mutation == "duplicate":
                self.proof["case_records"][1] = self.proof["case_records"][0]
            else:
                self.proof["case_records"][1]["case_id"] = "3"
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.check()


if __name__ == "__main__":
    unittest.main()
