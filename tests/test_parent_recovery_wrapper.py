"""Protect the fixed scientific recipe and byte-preserving recovery boundary."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.parent_recovery_20261012 import run_recovery as recovery


def planned_jobs():
    jobs = [{"name": f"fold{fold}_baseline", "stage": "baseline", "arm": "abgatr",
             "fold": fold, "seed": 1234, "lr": .0003, "iters": 6750,
             "manifest": f"/frozen/fold{fold}.json", "status": "queued"}
            for fold in range(4)]
    for fold in range(4):
        for draw in range(1, 4):
            for arm in ("wide", "narrow"):
                jobs.append({"name": f"fold{fold}_rep{draw}_{arm}", "stage": "diversity",
                    "arm": "abgatr", "fold": fold, "subset_replicate": draw,
                    "subset_kind": arm, "seed": 1234, "lr": .0003, "iters": 2250,
                    "manifest": f"/frozen/fold{fold}_rep{draw}_{arm}.json", "status": "queued"})
    return jobs


def halted_status(jobs):
    prior = copy.deepcopy(jobs)
    for index, job in enumerate(prior):
        job["status"] = "complete" if index < 2 else "failed" if index == 2 else "not_run_after_failure"
        if index < 3:
            job["started_at"] = "2026-10-10T20:00:00+00:00"
        if index < 2:
            job.update(finished_at="2026-10-10T21:00:00+00:00", final_parent_macro=.6)
    return {"status": "halted", "completed_jobs": 2, "test_evaluations": 0, "jobs": prior}


class PriorStateTests(unittest.TestCase):
    def test_exact_prefix_accepts_timing_metadata_and_preserves_new_budget(self):
        jobs = planned_jobs()
        recovery.validate_prior_status(halted_status(jobs), jobs)
        self.assertEqual(sum(j["iters"] for j in jobs if j["name"] not in recovery.IMPORTED), 67500)
        self.assertEqual(sum(j["iters"] for j in jobs), 81000)

    def test_incomplete_import_failed_fold_import_and_later_execution_rejected(self):
        jobs = planned_jobs()
        for index, state in ((0, "failed"), (1, "running"), (2, "complete"), (3, "complete"), (4, "running")):
            with self.subTest(index=index, state=state):
                status = halted_status(jobs)
                status["jobs"][index]["status"] = state
                with self.assertRaisesRegex(ValueError, "prior job state"):
                    recovery.validate_prior_status(status, jobs)

    def test_source_recipe_mutations_cannot_hide_behind_recovery(self):
        jobs = planned_jobs()
        for key, value in (("seed", 2345), ("lr", .001), ("iters", 7000),
                           ("manifest", "/different/cohort.json"), ("arm", "deeponet")):
            with self.subTest(key=key):
                status = halted_status(jobs)
                status["jobs"][2][key] = value
                with self.assertRaisesRegex(ValueError, "scientific job specification"):
                    recovery.validate_prior_status(status, jobs)

    def test_reordered_jobs_changed_budget_and_test_access_rejected(self):
        jobs = planned_jobs()
        reordered = halted_status(jobs)
        reordered["jobs"][0], reordered["jobs"][1] = reordered["jobs"][1], reordered["jobs"][0]
        with self.assertRaisesRegex(ValueError, "job identities"):
            recovery.validate_prior_status(reordered, jobs)
        changed = copy.deepcopy(jobs)
        changed[2]["iters"] += 1
        with self.assertRaisesRegex(ValueError, "67,500"):
            recovery.validate_prior_status(halted_status(changed), changed)
        for key, value in (("test_evaluations", 1), ("completed_jobs", 3), ("status", "running")):
            status = halted_status(jobs)
            status[key] = value
            with self.assertRaises(ValueError):
                recovery.validate_prior_status(status, jobs)


class CommandTests(unittest.TestCase):
    def setUp(self):
        self.old = ["python", "-u", "scripts/run_generalization.py", "--seed", "1234",
                    "--lr", "0.0003", "--iters", "6750", "--n-sensors", "4096",
                    "--run-dir", "/original/fold2_baseline"]
        self.directory = Path("/new/fold2_baseline")
        self.new = self.old[:-1] + [str(self.directory)]

    def test_output_directory_is_the_only_permitted_command_difference(self):
        recovery.validate_command(self.old, self.new, self.directory)
        for flag, value in (("--seed", "2345"), ("--iters", "500"),
                            ("--lr", "0.001"), ("--n-sensors", "2048")):
            command = list(self.new)
            command[command.index(flag) + 1] = value
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                recovery.validate_command(self.old, command, self.directory)

    def test_test_resume_and_ambiguous_output_flags_rejected(self):
        for extra in (["--evaluate-test"], ["--resume", "/probe/last.pt"], ["--run-dir", "/other"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                recovery.validate_command(self.old, self.new + extra, self.directory)
        with self.assertRaises(ValueError):
            recovery.validate_command(self.old + ["--run-dir", "/other"], self.new, self.directory)


class OriginalFailureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for name in ("fold2_baseline", "configs", "logs"):
            (self.root / name).mkdir()
        self.cfg = {"train": {"log_every": 100}}
        for name in ("fold2_baseline/config.json", "configs/fold2_baseline.json"):
            (self.root / name).write_text(json.dumps(self.cfg))
        (self.root / "fold2_baseline/progress.jsonl").write_text("")
        (self.root / "fold2_baseline/log.csv").write_text("iter,val_vel\n0,0.99\n")
        self.trace = ('Traceback (most recent call last):\n'
                      '  File "/frozen/src/train_gen.py", line 552, in train_generalization\n'
                      '    loss.backward()\n'
                      'torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.90 GiB.\n')
        (self.root / "logs/training_fold2_baseline.log").write_text(self.trace)
        self.status = {"active_job": "fold2_baseline", "phase": "training",
            "error": "RuntimeError: training fold2_baseline exited 1; no automatic retry"}

    def test_matching_failure_establishes_bound_not_an_invented_exact_count(self):
        proof = recovery.validate_original_failure(self.root, self.status)
        self.assertEqual(proof["completed_optimizer_updates"], {"known": False, "minimum": 0, "maximum": 99})

    def test_other_phase_or_exit_cannot_inherit_early_backward_classification(self):
        for key, value in (("phase", "preflight"), ("phase", "diagnostics"),
                           ("active_job", "fold3_baseline"), ("error", "CUDA out of memory")):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, "training exit"):
                recovery.validate_original_failure(self.root, dict(self.status, **{key: value}))

    def test_nonempty_progress_or_later_evaluation_invalidates_update_bound(self):
        progress = self.root / "fold2_baseline/progress.jsonl"
        progress.write_text('{"iter":100}\n')
        with self.assertRaisesRegex(ValueError, "progress records"):
            recovery.validate_original_failure(self.root, self.status)
        progress.write_text("")
        (self.root / "fold2_baseline/log.csv").write_text("iter,val_vel\n0,0.99\n450,0.7\n")
        with self.assertRaisesRegex(ValueError, "iteration0"):
            recovery.validate_original_failure(self.root, self.status)

    def test_changed_logging_schedule_or_unrelated_exception_rejected(self):
        (self.root / "fold2_baseline/config.json").write_text('{"train":{"log_every":1000}}')
        with self.assertRaisesRegex(ValueError, "progress interval"):
            recovery.validate_original_failure(self.root, self.status)
        (self.root / "fold2_baseline/config.json").write_text(json.dumps(self.cfg))
        for trace in (self.trace.replace("loss.backward()", "prediction = model(batch)"),
                      self.trace.replace("torch.OutOfMemoryError", "RuntimeError"),
                      self.trace + 'RuntimeError: later failure\n'):
            (self.root / "logs/training_fold2_baseline.log").write_text(trace)
            with self.subTest(trace=trace), self.assertRaisesRegex(ValueError, "CUDA OOM"):
                recovery.validate_original_failure(self.root, self.status)


class EvidenceBoundaryTests(unittest.TestCase):
    def test_sibling_roots_allowed_without_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, probes, data, output = [root / name for name in ("original", "probes", "data", "output")]
            for path in (original, probes, data):
                path.mkdir()
            recovery.validate_output(output, original, probes, {"m": {"dataset_root": str(data)}})
            self.assertFalse(output.exists())

    def test_existing_nested_equal_and_ancestor_roots_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, probes, data, output = [root / name for name in ("original", "probes", "data", "output")]
            for path in (original, probes, data):
                path.mkdir()
            candidates = [(original, original, probes), (original / "new", original, probes),
                          (probes / "new", original, probes), (root, original, probes),
                          (output, original, original / "probe"), (output, probes / "old", probes),
                          (output, original, original), (data / "new", original, probes)]
            for out, old, probe in candidates:
                with self.subTest(out=out, old=old, probe=probe), self.assertRaises(ValueError):
                    recovery.validate_output(out, old, probe, {"m": {"dataset_root": str(data)}})

    def test_symlink_alias_cannot_bypass_output_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original, probes = root / "original", root / "probes"
            original.mkdir()
            probes.mkdir()
            alias = root / "alias"
            alias.symlink_to(original, target_is_directory=True)
            with self.assertRaises(ValueError):
                recovery.validate_output(alias / "new", original, probes, {})

    def test_file_mutation_and_missing_frozen_evidence_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "amendment.json"
            path.write_text('{"source":"original"}')
            expected = {str(path): recovery.queue.sha(path)}
            recovery.require_hashes(expected)
            path.write_text('{"source":"replacement"}')
            with self.assertRaisesRegex(RuntimeError, "Frozen file changed"):
                recovery.require_hashes(expected)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                recovery.require_hashes(expected)


if __name__ == "__main__":
    unittest.main()
