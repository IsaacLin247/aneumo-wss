"""Recovery backups tested through a fake subprocess/rsync file transport."""

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


PATH = Path(__file__).resolve().parents[1] / "benchmarks/parent_recovery_20261012/backup_recovery.py"
SPEC = importlib.util.spec_from_file_location("recovery_backup", PATH)
backup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(backup)


class FakeTransport:
    def __init__(self, remote):
        self.remote, self.commands, self.failures = remote, [], 0

    def __call__(self, command, **kwargs):
        self.commands.append((command, kwargs))
        if self.failures:
            self.failures -= 1
            raise subprocess.CalledProcessError(255, command, stderr="SSH connection refused")
        source = command[-2].split(":", 1)[1]
        self_relative = source.removeprefix("/workspace/queue/").rstrip("/")
        origin = self.remote / self_relative
        target = Path(command[-1])
        if not origin.is_dir():
            raise subprocess.CalledProcessError(23, command, stderr="No such file or directory")
        entries = list(origin.iterdir())
        if "--exclude=*" in command:
            entries = [entry for entry in entries if entry.name in ("logs", "configs")
                       or entry.is_file() and entry.suffix in (".json", ".md")]
        for entry in entries:
            destination = target / entry.name
            if entry.is_symlink():
                destination.symlink_to(entry.readlink())
            elif entry.is_dir():
                shutil.copytree(entry, destination, dirs_exist_ok=True, symlinks=True)
            else:
                shutil.copy2(entry, destination)
        return subprocess.CompletedProcess(command, 0, "", "")


class RecoveryBackupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.remote = self.root / "remote"
        self.remote.mkdir()
        self.output = self.root / "backup"
        self.transport = FakeTransport(self.remote)
        self.sleeps, self.elapsed = [], 0
        self.status = {"status": "running", "completed_jobs": 0, "active_job": "fold0_baseline",
            "jobs": [{"name": name, "status": "queued"} for name in sorted(backup.JOB_NAMES)]}
        self.inventories = {}
        self.save_remote()

    def save_remote(self):
        (self.remote / "status.json").write_text(json.dumps(self.status))
        (self.remote / "completed_artifact_hashes.json").write_text(json.dumps(self.inventories))

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.elapsed += seconds

    def watcher(self, **kwargs):
        return backup.BackupWatcher(host="root@example.org", port=1234, identity="~/.ssh/id_ed25519",
            remote_root="/workspace/queue", output=self.output, runner=self.transport,
            sleep=self.sleep, clock=lambda: self.elapsed, **kwargs)

    def complete(self, name):
        for relative in (name, "preflights/" + name, "diagnostics/" + name):
            target = self.remote / relative
            target.mkdir(parents=True)
            files = backup.REQUIRED_RUN_FILES if relative == name else {"result.json"}
            for file in files:
                (target / file).write_bytes((name + ":" + relative + ":" + file).encode())
            self.inventories[relative] = backup.tree_inventory(target)
        next(job for job in self.status["jobs"] if job["name"] == name)["status"] = "complete"
        self.status["completed_jobs"] += 1
        self.save_remote()

    def events(self):
        return [json.loads(line) for line in (self.output / "backup_events.jsonl").read_text().splitlines()]

    def test_once_copies_actual_weights_and_exact_inventories_without_poll_sleep(self):
        self.complete("fold0_baseline")
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "snapshot")
        self.assertEqual(report["verified_completed_count"], 1)
        self.assertEqual(self.sleeps, [])
        for relative, inventory in self.inventories.items():
            self.assertEqual(backup.tree_inventory(self.output / relative), inventory)
        self.assertEqual((self.output / "fold0_baseline/best.pt").read_bytes(),
                         (self.remote / "fold0_baseline/best.pt").read_bytes())
        self.assertEqual(report["test_evaluations_performed_by_backup"], 0)
        self.assertTrue(all(command[0] == "rsync" and "--protect-args" in command
                            and "--" in command for command, _ in self.transport.commands))

    def test_all_twenty_eight_complete_including_imported_jobs_verified(self):
        for name in sorted(backup.JOB_NAMES):
            self.complete(name)
        self.status.update(status="complete", active_job=None)
        self.save_remote()
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["verified_completed_count"], 28)
        self.assertEqual(set(report["verified_completed_runs"]), backup.JOB_NAMES)

    def test_restart_reverifies_existing_copies_without_overwrite(self):
        self.complete("fold0_baseline")
        self.assertEqual(self.watcher().run(once=True)["verified_completed_count"], 1)
        self.transport.commands.clear()
        self.assertEqual(self.watcher().run(once=True)["verified_completed_count"], 1)
        self.assertEqual(len(self.transport.commands), 1)  # Only new queue metadata.
        checkpoint = self.output / "fold0_baseline/last.pt"
        checkpoint.write_bytes(b"local corruption preserved for inspection")
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "backup_error")
        self.assertEqual(report["verified_completed_count"], 0)
        self.assertEqual(checkpoint.read_bytes(), b"local corruption preserved for inspection")

    def test_halt_preserves_failed_initial_weights_but_never_counts_them_completed(self):
        self.complete("fold0_baseline")
        name = "fold2_baseline"
        target = self.remote / name
        target.mkdir()
        (target / "best.pt").write_bytes(b"initial best weights, iteration unknown to backup")
        (target / "last.pt").write_bytes(b"initial last weights")
        next(job for job in self.status["jobs"] if job["name"] == name)["status"] = "failed"
        self.status.update(status="halted", active_job=name, error="training exited 1: CUDA out of memory")
        self.save_remote()
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "halted")
        self.assertEqual(report["verified_completed_count"], 1)
        self.assertNotIn(name, report["verified_completed_runs"])
        evidence = report["failure_evidence"]
        self.assertFalse(evidence["counts_as_completed"])
        self.assertFalse(evidence["artifacts"][name]["completion_inventory_verified"])
        self.assertEqual((Path(evidence["directory"]) / name / "last.pt").read_bytes(), b"initial last weights")
        self.assertEqual(len(evidence["missing_or_transfer_failed"]), 2)
        self.assertIn("training was not restarted", report["next_action"])

    def test_missing_checkpoint_inventory_blocks_completion(self):
        self.complete("fold0_baseline")
        self.inventories["fold0_baseline"].pop("last.pt")
        self.save_remote()
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "backup_error")
        self.assertEqual(report["verified_completed_count"], 0)
        self.assertIn("both weights", report["backup_error"])

    def test_halted_queue_still_rescues_weights_when_completion_index_is_invalid(self):
        name = "fold2_baseline"
        target = self.remote / name
        target.mkdir()
        (target / "last.pt").write_bytes(b"failed checkpoint without completion provenance")
        next(job for job in self.status["jobs"] if job["name"] == name)["status"] = "failed"
        self.status.update(status="halted", active_job=name, error="failure")
        self.save_remote()
        (self.remote / "completed_artifact_hashes.json").write_text("{invalid json")
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "halted")
        self.assertIn("JSONDecodeError", report["backup_error"])
        copied = Path(report["failure_evidence"]["directory"]) / name / "last.pt"
        self.assertEqual(copied.read_bytes(), b"failed checkpoint without completion provenance")
        self.assertEqual(report["verified_completed_count"], 0)

    def test_service_stop_writes_interrupted_state_instead_of_leaving_watching(self):
        watcher = self.watcher()
        def stopped_sleep(seconds):
            raise backup.WatchInterrupted("service stop")
        watcher.sleep = stopped_sleep
        report = watcher.run()
        self.assertEqual(report["status"], "interrupted")
        self.assertEqual(json.loads((self.output / "backup_verification.json").read_text())["status"], "interrupted")

    def test_changed_remote_bytes_are_unverified_and_preserved_only_in_staging(self):
        self.complete("fold0_baseline")
        (self.remote / "fold0_baseline/last.pt").write_bytes(b"changed after inventory")
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "backup_error")
        self.assertFalse((self.output / "fold0_baseline").exists())
        self.assertTrue(list((self.output / ".staging").rglob("last.pt")))

    def test_bounded_ssh_retries_persist_actionable_errors(self):
        self.transport.failures = 99
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "backup_error")
        self.assertEqual(len(self.transport.commands), 3)
        self.assertEqual(self.sleeps, [2, 4])
        failures = [entry for entry in self.events() if entry["kind"] == "transfer_error"]
        self.assertEqual([entry["attempt"] for entry in failures], [1, 2, 3])
        self.assertTrue(all("SSH connection refused" in entry["error"] for entry in failures))
        self.assertIn("SSH reachability", report["next_action"])
        self.transport.failures = 0
        self.watcher().run(once=True)
        self.assertEqual(len([entry for entry in self.events() if entry["kind"] == "transfer_error"]), 3)

    def test_recoverable_ssh_failure_retries_then_succeeds(self):
        self.transport.failures = 1
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "snapshot")
        self.assertEqual(self.sleeps, [2])

    def test_watch_deadline_and_poll_interval_are_bounded(self):
        report = self.watcher(max_hours=301 / 3600).run()
        self.assertEqual(report["status"], "timed_out")
        self.assertEqual(self.sleeps, [300, 1])
        self.assertEqual(len(self.transport.commands), 2)

    def test_escaping_inventory_and_job_paths_fail_before_artifact_copy(self):
        self.complete("fold0_baseline")
        self.inventories["fold0_baseline"]["../../escaped"] = "0" * 64
        self.save_remote()
        self.assertEqual(self.watcher().run(once=True)["status"], "backup_error")
        self.assertEqual(len(self.transport.commands), 1)
        self.assertFalse((self.root / "escaped").exists())
        self.inventories["fold0_baseline"].pop("../../escaped")
        self.status["jobs"][0]["name"] = "../escape"
        self.save_remote()
        self.assertEqual(self.watcher().run(once=True)["status"], "backup_error")
        self.assertFalse((self.root / "escape").exists())

    def test_symlink_checkpoint_and_local_destination_are_rejected(self):
        self.complete("fold0_baseline")
        external = self.root / "outside.pt"
        external.write_bytes(b"outside data")
        checkpoint = self.remote / "fold0_baseline/last.pt"
        checkpoint.unlink()
        checkpoint.symlink_to(external)
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "backup_error")
        self.assertIn("Symlinks", report["backup_error"])
        self.assertEqual(external.read_bytes(), b"outside data")
        (self.output / "fold0_baseline").symlink_to(self.remote / "fold0_baseline", target_is_directory=True)
        report = self.watcher().run(once=True)
        self.assertEqual(report["status"], "backup_error")
        self.assertIn("Symlink", report["backup_error"])

    def test_output_cannot_change_remote_binding(self):
        self.watcher()
        with self.assertRaisesRegex(ValueError, "different remote queue"):
            backup.BackupWatcher(host="root@other.example", port=1234, identity="key",
                remote_root="/workspace/queue", output=self.output)

    def test_shell_syntax_root_paths_and_overlong_watch_rejected(self):
        common = dict(host="root@example.org", port=1234, identity="key",
                      remote_root="/workspace/queue", output=self.output)
        for changed in ({"remote_root": "/workspace/$(touch_bad)"}, {"remote_root": "/workspace/../data"},
                        {"host": "-oProxyCommand=evil"}, {"max_hours": 37}, {"max_hours": float("nan")}):
            with self.assertRaises(ValueError):
                backup.BackupWatcher(**(common | changed))


if __name__ == "__main__":
    unittest.main()
