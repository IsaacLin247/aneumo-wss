"""Persistent supervisor ordering, fail-closed completion, and child lifecycle."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import signal
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, call, patch

from benchmarks.parent_followup_20261006 import run_pooling_stage as stage


class PoolingStageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.reference = self.root / "original/queue"
        (self.reference / "screen_abgatr_lr0.0001").mkdir(parents=True)
        self.put(self.reference / "screen_abgatr_lr0.0001/config.json", {})
        self.put(self.reference / "status.json", {"status": "complete"})
        self.output = self.root / "new_stage"
        self.paths = {name: self.root / f"{name}.json" for name in
                      ("protocol", "manifest", "config", "diagnostic-proof")}
        for path in self.paths.values():
            self.put(path, {})
        self.manifest = {"dataset_root": str(self.root / "data")}
        self.commands = []

    def put(self, path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))

    def _run(self, popen=None, *, gate=None, cleanup=None):
        with ExitStack() as stack:
            stack.enter_context(patch.object(stage, "ROOT", self.root))
            stack.enter_context(patch.object(stage.queue, "_source_hashes", return_value={}))
            stack.enter_context(patch.object(stage.queue, "load_benchmark", return_value=self.manifest))
            stack.enter_context(patch.object(stage.queue, "_validate_manifest"))
            stack.enter_context(patch.object(stage.queue, "_resolved_config", return_value={"model": "fixture"}))
            stack.enter_context(patch.object(stage.comparison, "_validate_protocol"))
            stack.enter_context(patch.object(stage.comparison, "_same_science"))
            stack.enter_context(patch.object(stage.comparison, "_source_changes", return_value={}))
            stack.enter_context(patch.object(stage.comparison, "_reference", return_value={
                "source_sha256": {}, "artifact_sha256": {str(self.reference / "status.json"):
                                                             stage.queue.sha(self.reference / "status.json")}}))
            stack.enter_context(patch.object(stage.comparison, "_diagnostic_proof", return_value={}))
            stack.enter_context(patch.object(stage.comparison, "_gate_proof", side_effect=gate or self.gate))
            stack.enter_context(patch.object(stage.subprocess, "Popen", side_effect=popen or self.popen))
            stack.enter_context(patch.object(stage, "_terminate_process_group", cleanup or Mock()))
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(redirect_stdout(io.StringIO()))
            argv = ["--output-root", str(self.output), "--reference-queue", str(self.reference)]
            for name, path in self.paths.items():
                argv += ["--" + name, str(path)]
            return stage.main(argv)

    def gate(self, path, manifest_path, manifest, frozen, production, *, preflight):
        self.assertEqual(preflight, path.name == "preflight.json")
        self.assertEqual(manifest_path, self.paths["manifest"])
        self.assertEqual(manifest, self.manifest)
        return {str(path): stage.queue.sha(path)}

    def popen(self, command, **kwargs):
        self.commands.append(command)
        self.assertTrue(kwargs["start_new_session"])
        self.assertEqual(kwargs["cwd"], self.root)
        self.assertEqual(command[0], stage.sys.executable)
        if "--run-dir" in command:
            directory = Path(command[command.index("--run-dir") + 1])
            self.put(directory / ("preflight.json" if "--preflight" in command else "result.json"), {})
        else:
            directory = Path(command[command.index("--output-root") + 1])
            self.put(directory / "summary.json", {"analysis_status": "complete", "test_evaluations": 0})
            self.put(directory / "status.json", {"status": "complete", "test_evaluations": 0,
                     "jobs": [{"status": "complete", "exit_code": 0}] * 5,
                     "summary_sha256": stage.queue.sha(directory / "summary.json")})
        child = Mock(pid=12340 + len(self.commands))
        child.wait.return_value = 0
        return child

    def test_success_runs_ordered_bounded_commands_and_bound_analysis(self):
        self.assertEqual(self._run(), 0)
        self.assertEqual(len(self.commands), 3)
        self.assertIn("--preflight", self.commands[0])
        self.assertNotIn("--preflight", self.commands[1])
        for command in self.commands[:2]:
            for key, value in (("--lr", "0.0003"), ("--iters", "1000"), ("--seed", "1234"),
                               ("--n-sensors", "4096"), ("--max-relative-l2", "0.25"),
                               ("--min-relative-reduction", "0.5")):
                self.assertEqual(command[command.index(key) + 1], value)
        self.assertIn("--fit-proof", self.commands[2])
        self.assertFalse(any("--evaluate-test" in command for command in self.commands))
        status = stage.queue.read(self.output / "stage_status.json")
        self.assertEqual(status["status"], "complete")
        self.assertEqual([job["name"] for job in status["jobs"]], ["preflight", "fit", "comparison"])
        self.assertEqual(status["supervisor_frozen_inputs_sha256"],
                         stage.queue.sha(self.output / "supervisor_frozen_inputs.json"))
        self.assertEqual(len(list((self.output / "logs").glob("*.log"))), 3)

    def test_failed_gate_stops_before_next_child_even_with_zero_exit(self):
        self.assertEqual(self._run(gate=Mock(side_effect=ValueError("Gate did not pass"))), 1)
        self.assertEqual(len(self.commands), 1)
        self.assertEqual(stage.queue.read(self.output / "stage_status.json")["status"], "halted")

    def test_child_failure_stops_without_retry(self):
        child = Mock(pid=12345)
        child.wait.return_value = 9
        popen, cleanup = Mock(return_value=child), Mock()
        self.assertEqual(self._run(popen, cleanup=cleanup), 1)
        popen.assert_called_once()
        cleanup.assert_called_once_with(child)

    def test_input_drift_halts_before_gate_acceptance(self):
        def altered(command, **kwargs):
            child = self.popen(command, **kwargs)
            self.put(self.paths["config"], {"changed": True})
            return child
        self.assertEqual(self._run(altered), 1)
        self.assertEqual(len(self.commands), 1)
        self.assertIn("changed", stage.queue.read(self.output / "stage_status.json")["error"])

    def test_accepted_preflight_cannot_change_during_fit(self):
        def altered(command, **kwargs):
            child = self.popen(command, **kwargs)
            if len(self.commands) == 2:
                self.put(self.output / "preflight/preflight.json", {"changed": True})
            return child
        self.assertEqual(self._run(altered), 1)
        self.assertEqual(len(self.commands), 2)

    def test_comparison_missing_or_corrupt_completion_cannot_mark_success(self):
        def altered(command, **kwargs):
            child = self.popen(command, **kwargs)
            if len(self.commands) == 3:
                self.put(self.output / "queue/summary.json", {"analysis_status": "complete", "test_evaluations": 1})
            return child
        self.assertEqual(self._run(altered), 1)
        self.assertEqual(stage.queue.read(self.output / "stage_status.json")["status"], "halted")

    def test_heartbeat_wait_is_fifteen_seconds_and_continues(self):
        first = True
        def timed(command, **kwargs):
            nonlocal first
            child = self.popen(command, **kwargs)
            if first:
                first = False
                child.wait.side_effect = [subprocess.TimeoutExpired(command, 15), 0]
                self.first_child = child
            return child
        self.assertEqual(self._run(timed), 0)
        self.assertEqual(self.first_child.wait.call_args_list, [call(timeout=15), call(timeout=15)])

    def test_signal_halts_child_and_restores_handlers(self):
        original = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        child, cleanup = Mock(pid=12345), Mock()
        def interrupted(timeout):
            signal.getsignal(signal.SIGHUP)(signal.SIGHUP, None)
        child.wait.side_effect = interrupted
        self.assertEqual(self._run(Mock(return_value=child), cleanup=cleanup), 1)
        cleanup.assert_called_once_with(child)
        self.assertEqual({sig: signal.getsignal(sig) for sig in original}, original)
        self.assertIn("SIGHUP", stage.queue.read(self.output / "stage_status.json")["error"])

    def test_existing_output_is_rejected_without_child(self):
        self.output.mkdir()
        popen = Mock()
        with self.assertRaisesRegex(ValueError, "new"):
            self._run(popen)
        popen.assert_not_called()

    def test_process_group_cleanup_checks_descendants_after_leader_exit(self):
        child = Mock(pid=12345)
        child.poll.return_value = 0
        with patch.object(stage.os, "killpg") as killpg:
            stage._terminate_process_group(child, grace_seconds=0)
        self.assertEqual(killpg.call_args_list,
                         [call(child.pid, signal.SIGTERM), call(child.pid, 0), call(child.pid, signal.SIGKILL)])
        child.wait.assert_called_once_with(timeout=5)


if __name__ == "__main__":
    unittest.main()
