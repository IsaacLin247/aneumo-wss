"""Supervisor completion and termination preserve the bounded child lifecycle."""
from contextlib import ExitStack, redirect_stderr
import importlib.util
import io
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import Mock, call, patch


SUPERVISOR_PATH = (Path(__file__).resolve().parents[1] /
                   "benchmarks/parent_active_mesh_20261004/run_continuation_20261005.py")
SPEC = importlib.util.spec_from_file_location("parent_continuation_supervisor", SUPERVISOR_PATH)
supervisor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(supervisor)


class ParentContinuationSupervisorTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.metadata = self.root / "benchmarks/parent_active_mesh_20261004"
        self.metadata.mkdir(parents=True)
        for name in ("main_manifest.json", "protocol.json", "diversity_plan.json"):
            (self.metadata / name).write_text("{}\n")
        self.old = self.root / "original/queue"
        self.old.mkdir(parents=True)
        (self.old / "preserved.txt").write_text("original evidence\n")
        (self.old.parent / "gates.json").write_text("{}\n")
        self.amendment = self.metadata / "amendment.json"
        self.amendment.write_text(json.dumps({"source_queue": str(self.old)}) + "\n")
        self.output = self.root / "continued"

    def _run(self, popen, cleanup=None):
        with ExitStack() as stack:
            stack.enter_context(patch.object(supervisor, "ROOT", self.root))
            stack.enter_context(patch.object(supervisor, "_source_hashes", return_value={"fixture": "frozen"}))
            stack.enter_context(patch.object(supervisor.subprocess, "Popen", side_effect=popen))
            stack.enter_context(redirect_stderr(io.StringIO()))
            if cleanup is not None:
                stack.enter_context(patch.object(supervisor, "_terminate_process_group", cleanup))
            return supervisor.main(["--output-root", str(self.output), "--amendment", str(self.amendment)])

    def _assert_signal_cleanup(self, signum):
        before_handlers = {sig: signal.getsignal(sig)
                           for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
        child = Mock(pid=12345)

        def signal_during_wait(timeout):
            self.assertEqual(timeout, 15)
            handler = signal.getsignal(signum)
            self.assertIs(handler, supervisor._raise_termination)
            handler(signum, None)

        child.wait.side_effect = signal_during_wait
        popen = Mock(return_value=child)
        cleanup = Mock()
        self.assertEqual(self._run(popen, cleanup), 1)
        cleanup.assert_called_once_with(child)
        self.assertEqual(popen.call_count, 1, "Analysis must not launch after termination")
        self.assertTrue(popen.call_args.kwargs["start_new_session"])
        status = supervisor.read(self.output / "continuation_status.json")
        self.assertEqual(status["status"], "halted")
        self.assertEqual(status["jobs"][0]["status"], "failed")
        self.assertIn(signal.Signals(signum).name, status["error"])
        self.assertEqual((self.old / "preserved.txt").read_text(), "original evidence\n")
        self.assertEqual({sig: signal.getsignal(sig) for sig in before_handlers}, before_handlers)

    def test_sigterm_enters_cleanup_and_records_halt(self):
        self._assert_signal_cleanup(signal.SIGTERM)

    def test_sighup_enters_cleanup_and_records_halt(self):
        self._assert_signal_cleanup(signal.SIGHUP)

    def test_group_cleanup_includes_descendants_after_leader_exits(self):
        child = Mock(pid=12345)
        child.poll.return_value = 0
        child.wait.return_value = 0
        with patch.object(supervisor.os, "killpg") as killpg:
            supervisor._terminate_process_group(child, grace_seconds=0)
        self.assertEqual(killpg.call_args_list, [
            call(child.pid, signal.SIGTERM), call(child.pid, 0), call(child.pid, signal.SIGKILL)])
        child.wait.assert_called_once_with(timeout=5)

    def test_nonexistent_group_is_a_successful_cleanup(self):
        child = Mock(pid=12345)
        with patch.object(supervisor.os, "killpg", side_effect=ProcessLookupError) as killpg:
            supervisor._terminate_process_group(child)
        killpg.assert_called_once_with(child.pid, signal.SIGTERM)
        child.wait.assert_called_once_with()

    def test_group_disappearing_after_term_is_reaped_without_kill(self):
        child = Mock(pid=12345)
        with patch.object(supervisor.os, "killpg", side_effect=[None, ProcessLookupError()]) as killpg:
            supervisor._terminate_process_group(child)
        self.assertEqual(killpg.call_args_list, [call(child.pid, signal.SIGTERM), call(child.pid, 0)])
        child.wait.assert_called_once_with()

    def test_group_disappearing_during_kill_escalation_is_safe(self):
        child = Mock(pid=12345)
        with patch.object(supervisor.os, "killpg", side_effect=[None, None, ProcessLookupError()]):
            supervisor._terminate_process_group(child, grace_seconds=0)
        child.wait.assert_called_once_with(timeout=5)

    def test_cleanup_without_a_started_child_does_nothing(self):
        with patch.object(supervisor.os, "killpg") as killpg:
            supervisor._terminate_process_group(None)
        killpg.assert_not_called()

    def test_nonzero_exited_leader_still_triggers_group_cleanup(self):
        child = Mock(pid=12345)
        child.wait.return_value = 7
        child.poll.return_value = 7
        cleanup = Mock()
        self.assertEqual(self._run(Mock(return_value=child), cleanup), 1)
        cleanup.assert_called_once_with(child)
        status = supervisor.read(self.output / "continuation_status.json")
        self.assertEqual(status["status"], "halted")
        self.assertIn("queue exited 7", status["error"])

    def test_cleanup_error_does_not_prevent_halt_record(self):
        child = Mock(pid=12345)
        child.wait.return_value = 7
        cleanup = Mock(side_effect=OSError("cleanup failed"))
        self.assertEqual(self._run(Mock(return_value=child), cleanup), 1)
        status = supervisor.read(self.output / "continuation_status.json")
        self.assertEqual(status["status"], "halted")
        self.assertIn("cleanup failed", status["cleanup_error"])
        self.assertIn("queue exited 7", status["error"])

    def test_analysis_cli_and_completed_summary_path(self):
        commands = []

        def popen(command, **kwargs):
            commands.append(command)
            child = Mock(pid=12345 + len(commands))

            def complete(timeout):
                if len(commands) == 1:
                    path = self.output / "queue/status.json"
                    payload = {"status": "complete"}
                else:
                    self.assertEqual(command[command.index("--queue-root") + 1], str(self.output / "queue"))
                    self.assertEqual(command[command.index("--output-dir") + 1], str(self.output / "analysis"))
                    path = self.output / "analysis/summary.json"
                    payload = {"analysis_status": "complete"}
                path.parent.mkdir()
                path.write_text(json.dumps(payload))
                return 0

            child.wait.side_effect = complete
            return child

        cleanup = Mock()
        self.assertEqual(self._run(popen, cleanup), 0)
        cleanup.assert_not_called()
        status = supervisor.read(self.output / "continuation_status.json")
        self.assertEqual(status["status"], "complete")
        self.assertEqual([job["name"] for job in status["jobs"]], ["queue", "analysis"])
        self.assertTrue(all(job["status"] == "complete" for job in status["jobs"]))


if __name__ == "__main__":
    unittest.main()
