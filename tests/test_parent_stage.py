"""The technical stage must stop on a failed fit, including clean child exits."""
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import run_parent_stage as stage


class ParentStageTests(unittest.TestCase):
    def exercise(self, failed_fit=False, corrupt_source=False):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifest = base / "manifest.json"
            protocol, diversity, audit = [base / name for name in ("protocol.json", "diversity.json", "audit.json")]
            manifest.write_text(json.dumps({"dataset_root": str(base / "data"), "inventory_sha256": "inventory"}))
            protocol.write_text("{}")
            diversity.write_text("{}")
            audit.write_text(json.dumps({"passed": True, "physical_volume_domain_validated": True,
                "manifest_sha256": stage.sha(manifest), "inventory_sha256": "inventory",
                "partitions_opened": ["train"]}))
            source = {"src/model.py": "original"}
            commands = []

            def child(command, **kwargs):
                commands.append(command)
                if "--run-dir" in command:
                    directory = Path(command[command.index("--run-dir") + 1])
                    directory.mkdir(parents=True)
                    is_failed = failed_fit and directory.parent.name == "fit_gates"
                    (directory / "completion.json").write_text(json.dumps({"status": "complete", "passed": not is_failed}))
                if corrupt_source:
                    source["src/model.py"] = "changed"

                class Process:
                    pid = 123

                    def wait(self, timeout):
                        return 0
                return Process()

            with ExitStack() as stack:
                stack.enter_context(patch.object(stage, "load_benchmark", side_effect=stage.read))
                stack.enter_context(patch.object(stage, "_validate_protocol"))
                stack.enter_context(patch.object(stage, "_source_hashes", side_effect=lambda repo: dict(source)))
                stack.enter_context(patch.object(stage.subprocess, "Popen", side_effect=child))
                stack.enter_context(redirect_stdout(io.StringIO()))
                stack.enter_context(redirect_stderr(io.StringIO()))
                code = stage.main(["--manifest", str(manifest), "--protocol", str(protocol),
                    "--data-audit", str(audit), "--diversity-plan", str(diversity),
                    "--output-root", str(base / "out")])
            return code, commands, stage.read(base / "out" / "stage_status.json")

    def test_failed_fit_prevents_parent_queue(self):
        code, commands, status = self.exercise(failed_fit=True)
        self.assertEqual(code, 1)
        self.assertEqual(len(commands), 4)
        self.assertEqual(status["status"], "halted")
        self.assertEqual(status["jobs"][-1]["name"], "fit_gates_control")
        self.assertFalse(any(command[2].endswith("run_parent_queue.py") for command in commands))

    def test_source_change_stops_before_next_child(self):
        code, commands, status = self.exercise(corrupt_source=True)
        self.assertEqual(code, 1)
        self.assertEqual(len(commands), 1)
        self.assertIn("Source/configuration changed", status["error"])

    def test_passing_gates_run_queue_then_analysis_without_test(self):
        code, commands, status = self.exercise()
        self.assertEqual(code, 0)
        self.assertEqual(len(commands), 8)
        self.assertTrue(commands[-2][2].endswith("run_parent_queue.py"))
        self.assertTrue(commands[-1][2].endswith("analyze_parent_queue.py"))
        self.assertEqual(status["status"], "complete")
        self.assertEqual(status["test_evaluations"], 0)
        self.assertFalse(any("--evaluate-test" in command for command in commands))


if __name__ == "__main__":
    unittest.main()
