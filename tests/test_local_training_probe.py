"""Guard disposable hardware probing against cohort access and memory mistakes."""
import copy
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from scripts.probe_local_training import largest_sample, training_rows, stop_worker


def plan():
    rows = [{"case_id": str(3 * parent + variant + 1), "parent_id": str(parent),
             "condition": "0.001", "partition": "train"}
            for parent in range(18) for variant in range(3)]
    rows += [{"case_id": "101", "parent_id": "99", "condition": "0.001", "partition": "test"},
             {"case_id": "102", "parent_id": "88", "condition": "0.001", "partition": "val"}]
    return {"protocol": {"reserved_parent_ids": ["99"]},
            "jobs": {"fold3_baseline": {"manifest": {"rows": rows}}}}


class LocalTrainingProbeTests(unittest.TestCase):
    def test_training_selection_opens_no_payloads_and_excludes_heldout(self):
        with patch.object(Path, "open", side_effect=AssertionError("Payload opened")):
            rows = training_rows(plan())
        self.assertEqual(len(rows), 54)
        self.assertEqual({r["partition"] for r in rows}, {"train"})
        self.assertNotIn("99", {r["parent_id"] for r in rows})

    def test_reserved_parent_mislabel_and_duplicate_identity_are_refused(self):
        original = plan()
        for field, value in (("parent_id", "99"), ("case_id", "2"), ("condition", "0.004")):
            changed = copy.deepcopy(original)
            changed["jobs"]["fold3_baseline"]["manifest"]["rows"][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                training_rows(changed)

    def test_actual_training_maximum_can_differ_from_full_cloud_maximum(self):
        samples = [{"case": 1, "interior": range(30000), "wall": range(10)},
                   {"case": 2, "interior": range(5000), "wall": range(1000)},
                   {"case": 3, "interior": range(5000), "wall": range(1000)}]
        self.assertEqual(largest_sample(samples)["case"], 2)
        self.assertEqual(largest_sample(samples, sampled=False)["case"], 1)
        self.assertEqual(largest_sample(samples[::-1])["case"], 2)

    def test_supervisor_can_stop_only_its_disposable_worker(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                                   start_new_session=True)
        try:
            stop_worker(process)
            self.assertIsNotNone(process.poll())
            stop_worker(process)  # Already exited is harmless.
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


if __name__ == "__main__":
    unittest.main()
