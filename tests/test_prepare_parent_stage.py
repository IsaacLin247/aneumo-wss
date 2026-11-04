import copy
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import prepare_parent_stage as prep


class PrepareParentStageTests(unittest.TestCase):
    def exercise(self, mutation=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "dataset"
            dataset.mkdir()
            rows = [{"case_id": str(i), "condition": "0.001", "parent_id": str((i - 1) // 3),
                     "partition": "train" if i <= 54 else "val" if i <= 72 else "test",
                     "path": f"{i}_m0.001.npz", "sha256": str(i), "size_bytes": i}
                    for i in range(1, 91)]
            manifest = {"rows": rows, "inventory_sha256": "fixture"}
            preprocessing = {"kind": "aneumo_active_volume_preprocessing", "complete": True,
                             "field_values_used_for_eligibility": False, "n_cases": 90, "n_parents": 30,
                             "version": "active_volume_cells_v1", "samples": [
                {"output_path": r["path"], "output_sha256": r["sha256"], "output_size_bytes": r["size_bytes"],
                 **{k: r[k] for k in ("case_id", "condition", "parent_id")}} for r in rows]}
            (dataset / "preprocessing_manifest.json").write_text(json.dumps(preprocessing))
            old = root / "old.json"
            old.write_text(json.dumps(manifest))
            plan = {"replicates": [{"replicate": i, "narrow_parents": [str(i)],
                    "wide_train_cases": [str(i)], "narrow_train_cases": [str(i)]} for i in (1, 2, 3)]}
            old_plan = root / "old_plan.json"
            old_plan.write_text(json.dumps(plan))
            current = copy.deepcopy(manifest)
            if mutation:
                mutation(current)
            with ExitStack() as stack:
                stack.enter_context(patch.object(prep, "build_benchmark", return_value=current))
                writer = stack.enter_context(patch.object(prep, "write_benchmark", side_effect=lambda value, path: path.write_text(json.dumps(value))))
                stack.enter_context(patch.object(prep, "prepare_diversity", return_value=plan))
                result = prep.prepare(dataset, root / "meta", root / "diversity", old,
                                      root / "parents.csv", root / "split.json", old_plan)
            return result, writer.call_count

    def test_preserves_parent_roles_and_subset_choices(self):
        result, writes = self.exercise()
        self.assertTrue(result["unchanged_parent_and_case_roles"])
        self.assertTrue(result["unchanged_diversity_selections"])
        self.assertEqual(writes, 1)

    def test_changed_test_file_fails_without_reading_test_fields(self):
        with self.assertRaisesRegex(ValueError, "preprocessing provenance"):
            self.exercise(lambda m: m["rows"][-1].update(sha256="changed"))

    def test_changed_partition_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "frozen case, flow, parent or partition"):
            self.exercise(lambda m: m["rows"][-1].update(partition="val"))


if __name__ == "__main__":
    unittest.main()
