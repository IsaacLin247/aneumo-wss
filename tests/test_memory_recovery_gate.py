"""Admission must recompute proof coverage, same-weight parity and saved hashes."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from benchmarks.parent_recovery_20261012 import memory_probe as probe
from benchmarks.parent_recovery_20261012 import probe_gate as gate
from benchmarks.parent_replication_20261010.evaluate_anchor_policies import fingerprint
from scripts.evaluate_benchmark import _restore_normalizer


class RecoveryGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original, self.probes = self.root/"original", self.root/"probes"
        (self.original/"configs").mkdir(parents=True)
        (self.original/"fold2_baseline").mkdir()
        self.manifest_path = self.root/"manifest.json"
        self.train_ids = [str(i) for i in range(1,54)] + ["9555"]
        self.val_names = [f"{i}_m0.001" for i in range(101,119)]
        rows = [{"case_id": case, "partition": "train", "path": f"/data/{case}_m0.001.npz"} for case in self.train_ids]
        rows += [{"case_id": str(101+i), "partition": "val", "path": f"/data/{name}.npz"} for i,name in enumerate(self.val_names)]
        probe.write(self.manifest_path, {"rows": rows})
        probe.write(self.original/"frozen_manifests.json", {str(self.manifest_path): {"rows": rows}})
        self.cfg = {"seed":1234, "train":{"iters":6750}, "benchmark":{"manifest_path":str(self.manifest_path)}}
        self.cfg_path = self.original/"configs/fold2_baseline.json"
        probe.write(self.cfg_path, self.cfg)
        self.frozen = {"scientific.py":"fixed"}
        self.provenance = {"fixture":"frozen-model"}
        probe.write(self.original/"model_provenance.json", self.provenance)
        probe.write(self.original/"environment.json", {"versions":{"python":"fixture-python","torch":"fixture"}})
        checkpoint = {"it":0,"cfg":self.cfg,"model":{"weight":torch.tensor([1.])},"selection_score":.7,
            "norm":{"coord_mu":[0.,0.,0.],"coord_sd":[1.,1.,1.],"coord_scale":1.,"v_sd":1.,"p_mu":0.,"p_sd":1.,"wss_sd":1.},
            "norm_dtypes":{"coord_mu":"float32","coord_sd":"float32"}}
        torch.save(checkpoint, self.original/"fold2_baseline/best.pt")
        self.initial = fingerprint(checkpoint["model"])
        self.norm = fingerprint(_restore_normalizer(checkpoint).state())
        self.results = {}
        for name in gate.NAMES:
            directory = self.probes/name
            directory.mkdir(parents=True)
            arm, mode = name.split("_")
            allocator = probe.validate_allocator_environment(arm, {"PYTORCH_CUDA_ALLOC_CONF":"" if arm=="native" else "expandable_segments:True"})
            common = {"schema_version":1,"kind":"abgatr_allocator_recovery_probe","mode":mode,"allocator":allocator,
                "source_sha256":self.frozen,"original_config":self.cfg,"config_sha256":probe.sha(self.cfg_path),
                "manifest_sha256":probe.sha(self.manifest_path),"probe_script_sha256":probe.sha(probe.__file__),
                "artifact_sha256":{str(path):probe.sha(path) for path in (self.cfg_path,self.manifest_path,Path(probe.__file__))},
                "training_schedule_updates":6750,"stop_after_optimizer_updates":500 if mode=="production" else 0,
                "versions":{"python":"fixture-python","torch":"fixture"},"gpu":{"name":"fixture"},"tolerances":probe.TOLERANCES,
                "field_loads":{"train":54,"val":18 if mode=="production" else 0,"test":0},
                "test_evaluations":0,"discarded":True,"training_complete":False,"initial_weight_sha256":self.initial}
            probe.write(directory/"plan.json", common)
            if mode=="production":
                details, events = self.production_fixture(arm)
                (directory/"events.jsonl").write_text("".join(probe.json.dumps(row)+"\n" for row in events))
            else:
                details = {"status":"complete_equivalence","passed":True,"optimizer_updates":0,"case_id":"9555",
                    "normalizer_sha256":self.norm,"model_provenance":self.provenance,"final_model_state_sha256":self.initial,
                    "gradient_layout":[{"name":"weight","shape":[1],"dtype":"torch.float32","has_gradient":True}],
                    "batch_sha256":"b"*64,"ordered_query_sha256":"c"*64,"loss":.5}
                arrays = {"prediction":np.ones((2,5)),"gradient":np.ones(1),"post_clip_gradient":np.ones(1)}
                np.savez_compressed(directory/"equivalence_arrays.npz", **arrays)
                if arm=="expandable":
                    reference = self.results["native_equivalence"]
                    details.update(comparison=probe.compare_equivalence({**common,**details},reference,arrays,arrays),
                        reference_dir=str(self.probes/"native_equivalence"),
                        reference_result_sha256=probe.sha(self.probes/"native_equivalence/results.json"))
            result = {**common,**details}
            self.save(name,result)

    def production_fixture(self, arm):
        completed_count = 1 if arm=="native" else 500
        prepared_count = 2 if arm=="native" else 500
        sequence = ["1","9555",*[case for case in self.train_ids if case not in {"1","9555"}]]
        events = [{"phase":"model_initialized","initial_weight_sha256":self.initial}]
        evaluations = []
        def evaluation(step):
            events.extend({"phase":"validation_case_complete","completed_updates":step,"sample_name":name} for name in self.val_names)
            events.append({"phase":"validation_complete","completed_updates":step,"validation_parent_macro":.7})
            evaluations.append({"after_updates":step,"case_names":self.val_names,"velocity_parent_macro":.7})
        evaluation(0)
        visited = set()
        for step in range(1,prepared_count+1):
            case = sequence[(step-1)%54]
            row = {"case_id":case,"sample_name":f"{case}_m0.001","query_count":4096,
                   "ordered_query_sha256":self.digest(step),"prepared_sampling_sha256":self.digest(step)}
            events.append({**row,"phase":"prepare_begin","next_update":step})
            events.append({**row,"phase":"prepare_complete","prepared_batches":step})
            if step<=completed_count:
                visited.add(case)
                events.append({**row,"phase":"optimizer_step_complete","completed_updates":step,
                               "completed_sampling_sha256":self.digest(step),"learning_rates":[.0003]})
            if step==450:
                evaluation(450)
        status = "failed_oom" if arm=="native" else "passed_discarded_probe"
        events.append({"phase":"probe_stopped","stop_status":status})
        return {"status":status,"passed":arm=="expandable","optimizer_updates":completed_count,"prepared_batches":prepared_count,
            "attempted_updates":prepared_count,"completed_sampling_sha256":self.digest(completed_count),
            "prepared_sampling_sha256":self.digest(prepared_count),"visited_train_case_ids":sorted(visited),
            "expected_train_case_ids":sorted(self.train_ids),"evaluations":evaluations,
            "final_model_state_sha256":"d"*64,"final_optimizer_state_sha256":"e"*64,"last_case_id":sequence[(prepared_count-1)%54]},events

    @staticmethod
    def digest(value):
        return hashlib.sha256(str(value).encode()).hexdigest()

    def save(self,name,result):
        directory=self.probes/name
        result["output_artifact_sha256"]={str(path.relative_to(directory)):probe.sha(path) for path in directory.rglob("*") if path.is_file() and path.name!="results.json"}
        probe.write(directory/"results.json",result)
        self.results[name]=result

    def validate(self):
        return gate.validate_recovery_gate(self.probes,self.original,self.frozen)

    def test_complete_evidence_passes_and_counts_discarded_optimizer_cost(self):
        result=self.validate()
        self.assertTrue(result["passed"])
        self.assertEqual(result["discarded_optimizer_updates"],501)
        self.assertEqual(result["native_attempted_updates"],2)
        self.assertEqual(result["initial_weight_sha256"],self.initial)

    def test_changed_array_bytes_fail_before_numerical_gate(self):
        path=self.probes/"expandable_equivalence/equivalence_arrays.npz"
        path.write_bytes(path.read_bytes()+b"changed")
        with self.assertRaisesRegex(ValueError,"inventory"):
            self.validate()

    def test_synthetic_success_flag_cannot_replace_500_step_evidence(self):
        result=self.results["expandable_production"]
        result["optimizer_updates"]=499
        self.save("expandable_production",result)
        with self.assertRaisesRegex(ValueError,"500-update"):
            self.validate()

    def test_native_candidate_query_prefix_must_match(self):
        directory=self.probes/"expandable_production"
        rows=[probe.json.loads(line) for line in (directory/"events.jsonl").read_text().splitlines()]
        next(row for row in rows if row["phase"]=="prepare_complete")["ordered_query_sha256"]="f"*64
        (directory/"events.jsonl").write_text("".join(probe.json.dumps(row)+"\n" for row in rows))
        self.save("expandable_production",self.results["expandable_production"])
        with self.assertRaisesRegex(ValueError,"query prefix"):
            self.validate()

    def test_initial_weights_bound_to_failed_original_checkpoint(self):
        path=self.original/"fold2_baseline/best.pt"
        checkpoint=torch.load(path,weights_only=True)
        checkpoint["model"]["weight"]+=1
        torch.save(checkpoint,path)
        with self.assertRaisesRegex(ValueError,"initialization"):
            self.validate()

    def test_wrong_equivalence_geometry_rejected(self):
        for name in ("native_equivalence","expandable_equivalence"):
            self.results[name]["case_id"]="1"
            self.save(name,self.results[name])
        with self.assertRaisesRegex(ValueError,"Equivalence lacks"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
