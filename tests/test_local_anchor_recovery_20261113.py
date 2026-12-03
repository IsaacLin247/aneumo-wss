"""Critical evidence/partition guards for the local development-only replay."""
import copy
import json
from pathlib import Path

import pytest

from benchmarks.local_anchor_recovery_20261113 import run_local_replay as local


def row(case, parent, partition, path=None):
    return {'case_id':str(case),'condition':'0.001','parent_id':str(parent),'partition':partition,
            'sha256':'a'*64,'size_bytes':1,'ancestry_status':'authoritative_mapping_supplied',
            'ancestry_evidence':'fixture','path':path or f'{case}_m0.001.npz'}


def manifest():
    return {'mode':'parent_exclusive','ready_for_parent_exclusive':True,'dataset_root':'data',
            'rows':[row(1,10,'train'),row(2,20,'val'),row(3,30,'test')]}


def test_metadata_rejects_parent_overlap():
    value=manifest()
    local.validate_manifest_metadata(value,['30'])
    value['rows'][1]['parent_id']='10'
    with pytest.raises(ValueError,match='overlap'):
        local.validate_manifest_metadata(value,['30'])


def test_metadata_rejects_reassigned_reserved_parent():
    value=manifest(); value['rows'][2]['parent_id']='31'
    with pytest.raises(ValueError,match='Reserved'):
        local.validate_manifest_metadata(value,['30'])


def test_relocation_does_not_open_any_dataset_payload(tmp_path,monkeypatch):
    source=manifest(); saved=copy.deepcopy(source)
    for r in saved['rows']: r['path']='/remote/'+r['path']
    original=Path.open
    def reject_payload(self,*a,**kw):
        if self.suffix=='.npz': raise AssertionError('Dataset payload was opened')
        return original(self,*a,**kw)
    monkeypatch.setattr(Path,'open',reject_payload)
    result=local.relocate_rows(saved,source,tmp_path/'master.json')
    assert result['rows'][2]['path']==str(tmp_path/'data/3_m0.001.npz')
    assert saved['rows'][0]['path'].startswith('/remote/')


def test_relocation_rejects_changed_source_digest(tmp_path):
    source=manifest();saved=copy.deepcopy(source);saved['rows'][0]['sha256']='b'*64
    with pytest.raises(ValueError,match='identity'):
        local.relocate_rows(saved,source,tmp_path/'master.json')


def test_relocation_rejects_escaping_local_root(tmp_path):
    source=manifest();source['rows'][0]['path']='../escape.npz'
    with pytest.raises(ValueError,match='escaped'):
        local.relocate_rows(source,source,tmp_path/'master.json')


def test_parent_aggregation_does_not_weight_by_variant_count():
    cases=[{'parent_id':'a','error':.1},{'parent_id':'a','error':.3},{'parent_id':'b','error':.8}]
    result=local.aggregate(cases,'error')
    assert result['parent_macro']==pytest.approx(.5)
    assert result['n_parents']==2


def test_frozen_source_mutation_rejected_before_fields(tmp_path,monkeypatch):
    protocol={'fixture':True};(tmp_path/'protocol.json').write_text(json.dumps(protocol))
    source=tmp_path/'module.py';source.write_text('original')
    plan={'protocol':protocol,'input_sha256':{str(source):local.sha(source)},'source_sha256':{},'runs':{}}
    frozen=tmp_path/'frozen.json';frozen.write_text(json.dumps(plan));monkeypatch.setattr(local,'HERE',tmp_path)
    assert local.verify_frozen(frozen)==plan
    source.write_text('changed')
    with pytest.raises(ValueError,match='changed'):
        local.verify_frozen(frozen)


def test_archived_cuda_field_requires_exact_identity_coordinates_truth(tmp_path):
    import numpy as np
    path=tmp_path/'prediction.npz'
    xyz=np.arange(12,dtype=np.float32).reshape(4,3)
    truth=xyz*.01; velocity=truth*.8
    np.savez_compressed(path,name=np.asarray('fixture'),interior_xyz=xyz,velocity=velocity,true_velocity=truth)
    evidence={'path':str(path),'sha256':local.sha(path)}
    sample={'name':'fixture','interior':np.column_stack([xyz,np.zeros((4,4),dtype=np.float32)])}
    assert np.array_equal(local.archived_field(evidence,sample,truth),velocity)
    changed=truth.copy();changed[0,0]=1
    with pytest.raises(ValueError,match='truth'):
        local.archived_field(evidence,sample,changed)
    with pytest.raises(ValueError,match='identity'):
        local.archived_field(evidence,dict(sample,name='other'),truth)
    path.write_bytes(b'tampered')
    with pytest.raises(ValueError,match='changed'):
        local.archived_field(evidence,sample,truth)
