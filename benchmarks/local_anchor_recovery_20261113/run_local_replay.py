#!/usr/bin/env python3
"""Freeze, preflight, and replay saved development checkpoints on CPU only.

Original run directories and frozen remote metadata are read-only inputs. Test
rows are checked as metadata but never opened, even for hashing. The saved
loaded-manifest snapshot and file hashes explicitly substitute for unavailable
original remote manifest bytes; this does not claim to recover those bytes.
"""
from __future__ import annotations
import argparse
import copy
from collections import Counter
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
REMOTE = ROOT / 'runs/parent_recovery_20261012/remote_snapshot/failed_attempts/20261013T133547Z_17898bae/remote_metadata'
MASTER = ROOT / 'benchmarks/parent_active_mesh_20261004/main_manifest.json'
RUNS = {
    'fold0_baseline': ROOT / 'runs/parent_replication_20261010/remote_snapshot/fold0_baseline',
    'fold1_baseline': ROOT / 'runs/parent_replication_20261010/remote_snapshot/fold1_baseline',
    'fold2_baseline': ROOT / 'runs/parent_recovery_20261012/remote_snapshot/fold2_baseline',
}
ALLOWED_CHANGED_SRC = {'src/dataset.py', 'src/abgatr_adapter.py', 'src/models.py',
                       'src/augment.py', 'src/train_gen.py'}
ALLOWED_NEW_SRC = {'src/abgatr_anchor_manifest.py', 'src/cpu_attention.py'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def array_hash(value):
    import numpy as np
    a = np.asarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def scientific_sources():
    paths = [*sorted((ROOT / 'src').glob('*.py')), *sorted(HERE.glob('*.py')), HERE/'protocol.json',
             ROOT/'scripts/evaluate_benchmark.py', ROOT/'scripts/run_generalization.py',
             ROOT/'requirements-abgatr.txt']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def row_identity(row):
    return tuple(str(row[k]) for k in ('case_id', 'condition', 'parent_id', 'sha256', 'size_bytes', 'ancestry_status', 'ancestry_evidence'))


def validate_manifest_metadata(manifest, reserved):
    require(manifest['mode'] == 'parent_exclusive' and manifest['ready_for_parent_exclusive'] is True,
            'Require authoritative parent-exclusive benchmark')
    rows = manifest['rows']
    require(len({(r['case_id'], r['condition']) for r in rows}) == len(rows), 'Duplicate case/condition')
    groups = {role: {r['parent_id'] for r in rows if r['partition'] == role} for role in ('train', 'val', 'test')}
    require(groups['test'] == set(reserved), 'Reserved parent set changed')
    require(all(groups.values()) and not any(groups[a] & groups[b] for a,b in [('train','val'),('train','test'),('val','test')]), 'Partition overlap')
    require(all(r['condition'] == '0.001' and r['partition'] in groups for r in rows), 'Unexpected condition/partition')


def relocate_rows(manifest, master, master_path):
    """Metadata-only relocation; test file payloads are never touched."""
    by_identity = {row_identity(r): r for r in master['rows']}
    root = (master_path.parent / master['dataset_root']).resolve()
    output = copy.deepcopy(manifest)
    output['dataset_root'] = str(root)
    for row in output['rows']:
        require(row_identity(row) in by_identity, 'Snapshot row differs from source master identity')
        local = by_identity[row_identity(row)]
        path = (root / local['path']).resolve()
        require(path.is_relative_to(root), 'Dataset path escaped root')
        row['path'] = str(path)
    return output


def validate_run(name, directory, candidate, snapshot, protocol):
    names = ['config.json', 'run_metadata.json', 'result.json', 'source_provenance.json',
             'loaded_manifest.json', 'loaded_samples.json', 'last_per_case_metrics.json', 'last.pt']
    artifact_hashes = {str(directory / n): sha(directory / n) for n in names}
    cfg, metadata, result = [read(directory/n) for n in names[:3]]
    require(cfg == candidate['config'], f'{name}: frozen candidate configuration mismatch')
    require(read(directory/'loaded_manifest.json') == snapshot, f'{name}: loaded manifest is not archived snapshot')
    require(read(directory/'loaded_samples.json') == [r for r in snapshot['rows'] if r['partition'] in ('train','val')], f'{name}: unexpected loaded rows')
    require(metadata.get('status') == 'complete' and metadata.get('reload_verified') is True and result.get('reload_verified') is True, f'{name}: incomplete run')
    require(metadata.get('test_evaluations') == 0 and set(metadata['cohorts']) == {'train','val'} and 'test' not in result and 'test' not in result.get('last',{}), f'{name}: invalid test exposure record')
    require(result['last']['checkpoint'] == 'last.pt' and result['last']['iter'] == result['last_iter'] == metadata['last_iter'] == cfg['train']['iters'] == 6750, f'{name}: final checkpoint iteration mismatch')
    require(artifact_hashes[str(directory/'last.pt')] == metadata['checkpoint_sha256']['last.pt'], f'{name}: checkpoint hash mismatch')
    require(cfg['model']['eval_anchor_policy'] == protocol['historical_policy'] and cfg['model']['pooling_neighbors'] == 'nearest32_radius', f'{name}: unexpected original model')
    require(cfg['train']['field_norm'] == 'global' and cfg['train']['targets'] == 'velocity' and cfg['physics']['weight'] == 0, f'{name}: unexpected scientific recipe')
    cases = read(directory/'last_per_case_metrics.json')
    require(set(cases) == {'train','val'}, f'{name}: unexpected score partitions')
    valrows = [r for r in snapshot['rows'] if r['partition']=='val']
    require(len(cases['val']) == len(valrows), f'{name}: case count mismatch')
    for row, case in zip(valrows,cases['val']):
        require(str(case['case']) == row['case_id'] and case['parent_id'] == row['parent_id'] and case['source_sha256'] == row['sha256'], f'{name}: case identity mismatch')
        require(math.isfinite(case['vel']), f'{name}: nonfinite old score')
    return {'run_dir':str(directory), 'artifact_sha256':artifact_hashes, 'metadata':metadata,
            'historical_source_provenance':read(directory/'source_provenance.json')}


def bind_diagnostics(name, run, job):
    directory=Path(run['run_dir']).parent/'diagnostics'/name
    inventory=read(REMOTE/'completed_artifact_hashes.json')['diagnostics/'+name]
    needed=['completion.json','result.json','per_case_metrics.json']
    hashes={}
    for relative in needed:
        require(sha(directory/relative)==inventory[relative],'Historical diagnostic checksum mismatch: '+relative)
        hashes[str(directory/relative)]=inventory[relative]
    completion,result,cases=[read(directory/n) for n in needed]
    require(completion['status']=='complete' and result['status']=='complete' and result['test_evaluations']==0,
            'Historical diagnostics must be complete development-only')
    require(completion['manifest_sha256']==job['original_raw_manifest_sha256'] and
            completion['config_sha256']==run['artifact_sha256'][str(Path(run['run_dir'])/'config.json')] and
            completion['result_sha256']==hashes[str(directory/'result.json')], 'Diagnostic config/manifest/result binding differs')
    require(result['checkpoint_sha256']==run['artifact_sha256'][str(Path(run['run_dir'])/'last.pt')],
            'Diagnostics are not bound to the saved last checkpoint')
    for filename,digest in run['metadata']['source_sha256'].items():
        require(completion['source_sha256'].get('src/'+filename)==digest,'Diagnostic scientific source differs from training')
    rows=[r for r in job['manifest']['rows'] if r['partition']=='val']
    require(set(cases)=={'val'} and len(cases['val'])==len(rows),'Diagnostic case coverage differs')
    predictions={}
    for row,case in zip(rows,cases['val']):
        require(str(case['case'])==row['case_id'] and case['parent_id']==row['parent_id'] and case['source_sha256']==row['sha256'],
                'Diagnostic case/source identity differs')
        relative=Path(case['prediction_file'])
        require(not relative.is_absolute() and '..' not in relative.parts and relative.parts[:2]==('predictions','val'),
                'Diagnostic prediction path escapes validation outputs')
        path=directory/relative
        require(sha(path)==inventory[str(relative)],'Historical CUDA prediction checksum mismatch')
        hashes[str(path)]=inventory[str(relative)]
        predictions[row['case_id']]={'path':str(path),'sha256':inventory[str(relative)],'record':case}
    return {'directory':str(directory),'artifact_sha256':hashes,'predictions':predictions,
            'checkpoint_sha256':result['checkpoint_sha256']}


def freeze(output,anchor_records=None,preflight_frozen_plan=None):
    output.mkdir(parents=True, exist_ok=False)
    protocol = read(HERE/'protocol.json')
    snapshots, candidates, master = [read(p) for p in (REMOTE/'frozen_manifests.json',REMOTE/'frozen_candidates.json',MASTER)]
    reserved = protocol['reserved_parent_ids']
    validate_manifest_metadata(master,reserved)
    require(len(candidates)==len(snapshots)==28, 'Expected complete historical 28-job snapshots')
    jobs, permitted = {}, {}
    for name, candidate in candidates.items():
        cfg=candidate['config']; snapshot=snapshots[cfg['benchmark']['manifest_path']]
        validate_manifest_metadata(snapshot,reserved)
        relocated=relocate_rows(snapshot,master,MASTER)
        train=[r for r in snapshot['rows'] if r['partition']=='train']
        expected=(54,18) if name.endswith('_baseline') else (18,18 if name.endswith('_wide') else 6)
        require((len(train),len({r['parent_id'] for r in train}))==expected, 'Unexpected training allocation')
        require(len([r for r in snapshot['rows'] if r['partition']=='val'])==18, 'Unexpected validation coverage')
        jobs[name]={'config':cfg,'original_manifest_path':cfg['benchmark']['manifest_path'],
                    'original_raw_manifest_sha256':cfg['benchmark']['manifest_sha256'],
                    'snapshot_canonical_sha256':json_hash(snapshot),'manifest':relocated}
        for row in relocated['rows']:
            if row['partition'] in ('train','val'):
                require(row['parent_id'] not in reserved,'Reserved parent requested')
                permitted[row['case_id']]=dict(row,partition='development')
    require(len(permitted)==72 and len({r['parent_id'] for r in permitted.values()})==24,'Expected 72 geometries /24development parents')
    # Deliberately do not call load_benchmark: it would inspect reserved payloads.
    for row in permitted.values():
        require(Path(row['path']).stat().st_size==row['size_bytes'] and sha(row['path'])==row['sha256'],'Development payload differs from frozen source')
    originals=read(REMOTE/'frozen_sources.json'); current=scientific_sources()
    changes={p:{'old':digest,'new':current.get(p)} for p,digest in originals.items() if p.startswith('src/') and current.get(p)!=digest}
    require(set(changes)<=ALLOWED_CHANGED_SRC,'Undeclared change to historical scientific source: '+str(set(changes)-ALLOWED_CHANGED_SRC))
    additions={p for p in current if p.startswith('src/') and p not in originals}
    require(additions<=ALLOWED_NEW_SRC,'Undeclared new source module')
    runs={name:validate_run(name,directory,candidates[name],snapshots[candidates[name]['config']['benchmark']['manifest_path']],protocol) for name,directory in RUNS.items()}
    for name,run in runs.items():
        run['diagnostics']=bind_diagnostics(name,run,jobs[name])
    inputs={str(p):sha(p) for p in (REMOTE/'frozen_manifests.json',REMOTE/'frozen_candidates.json',REMOTE/'frozen_sources.json',REMOTE/'completed_artifact_hashes.json',MASTER)}
    preflight_binding=None
    if anchor_records is not None:
        require(preflight_frozen_plan is not None,'Anchor records require their original preflight frozen plan')
        anchor_records=anchor_records.resolve();preflight_frozen_plan=preflight_frozen_plan.resolve()
        previous=read(preflight_frozen_plan); preflight_dir=anchor_records.parent
        prior_result=read(preflight_dir/'result.json');prior_attempt=read(preflight_dir/'attempt.json')
        require(prior_result['status']=='complete' and len(prior_result['jobs'])==28 and prior_result['reserved_payloads_opened']==0,
                'Anchor records require complete development selector preflight')
        require(prior_attempt['protocol_sha256']==json_hash(previous['protocol']),'Preflight protocol lineage differs')
        for key in ('src/dataset.py','src/abgatr_anchor_manifest.py','src/abgatr_anchors.py'):
            require(previous['source_sha256'][key]==current[key],'Selector/preflight source changed since anchor records were created')
        require(previous['jobs']==jobs,'Preflight candidate datasets/configurations changed')
        require(set(read(anchor_records))==set(permitted),'Anchor record cohort differs')
        for p in (anchor_records,preflight_frozen_plan,preflight_dir/'result.json',preflight_dir/'attempt.json'):
            inputs[str(p)]=sha(p)
        preflight_binding={'anchor_records':str(anchor_records),'anchor_records_sha256':sha(anchor_records),
                           'preflight_frozen_plan':str(preflight_frozen_plan),'preflight_result':str(preflight_dir/'result.json')}
    plan={'created_utc':now(),'protocol':protocol,'input_sha256':inputs,'source_sha256':current,
          'source_changes':changes,'source_additions':sorted(additions),'jobs':jobs,'runs':runs,
          'development_rows':list(permitted.values()),'reserved_payloads_opened':0,'preflight_binding':preflight_binding,
          'manifest_binding':'Archived loaded snapshots bound to saved run evidence and per-file hashes; original raw remote manifest bytes unavailable. No claim of raw-manifest reconstruction.'}
    write(output/'frozen_plan.json',plan)
    for relative,digest in current.items():
        destination=output/'source_snapshot'/relative
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/relative,destination)
        require(sha(destination)==digest,'Source changed while archiving')
    print(json.dumps({'status':'frozen','output':str(output),'jobs':len(jobs),'development_cases':len(permitted),'reserved_payloads_opened':0}),flush=True)
    return plan


def verify_frozen(path):
    plan=read(path)
    require(plan['protocol']==read(HERE/'protocol.json'),'Protocol changed after freezing')
    for p,digest in {**plan['input_sha256'],**{str(ROOT/p):d for p,d in plan['source_sha256'].items()}}.items():
        require(sha(p)==digest,'Frozen input/source changed: '+p)
    for run in plan['runs'].values():
        for p,digest in {**run['artifact_sha256'],**run['diagnostics']['artifact_sha256']}.items():
            require(sha(p)==digest,'Historical artifact changed: '+p)
    return plan


def permitted_samples(plan):
    from src.dataset import load_sample
    samples={}
    for row in plan['development_rows']:
        require(row['parent_id'] not in plan['protocol']['reserved_parent_ids'],'Reserved sample refused')
        sample=load_sample(row['path'],expected_sha256=row['sha256'])
        sample.update({k:row[k] for k in ('parent_id','ancestry_status','ancestry_evidence')})
        require(str(sample['case'])==row['case_id'],'Case scalar differs from manifest')
        samples[row['case_id']]=sample
    return samples


def preflight(plan,output,legacy=True,threads=2):
    import numpy as np
    import torch
    from src.dataset import Normalizer
    from src.abgatr_anchors import geometry_fps_indices,AmbiguousAnchorSelection
    from src.abgatr_anchor_manifest import build_anchor_record,map_anchor_ids,validate_anchor_record
    torch.set_num_threads(threads)
    output.mkdir(parents=True,exist_ok=False)
    write(output/'attempt.json',{'started_utc':now(),'protocol_sha256':json_hash(plan['protocol']),'kind':'selector_preflight','scores_computed':False})
    samples=permitted_samples(plan); records={}; rng=np.random.default_rng(20261113)
    for case,sample in samples.items():
        records[case]={}
        for region,key in [('volume','interior'),('surface','wall')]:
            xyz,ids=sample[key+'_canonical_xyz'],sample[key+'_source_ids']
            rec=build_anchor_record(xyz,ids,256,region=region)
            validate_anchor_record(rec,xyz,ids)
            chosen=np.asarray(ids)[np.asarray(map_anchor_ids(ids,rec))]
            for order in (np.arange(len(ids)-1,-1,-1),rng.permutation(len(ids))):
                validate_anchor_record(rec,xyz[order],ids[order])
                require(np.array_equal(ids[order][map_anchor_ids(ids[order],rec)],chosen),'Permuted physical anchor IDs differ')
                require(build_anchor_record(xyz[order],ids[order],256,region=region)==rec,'Record changes with row permutation')
            require(build_anchor_record(xyz,ids,256,region=region)==rec,'Repeated record changes')
            records[case][region]=rec
        print(json.dumps({'phase':'canonical_records','case':case}),flush=True)
    write(output/'anchor_records.json',records)
    jobs=[]; failures=[]
    for name,job in plan['jobs'].items():
        rows=[r for r in job['manifest']['rows'] if r['partition'] in ('train','val')]
        train=[samples[r['case_id']] for r in rows if r['partition']=='train']
        norm=Normalizer().fit(train)
        checks=[]
        for row in rows:
            sample=samples[row['case_id']]; center=sample['interior'][:,:3].mean(0); selectors={}
            for region,key in [('volume','interior'),('surface','wall')]:
                ids=sample[key+'_source_ids'];xyz=sample[key+'_canonical_xyz'];rec=records[row['case_id']][region]
                validate_anchor_record(rec,xyz,ids)
                indices=np.asarray(map_anchor_ids(ids,rec))
                physical=((sample[key][:,:3]-center)/norm.coord_scale).astype(np.float32)
                require(np.isfinite(physical).all(),'Nonfinite normalized coordinates')
                # Physical geometry rotates; canonical records/identities are deliberately carried unchanged.
                rotated=physical @ np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],dtype=np.float32).T
                require(np.isfinite(rotated[indices]).all(),'Nonfinite transformed anchor')
                selectors[region]={'selected_ids_sha256':array_hash(ids[indices]),'normalized_positions_sha256':array_hash(physical[indices])}
                if legacy and name=='fold3_baseline':
                    try:
                        old=geometry_fps_indices(torch.from_numpy(physical),256)
                        selectors[region]['legacy_status']='passed'
                        selectors[region]['legacy_indices_sha256']=array_hash(old.numpy())
                    except AmbiguousAnchorSelection as exc:
                        failure={'job':name,'case_id':row['case_id'],'parent_id':row['parent_id'],'partition':row['partition'],'region':region,'error':str(exc),'source_sha256':row['sha256']}
                        failures.append(failure); selectors[region]['legacy_status']='rejected_ambiguity'
                        print(json.dumps({'legacy_failure':failure}),flush=True)
            checks.append({'case_id':row['case_id'],'partition':row['partition'],'selectors':selectors})
        jobs.append({'job':name,'normalizer':norm.state(),'normalizer_training_cases':[r['case_id'] for r in rows if r['partition']=='train'],'cases':checks})
        print(json.dumps({'phase':'job_preflight','job':name,'cases':len(checks)}),flush=True)
    result={'status':'complete','jobs':jobs,'legacy_failures':failures,'legacy_probe_requested':legacy,
            'old_failure_reproduced':bool(failures) if legacy else None,'reserved_payloads_opened':0,'scores_computed':False,
            'scope':'Anchor identity/geometry preflight only; model prediction equivalence requires actual model replay',
            'finished_utc':now()}
    write(output/'result.json',result)
    return result


def load_saved_last(plan,name):
    import torch
    from scripts.evaluate_benchmark import _restore_normalizer
    run=plan['runs'][name];path=Path(run['run_dir'])/'last.pt';payload=path.read_bytes()
    require(hashlib.sha256(payload).hexdigest()==run['artifact_sha256'][str(path)],'Checkpoint changed')
    checkpoint=torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True)
    cfg=plan['jobs'][name]['config'];result=read(Path(run['run_dir'])/'result.json')
    require(checkpoint['cfg']==cfg and checkpoint['it']==6750,'Checkpoint configuration/iteration mismatch')
    require(math.isclose(checkpoint['selection_score'],result['last']['val']['group_macro']['vel'],rel_tol=1e-6,abs_tol=1e-8),'Checkpoint stored score mismatch')
    return checkpoint,_restore_normalizer(checkpoint)


def state_hash(model):
    return json_hash({key:array_hash(value.detach().cpu().numpy()) for key,value in model.state_dict().items()})


def aggregate(cases,key):
    grouped={}
    for row in cases:
        grouped.setdefault(row['parent_id'],[]).append(row[key])
    means={p:statistics.mean(v) for p,v in grouped.items()}
    return {'parent_macro':statistics.mean(means.values()),'parents':means,'n_parents':len(means),'n_cases':len(cases)}


def archived_field(evidence,sample,truth):
    import numpy as np
    payload=Path(evidence['path']).read_bytes()
    require(hashlib.sha256(payload).hexdigest()==evidence['sha256'],'Saved CUDA prediction changed after freezing')
    with np.load(io.BytesIO(payload),allow_pickle=False) as saved:
        require(str(saved['name'])==sample['name'],'Saved CUDA prediction sample identity differs')
        require(np.array_equal(saved['interior_xyz'],sample['interior'][:,:3]),'Saved CUDA prediction coordinates differ')
        require(np.array_equal(saved['true_velocity'],truth),'Saved CUDA prediction truth/normalization differs')
        velocity=saved['velocity'].copy()
    require(velocity.shape==truth.shape and np.isfinite(velocity).all(),'Invalid saved CUDA velocity field')
    return velocity


def replay(plan,output,probe=False,threads=2,anchor_records=None):
    import numpy as np
    import torch
    from src.dataset import load_sample,build_tensors,relative_l2
    from src.models import build_model,forward_model
    from src.train_gen import _tensor_options
    from src.cpu_attention import cpu_attention_provenance
    require(anchor_records is not None and plan.get('preflight_binding') is not None,
            'Replay requires frozen preflight anchor records')
    binding=plan['preflight_binding'];anchor_records=anchor_records.resolve()
    require(str(anchor_records)==binding['anchor_records'] and sha(anchor_records)==binding['anchor_records_sha256'],
            'Replay anchor record file differs from frozen evidence')
    anchors=read(anchor_records)
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(threads)
    write(output/'attempt.json',{'started_utc':now(),'kind':'cpu_probe' if probe else 'all_saved_last_replay','threads':threads,'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'training_updates':0,'cpu_attention':cpu_attention_provenance(),'anchor_records_sha256':binding['anchor_records_sha256'],'protocol_sha256':json_hash(plan['protocol'])})
    records=[]; started=time.perf_counter()
    for name in (['fold0_baseline'] if probe else list(RUNS)):
        checkpoint,norm=load_saved_last(plan,name);cfg=plan['jobs'][name]['config'];options=_tensor_options(cfg)
        rows=[r for r in plan['jobs'][name]['manifest']['rows'] if r['partition']=='val']
        old_cases=read(Path(plan['runs'][name]['run_dir'])/'last_per_case_metrics.json')['val']
        require(len(rows)==len(old_cases)==18,'Validation coverage differs')
        model=None;cases=[]
        for index,(row,old_case) in enumerate(zip(rows,old_cases)):
            if probe and index>0: break
            require(row['parent_id'] not in plan['protocol']['reserved_parent_ids'],'Reserved case refused')
            sample=load_sample(row['path'],expected_sha256=row['sha256'])
            batch=build_tensors(sample,norm,device='cpu',**options)
            batch['abgatr_anchor_records']=anchors[row['case_id']]
            if model is None:
                evaluation_cfg=copy.deepcopy(cfg)
                evaluation_cfg['model']['eval_anchor_policy']=plan['protocol']['new_policy']
                model=build_model(evaluation_cfg,batch['feat'].shape[1]).to('cpu');model.load_state_dict(checkpoint['model'],strict=True);model.eval();before=state_hash(model)
                write(output/(name+'_model_provenance.json'),model.provenance())
            velocities={};durations={}
            with torch.inference_mode():
                for policy in [plan['protocol']['historical_policy'],plan['protocol']['new_policy']]:
                    model.eval_anchor_policy=policy;tick=time.perf_counter();out=forward_model(model,batch).float().numpy()
                    require(out.shape==(len(batch['feat']),5) and np.isfinite(out).all(),'Malformed or nonfinite output')
                    velocities[policy]=out[batch['interior_mask'].numpy(),:3]*batch['scales'][0];durations[policy]=time.perf_counter()-tick
            truth=batch['t_v'].numpy()[batch['interior_mask'].numpy()]*batch['scales'][0]
            old,new=[velocities[p] for p in (plan['protocol']['historical_policy'],plan['protocol']['new_policy'])]
            archived=archived_field(plan['runs'][name]['diagnostics']['predictions'][row['case_id']],sample,truth)
            field_disagreement=float(np.linalg.norm(old.astype(np.float64)-archived)/max(np.linalg.norm(archived.astype(np.float64)),1e-12))
            old_error=relative_l2(old.reshape(-1),truth.reshape(-1));new_error=relative_l2(new.reshape(-1),truth.reshape(-1))
            record={'run':name,'case_id':row['case_id'],'parent_id':row['parent_id'],'source_sha256':row['sha256'],
                    'legacy_saved_error':old_case['vel'],'legacy_replay_error':old_error,'amended_replay_error':new_error,
                    'legacy_cpu_vs_archived_cuda_prediction_disagreement':field_disagreement,
                    'prediction_disagreement':float(np.linalg.norm(new.astype(np.float64)-old)/max(np.linalg.norm(old.astype(np.float64)),1e-12)),
                    'seconds':durations,'physical_prediction_sha256':{p:array_hash(v) for p,v in velocities.items()}}
            if not math.isclose(old_error,old_case['vel'],rel_tol=plan['protocol']['legacy_saved_score_rtol'],abs_tol=plan['protocol']['legacy_saved_score_atol']):
                write(output/'failed_case.json',record)
                raise ValueError('CPU historical-policy score differs beyond frozen tolerance; do not treat amended score as a verified replay')
            if field_disagreement>plan['protocol']['legacy_saved_prediction_relative_l2_tolerance']:
                write(output/'failed_field_replay.json',record)
                raise ValueError('CPU historical-policy field differs from archived CUDA field beyond frozen tolerance')
            if probe:
                # Carry every row-aligned field, including immutable canonical
                # coordinates and source identities, with the permuted rows.
                with torch.inference_mode():
                    repeat_out=forward_model(model,batch).float().numpy()
                    repeated=repeat_out[batch['interior_mask'].numpy(),:3]*batch['scales'][0]
                    order=torch.arange(len(batch['feat'])-1,-1,-1)
                    changed={k:(v[order] if isinstance(v,torch.Tensor) and v.ndim>0 and len(v)==len(order) else v)
                             for k,v in batch.items()}
                    permuted_out=forward_model(model,changed).float()[torch.argsort(order)].numpy()
                    permuted=permuted_out[batch['interior_mask'].numpy(),:3]*batch['scales'][0]
                denom=max(float(np.linalg.norm(new.astype(np.float64))),1e-12)
                repeat_error=float(np.linalg.norm(repeated.astype(np.float64)-new)/denom)
                permutation_error=float(np.linalg.norm(permuted.astype(np.float64)-new)/denom)
                record['amended_repeat_prediction_disagreement']=repeat_error
                record['amended_reversed_rows_prediction_disagreement']=permutation_error
                require(repeat_error<=plan['protocol']['same_device_repeat_prediction_tolerance'],
                        'Amended repeat prediction exceeds frozen tolerance')
                require(permutation_error<=plan['protocol']['permutation_prediction_tolerance'],
                        'Amended row-permutation prediction exceeds frozen tolerance')
            require(state_hash(model)==before,'Replay mutated saved weights')
            cases.append(record)
            with (output/'progress.jsonl').open('a') as stream: stream.write(json.dumps(record,allow_nan=False)+'\n')
            print(json.dumps(record),flush=True)
        records.append({'run':name,'complete_fold':not probe,'cases':cases,
                        'legacy':aggregate(cases,'legacy_replay_error'),'amended':aggregate(cases,'amended_replay_error')})
    result={'status':'probe_complete' if probe else 'complete','probe':probe,'runs':records,'elapsed_seconds':time.perf_counter()-started,
            'reserved_payloads_opened':0,'training_updates':0,'anchor_records_sha256':binding['anchor_records_sha256'],
            'claim_scope':plan['protocol']['claim_scope']}
    write(output/'result.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['freeze','preflight','probe','replay'])
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frozen-plan',type=Path)
    parser.add_argument('--anchor-records',type=Path)
    parser.add_argument('--preflight-frozen-plan',type=Path)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--skip-legacy-probe',action='store_true')
    args=parser.parse_args(argv)
    require(args.threads>=1,'threads must be positive')
    if args.action=='freeze': return freeze(args.output.resolve(),args.anchor_records,args.preflight_frozen_plan)
    require(args.frozen_plan is not None,'--frozen-plan is required')
    plan=verify_frozen(args.frozen_plan)
    try:
        if args.action=='preflight': return preflight(plan,args.output.resolve(),not args.skip_legacy_probe,args.threads)
        return replay(plan,args.output.resolve(),args.action=='probe',args.threads,args.anchor_records)
    except Exception as exc:
        if args.output.is_dir() and not (args.output/'failure.json').exists():
            write(args.output/'failure.json',{'status':'failed','error':type(exc).__name__+': '+str(exc),'at_utc':now(),'reserved_payloads_opened':0})
        raise


if __name__=='__main__':
    main()
