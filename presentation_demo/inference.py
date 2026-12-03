"""Run the existing frozen AB-GATr checkpoint, without training or target inputs."""
from pathlib import Path
import argparse, copy, hashlib, json, os, sys, time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = {'4698', '1005', '3967'}
CHECKPOINT = ROOT/'runs/parent_followup_20261007/pooling_checkpoints/confirm_seed2345_nearest/best.pt'
EXPECTED_CHECKPOINT = 'a64d1f3518ca73555052f7b83e68947407e2808928d1a2e2e3b9f6ab4c0f153b'

def phase(value):
    print(json.dumps({'phase':value}), flush=True)

def run(case, output):
    if case not in CASES: raise ValueError('Only the three approved training examples are available')
    started=time.perf_counter()
    import numpy as np
    import torch
    from src.dataset import load_sample, build_tensors
    from src.models import build_model, forward_model
    from src.train_gen import _tensor_options
    from scripts.evaluate_benchmark import _restore_normalizer
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    phase('Checking the checkpoint and training-case identity')
    manifest=json.loads((ROOT/'benchmarks/parent_active_mesh_20261004/main_manifest.json').read_text())
    row=next(r for r in manifest['rows'] if r['case_id']==case)
    if row['partition']!='train': raise ValueError('Presentation demo refuses non-training examples')
    if hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()!=EXPECTED_CHECKPOINT:
        raise ValueError('Checkpoint identity changed')
    checkpoint=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
    cfg=copy.deepcopy(checkpoint['cfg']); cfg['model']['eval_anchor_policy']='geometry_fps'
    cfg['model']['cpu_dense_attention']=True
    norm=_restore_normalizer(checkpoint)
    sample=load_sample(ROOT/f'data/ancestry30_20261004/working_set_active_mesh/{case}_m0.001.npz',expected_sha256=row['sha256'])
    # Remove solution labels BEFORE feature construction. The prescribed inlet
    # velocity is a boundary condition and remains an input. No target vector,
    # pressure or WSS field can enter inference through this sample.
    for region in ('interior','wall','outlet'): sample[region][:,3:]=0
    sample['wall_wss'][:]=0
    phase('Building geometry and boundary-condition features')
    batch=build_tensors(sample,norm,device='cpu',**_tensor_options(cfg))
    for key in list(batch):
        if key.startswith('t_'): del batch[key]
    model=build_model(cfg,batch['feat'].shape[1]).to('cpu').eval()
    model.load_state_dict(checkpoint['model'],strict=True)
    phase('Running AB-GATr on the full point cloud')
    tick=time.perf_counter()
    with torch.inference_mode():
        field=forward_model(model,batch).float().numpy()
    forward_seconds=time.perf_counter()-tick
    velocity=field[batch['interior_mask'].numpy(),:3]*batch['scales'][0]
    if velocity.shape!=(len(sample['interior']),3) or not np.isfinite(velocity).all():
        raise ValueError('Invalid prediction field')
    # Archive comparison is a replay check AFTER inference, never model input.
    saved_path=ROOT/f'runs/parent_followup_20261008/geometry_replay_20261008/{case}/candidate_baseline.npz'
    with np.load(saved_path,allow_pickle=False) as f: saved=f['velocity'].copy()
    disagreement=float(np.linalg.norm(velocity.astype('float64')-saved)/max(np.linalg.norm(saved.astype('float64')),1e-12))
    if disagreement>1e-5: raise ValueError(f'Fresh prediction did not reproduce the saved field: {disagreement}')
    np.savez_compressed(output,velocity=velocity)
    meta={'case':case,'parent':row['parent_id'],'partition':'training','device':'CPU','threads':torch.get_num_threads(),
          'model':'AB-GATr local adapter','checkpoint_sha256':EXPECTED_CHECKPOINT,'source_sha256':row['sha256'],
          'full_field_points':len(velocity),'forward_seconds':forward_seconds,'worker_seconds':time.perf_counter()-started,
          'relative_disagreement_with_archive':disagreement,'targets_removed_before_features':True,'training_updates':0,
          'anchor_policy':'geometry_fps','pooling_policy':'nearest32_radius'}
    Path(output).with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
    phase('Prediction complete')
    print(json.dumps(meta),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--case',choices=sorted(CASES),required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();run(args.case,args.output)
