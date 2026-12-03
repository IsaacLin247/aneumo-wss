"""Package verified training geometry and real model/CFD fields for the viewer."""
from pathlib import Path
import hashlib, json
import numpy as np
from scipy.spatial import cKDTree
import pyvista as pv

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CASES=['4698','1005','3967']

def flat(a, decimals=6): return np.round(np.asarray(a),decimals).reshape(-1).tolist()
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def inputs(case):
    if case not in CASES: raise ValueError('Unknown demonstration case')
    manifest=json.loads((ROOT/'benchmarks/parent_active_mesh_20261004/main_manifest.json').read_text())
    row=next(r for r in manifest['rows'] if r['case_id']==case)
    if row['partition']!='train': raise ValueError('Only training examples may be packaged')
    data=ROOT/f'data/ancestry30_20261004/working_set_active_mesh/{case}_m0.001.npz'
    if sha(data)!=row['sha256']: raise ValueError('Dataset fingerprint mismatch')
    with np.load(data,allow_pickle=False) as f:
        xyz=f['interior'][:,:3].copy();truth=f['interior'][:,4:7].copy()
    raw=ROOT/f'data/ancestry30_20261004/raw/{case}/VTK/m=0.001'
    wall=pv.read(raw/'wall.vtp').triangulate().clean()
    center=(np.asarray(wall.bounds)[::2]+np.asarray(wall.bounds)[1::2])/2
    scale=float(2.8/np.ptp(wall.points,axis=0).max())
    return row,xyz,truth,wall,raw,center,scale

def display_indices(xyz):
    grid=np.floor((xyz-xyz.min(0))/(np.ptp(xyz,axis=0).max()/25)).astype(int)
    return np.unique(grid,axis=0,return_index=True)[1]

def make_paths(xyz,velocity,wall,center,scale):
    """Short RK2 streamlines of an IDW-interpolated STEADY field, for display.

    Paths stop at the reconstructed closed vessel boundary. Animated dots
    indicate direction at display speed; they are not time-resolved CFD.
    """
    xyz=np.asarray(xyz,dtype=float);velocity=np.asarray(velocity,dtype=float)
    span=np.ptp(xyz,axis=0).max();step=span/155
    tree=cKDTree(xyz);ids=display_indices(xyz)
    # Same geometry-only seeds for the predicted and reference fields.
    ids=np.random.default_rng(42).choice(ids,min(170,len(ids)),replace=False)
    seeds=xyz[ids];n=len(seeds)
    def field(points):
        d,idx=tree.query(points,k=6,workers=1);weights=1/np.maximum(d,span*1e-6)**2
        v=(velocity[idx]*weights[:,:,None]).sum(1)/weights.sum(1)[:,None]
        return v,np.linalg.norm(v,axis=1),d[:,0]
    both=[]
    for direction in [-1,1]:
        pos=seeds.copy();positions=[pos.copy()]
        for _ in range(48):
            v,s,_=field(pos);mid=pos+direction*step*.5*v/np.maximum(s[:,None],1e-10)
            v,s,_=field(mid);pos=pos+direction*step*v/np.maximum(s[:,None],1e-10)
            positions.append(pos.copy())
        both.append(np.stack(positions,axis=1))
    paths=np.concatenate([both[0][:,1:][:,::-1],both[1]],axis=1)
    flattened=paths.reshape(-1,3);v,s,d=field(flattened)
    closed=wall.fill_holes(wall.length*2).clean()
    # A few source surfaces retain degenerate boundary edges. VTK's point-in-
    # surface test is used as a display clipping aid, not a physical result.
    inside=pv.PolyData(flattened).select_enclosed_points(closed,tolerance=1e-7,check_surface=False)['SelectedPoints'].astype(bool)
    valid=(inside & (d<span*.025) & (s>1e-7)).reshape(n,-1)
    speed=s.reshape(n,-1);all_pos=[];all_speed=[];offsets=[0]
    for i in range(n):
        left=right=48
        if not valid[i,48]:continue
        while left>0 and valid[i,left-1]:left-=1
        while right<96 and valid[i,right+1]:right+=1
        if right-left<9:continue
        all_pos.extend((paths[i,left:right+1]-center)*scale)
        all_speed.extend(speed[i,left:right+1]);offsets.append(len(all_pos))
    return {'positions':flat(all_pos),'speed':flat(all_speed),'offsets':offsets}

def field_data(case,velocity):
    row,xyz,truth,wall,raw,center,scale=inputs(case)
    if velocity.shape!=truth.shape or not np.isfinite(velocity).all():raise ValueError('Invalid field')
    idx=display_indices(xyz)
    return {'velocity':flat(velocity[idx]),'speed':flat(np.linalg.norm(velocity[idx],axis=1)),
            'error':flat(np.linalg.norm(velocity[idx]-truth[idx],axis=1)),
            'relative_l2':float(np.linalg.norm(velocity.astype(float)-truth)/np.linalg.norm(truth.astype(float))),
            'paths':make_paths(xyz,velocity,wall,center,scale)}

def build():
    cases=[];provenance=[]
    for case in CASES:
        row,xyz,truth,wall,raw,center,scale=inputs(case)
        predfile=ROOT/f'runs/parent_followup_20261008/geometry_replay_20261008/{case}/candidate_baseline.npz'
        with np.load(predfile,allow_pickle=False) as f:
            pred=f['velocity'].copy()
            if not np.array_equal(f['query_new_to_original'],np.arange(len(xyz))):raise ValueError('Prediction alignment changed')
            if not np.allclose(f['true_velocity'],truth,rtol=1e-6,atol=1e-8):raise ValueError('Reference alignment changed')
        idx=display_indices(xyz)
        surface=wall.decimate_pro(.45,preserve_topology=True).triangulate()
        inlet=pv.read(raw/'inlet.vtp').triangulate().clean()
        pd=field_data(case,pred)
        max_speed=max(float(np.linalg.norm(pred,axis=1).max()),float(np.linalg.norm(truth,axis=1).max()))
        cases.append({'id':case,'parent':row['parent_id'],'partition':'training','points':len(xyz),'display_points':len(idx),
            'positions':flat((xyz[idx]-center)*scale),'surface':{'positions':flat((surface.points-center)*scale),'indices':surface.faces.reshape(-1,4)[:,1:].reshape(-1).tolist()},
            'inlet':{'positions':flat((inlet.points-center)*scale),'indices':inlet.faces.reshape(-1,4)[:,1:].reshape(-1).tolist()},
            'predicted':pd,'reference':{'speed':flat(np.linalg.norm(truth[idx],axis=1)),'velocity':flat(truth[idx]),'paths':make_paths(xyz,truth,wall,center,scale)},
            'speed_max':max_speed,'error_max':float(np.linalg.norm(pred-truth,axis=1).max()),'condition':'0.001 kg/s','normalization':{'center':center.tolist(),'scale':scale}})
        provenance.append({'case':case,'parent':row['parent_id'],'partition':'training','dataset_sha256':row['sha256'],'prediction_sha256':sha(predfile),
            'wall_sha256':sha(raw/'wall.vtp'),'prediction_source':str(predfile.relative_to(ROOT)),'relative_l2':pd['relative_l2']})
        print(case,'packaged',len(idx),'display points',len(pd['paths']['offsets'])-1,'prediction streamlines',flush=True)
    payload={'cases':cases,'model':'AB-GATr local adapter','prediction_date':'2026-10-08','units':'m/s',
             'scope':'Three previously used training examples. Visual demonstration, not held-out performance.',
             'animation':'Streamlines interpolate a steady velocity field. Moving dots illustrate direction, not pulsatile flow or calibrated particle time.'}
    (HERE/'data/cases.json').write_text(json.dumps(payload,separators=(',',':'),allow_nan=False))
    (HERE/'web/data.js').write_text('window.ANEUMO_DATA='+json.dumps(payload,separators=(',',':'),allow_nan=False)+';\n')
    (HERE/'data/provenance.json').write_text(json.dumps({'cases':provenance,'scope':payload['scope'],'animation':payload['animation'],
        'visualization':{'surface':'Topology-preserving decimation, 45 percent reduction','samples':'One source point per occupied Cartesian cell, 25 cells across longest dimension',
                         'streamlines':'170 geometry-only seeds; IDW of 6 neighbors; normalized RK2 steps; VTK vessel clipping; no new physics simulation'}},indent=2)+'\n')

if __name__=='__main__':build()
