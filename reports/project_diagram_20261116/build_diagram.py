"""Word-free geometry -> neural surrogate -> predicted velocity schematic."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pyvista as pv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT/'data/ancestry30_20261004/working_set_active_mesh/4698_m0.001.npz'
RAW = ROOT/'data/ancestry30_20261004/raw/4698/VTK/m=0.001'
PRED = ROOT/'runs/parent_followup_20261008/geometry_replay_20261008/4698/candidate_baseline.npz'

with np.load(DATA) as f:
    xyz = f['interior'][:, :3].copy()
    truth = f['interior'][:, 4:7].copy()
    inlet_velocity = f['inlet'][:, 4:7].mean(axis=0)
    assert str(f['parent_id']) == '258'
with np.load(PRED) as f:
    velocity = f['velocity'].copy()
    assert np.array_equal(f['query_new_to_original'], np.arange(len(xyz)))
    assert np.allclose(f['true_velocity'], truth, rtol=1e-6, atol=1e-8)
assert xyz.shape == velocity.shape and np.isfinite(velocity).all()
wall = pv.read(RAW/'wall.vtp')
inlet = pv.read(RAW/'inlet.vtp')
speed = np.linalg.norm(velocity, axis=1)
span = np.ptp(xyz, axis=0).max()
vmax = float(speed.max())

def render_input():
    p = pv.Plotter(off_screen=True, window_size=(1500, 1600))
    p.set_background('white')
    p.add_mesh(wall, color='#348E99', smooth_shading=True)
    p.add_mesh(inlet, color='#D59D45', smooth_shading=True)
    p.camera_position = 'iso'
    p.camera.zoom(1.12)
    camera = p.camera_position
    p.enable_anti_aliasing('ssaa')
    result = p.screenshot(OUT/'vessel_geometry.png', transparent_background=True, return_img=True)
    p.close()
    return result, camera

def render_prediction(camera):
    p = pv.Plotter(off_screen=True, window_size=(1500, 1600))
    p.set_background('white')
    p.add_mesh(wall, color='#8499A1', opacity=.09, smooth_shading=True)
    # A geometry-stratified subset reduces occlusion. All displayed vectors are
    # saved model outputs, not fitted streamlines or CFD reference values.
    grid = np.floor((xyz-xyz.min(axis=0))/(span/23)).astype(np.int64)
    _, chosen = np.unique(grid, axis=0, return_index=True)
    chosen = chosen[speed[chosen] > .025*vmax]
    cloud = pv.PolyData(xyz[chosen])
    cloud['velocity'] = velocity[chosen]
    cloud['speed'] = speed[chosen]
    glyph = cloud.glyph(orient='velocity', scale='speed', factor=span*.075/vmax,
        geom=pv.Arrow(tip_length=.32, tip_radius=.11, shaft_radius=.033,
                      shaft_resolution=10, tip_resolution=10))
    p.add_mesh(glyph, scalars='speed', cmap='viridis', clim=(0,vmax),
               show_scalar_bar=False, smooth_shading=True)
    p.camera_position = camera
    p.enable_anti_aliasing('ssaa')
    result = p.screenshot(OUT/'predicted_velocity.png', transparent_background=True, return_img=True)
    p.close()
    return result, chosen

def compose(left, right):
    fig = plt.figure(figsize=(13.5, 5.0), facecolor='white')
    for pos, picture in [([.005,.015,.34,.97], left), ([.655,.015,.34,.97], right)]:
        ax = fig.add_axes(pos)
        ax.imshow(picture)
        ax.axis('off')
    # The middle icon denotes a learned model; it is not an architecture diagram.
    ax = fig.add_axes([.405,.25,.19,.50])
    ax.set(xlim=(0,1), ylim=(0,1), aspect='equal')
    ax.axis('off')
    columns = [np.column_stack([np.full(n,x), np.linspace(.12,.88,n)])
               for x,n in zip([.08,.36,.64,.92],[3,5,5,3])]
    for left_col,right_col in zip(columns[:-1],columns[1:]):
        for a in left_col:
            for b in right_col:
                ax.plot([a[0],b[0]],[a[1],b[1]], color='#AEBBC3', lw=.85, alpha=.72, zorder=1)
    for col in columns:
        for x,y in col:
            ax.add_patch(Circle((x,y), .030, facecolor='white', edgecolor='#34576C', lw=1.8, zorder=3))
    for start,end in [((.338,.50),(.395,.50)),((.605,.50),(.662,.50))]:
        fig.add_artist(FancyArrowPatch(start,end,transform=fig.transFigure,
            arrowstyle='-|>', mutation_scale=25, linewidth=2.0, color='#50616D'))
    assert not fig.texts and all(not a.texts for a in fig.axes)
    fig.savefig(OUT/'hemodynamics_prediction_diagram.png', dpi=300, facecolor='white')
    fig.savefig(OUT/'hemodynamics_prediction_diagram_transparent.png', dpi=300, transparent=True)
    fig.savefig(OUT/'hemodynamics_prediction_diagram.svg', transparent=True)
    fig.savefig(OUT/'hemodynamics_prediction_diagram.pdf', transparent=True)
    plt.close(fig)

left,camera=render_input()
right,chosen=render_prediction(camera)
compose(left,right)
notes={
 'case':'4698', 'parent':'258', 'partition':'training',
 'flow':'Saved predicted velocity vectors, geometry-anchor replay candidate baseline, October 8, 2026.',
 'model_symbol':'Generic neural-network symbol, not the exact AB-GATr architecture.',
 'velocity_units':'m/s', 'colors':'Viridis, linear in predicted speed, 0 to saved-field maximum.',
 'speed_max_mps':vmax, 'displayed_vectors':len(chosen), 'field_point_count':len(xyz),
 'sampling':'One source row per occupied Cartesian display cell; omit speeds below 2.5% of maximum to limit clutter.',
 'arrows':'Saved velocity directions; glyph length proportional to speed.',
 'scope':'Illustrative diagram for one training case; not a new validation result or WSS prediction.',
 'text_labels':0, 'new_model_evaluations':0,
 'inputs':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
           for p in [DATA,PRED,RAW/'wall.vtp',RAW/'inlet.vtp']}}
(OUT/'figure_provenance.json').write_text(json.dumps(notes,indent=2)+'\n')
print(json.dumps({'output':str(OUT/'hemodynamics_prediction_diagram.png'),
                  'displayed_vectors':len(chosen),'text_labels':0},indent=2))
