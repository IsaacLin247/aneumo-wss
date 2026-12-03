"""Build a short illustrated retrospective from saved experiments; no training."""
from pathlib import Path
import json
import hashlib
import textwrap
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import pyvista as pv
from PIL import Image
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
FIG.mkdir(exist_ok=True)
NAVY, TEAL, BLUE = '#17324D', '#087F8C', '#537BB4'
ORANGE, RED, GRAY, LIGHT = '#D18B32', '#BA514C', '#617182', '#EDF3F6'
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':13,
    'axes.labelcolor':NAVY, 'text.color':NAVY, 'xtick.color':GRAY,
    'ytick.color':GRAY, 'axes.spines.top':False, 'axes.spines.right':False,
    'axes.spines.left':False, 'axes.edgecolor':'#C9D4DD', 'savefig.facecolor':'white'})

SOURCES = {
 'comparison':'runs/parent_final_20261006/analysis/summary.json',
 'attribution':'runs/parent_followup_20261007/matched_lr_snapshot/summary.json',
 'global':'runs/parent_followup_20261008/completion_snapshot/summary_global.json',
 'inlet':'runs/parent_followup_20261008/completion_snapshot/summary_persample.json',
 'split':'benchmarks/ancestry_recovery_20261004/parent_split_18_6_6.json',
 'record':'benchmarks/PARENT_EXPERIMENT_20261004.md',
 'geometry':'data/ancestry30_20261004/raw/4698/VTK/m=0.001/wall.vtp',
 'flow':'data/ancestry30_20261004/working_set_active_mesh/4698_m0.001.npz',
}
def read(key): return json.loads((ROOT/SOURCES[key]).read_text())
comparison, attribution, global_result, inlet_result = [read(k) for k in ['comparison','attribution','global','inlet']]
assert all(x['test_evaluations']==0 for x in [comparison,attribution,global_result,inlet_result])
assert '258' in read('split')['train']

def blank(w=10,h=3):
    fig,ax=plt.subplots(figsize=(w,h)); ax.set(xlim=(0,10),ylim=(0,h)); ax.axis('off')
    fig.subplots_adjust(0,0,1,1)
    return fig,ax

def save(fig,name):
    path=FIG/(name+'.png'); fig.savefig(path,dpi=220); fig.savefig(FIG/(name+'.svg'))
    plt.close(fig); return path

def box(ax,x,y,w,h,title,body='',color=TEAL,fs=15):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.025,rounding_size=0.10',
        facecolor=LIGHT,edgecolor='#D6E1E8',lw=1))
    ax.text(x+w/2,y+h*.70,title,ha='center',va='center',fontsize=fs,fontweight='bold',color=color)
    if body: ax.text(x+w/2,y+h*.30,body,ha='center',va='center',fontsize=12,linespacing=1.45)

def arrow(ax,a,b,color=GRAY,lw=2):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=16,lw=lw,color=color))

def decorate(ax,ylabel=None):
    ax.set_axisbelow(True); ax.grid(axis='y',color='#E6EDF1',lw=.8)
    ax.tick_params(axis='both',length=0,pad=8)
    if ylabel: ax.set_ylabel(ylabel,fontsize=12)

def render_geometry(case=4698,field=False):
    p=pv.Plotter(off_screen=True,window_size=(1200,950))
    p.set_background('white')
    wall=pv.read(ROOT/f'data/ancestry30_20261004/raw/{case}/VTK/m=0.001/wall.vtp')
    if field:
        with np.load(ROOT/f'data/ancestry30_20261004/working_set_active_mesh/{case}_m0.001.npz') as d:
            pts=d['interior']; speed=np.linalg.norm(pts[:,4:7],axis=1)
        cloud=pv.PolyData(pts[:,:3]); cloud['speed']=speed
        p.add_mesh(cloud,scalars='speed',cmap='viridis',clim=(0,float(speed.max())),
                   point_size=5,render_points_as_spheres=True,show_scalar_bar=False)
        vmax=float(speed.max())
    else:
        p.add_mesh(wall,color='#359EAB',smooth_shading=True)
        inlet=pv.read(ROOT/f'data/ancestry30_20261004/raw/{case}/VTK/m=0.001/inlet.vtp')
        p.add_mesh(inlet,color=ORANGE,smooth_shading=True)
        vmax=None
    p.camera_position='iso'; p.camera.zoom(1.12)
    arr=p.screenshot(return_img=True); p.close()
    return arr,vmax

def overview_mesh():
    geom,_=render_geometry(); flow,vmax=render_geometry(field=True)
    fig=plt.figure(figsize=(10,4.25))
    for rect,im,title in [([.00,.22,.47,.68],geom,'INPUT  ·  vessel shape'),
                         ([.49,.22,.47,.68],flow,'REFERENCE  ·  simulated speed')]:
        ax=fig.add_axes(rect);ax.imshow(im);ax.axis('off');ax.set_title(title,fontsize=15,fontweight='bold')
    cax=fig.add_axes([.58,.145,.29,.025])
    cb=fig.colorbar(ScalarMappable(norm=Normalize(0,vmax),cmap='viridis'),cax=cax,orientation='horizontal')
    cb.set_label('CFD speed (m/s)',fontsize=11);cb.ax.tick_params(labelsize=10)
    fig.text(.235,.095,'Amber surface = inlet',ha='center',fontsize=11,color=GRAY)
    fig.text(.5,.005,'Actual dataset rendering · training case 4698, parent 258 · right panel is CFD reference, not a model prediction',
             ha='center',fontsize=10,color=GRAY)
    return save(fig,'00a_actual_geometry_and_CFD')

def overview_flow():
    fig,ax=blank(h=3.0)
    box(ax,.05,1.58,2.5,1.05,'KNOWN INPUTS','Shape + boundary locations\nPrescribed inlet flow')
    box(ax,3.25,1.58,2.5,1.05,'LEARNED MODEL','Predict a velocity vector\nat each interior point')
    box(ax,6.45,1.58,3.5,1.05,'CHECK TRANSFER','Compare with CFD on\nunseen source anatomies')
    arrow(ax,(2.6,2.1),(3.2,2.1));arrow(ax,(5.8,2.1),(6.4,2.1))
    box(ax,.05,.16,4.7,.97,'CURRENT STUDY','Steady velocity · one mass-flow condition\nCFD supervision; no physics-loss term',fs=14)
    box(ax,5.2,.16,4.75,.97,'LATER AIM: WALL SHEAR STRESS','Frictional stress at the vessel wall\nNeeds independently validated WSS references',color=ORANGE,fs=14)
    ax.text(5,2.91,'Research question: can reliable geometry learning improve transfer to new anatomies?',
            ha='center',va='top',fontsize=13,fontweight='bold')
    return save(fig,'00b_project_workflow')

def split_figure():
    fig,ax=blank(h=2.55)
    groups=[(18,'TRAIN','54 geometries',TEAL,.1,5.55),(6,'VALIDATION','18 geometries',BLUE,5.95,1.9),
            (6,'RESERVED TEST','18 geometries',GRAY,8.1,1.8)]
    for n,label,sub,color,x,w in groups:
        ax.text(x+w/2,2.36,label,ha='center',fontsize=12,fontweight='bold',color=color)
        cols=9 if n==18 else 3
        for i in range(n):
            xx=x+(i%cols+.5)*w/cols; yy=1.67-(i//cols)*.49
            ax.add_patch(FancyBboxPatch((xx-.21,yy-.16),.42,.32,boxstyle='round,pad=.025',facecolor=LIGHT,edgecolor=color,lw=1))
            for j in range(3): ax.add_patch(Circle((xx+(j-1)*.11,yy),.036,color=color))
        ax.text(x+w/2,.62,f'{n} parents\n{sub}',ha='center',fontsize=10.5,fontweight='bold',linespacing=1.4)
    ax.text(5,.12,'One outlined box = one source anatomy (“parent”); three dots = its related shape variants.',ha='center',fontsize=11,color=GRAY)
    return save(fig,'01a_parent_exclusive_split')

def comparison_chart():
    fig,ax=plt.subplots(figsize=(10,4.6));fig.subplots_adjust(left=.30,right=.96,bottom=.23,top=.81)
    keys=['abgatr','full_fixed','control']; labs=['AB-GATr + local adapter','Transolver: full context','Transolver: sampled context']
    vals=[comparison['confirmation'][k]['selected_parent_macro'] for k in keys]
    means=[100*v['mean'] for v in vals];sd=[100*v['sample_sd'] for v in vals]
    means.append(100*comparison['jobs'][0]['selected_parent_macro']);sd.append(0);labs.append('Geometry retrieval')
    yy=np.arange(4)
    ax.barh(yy,means,color=[TEAL,BLUE,'#8CA8C9','#BAC6CF'],height=.58)
    ax.errorbar(means[:3],yy[:3],xerr=sd[:3],fmt='none',ecolor=NAVY,capsize=4,lw=1.5)
    for y,m,s in zip(yy,means,sd):ax.text(m+s+2,y,f'{m:.2f}%',va='center',fontweight='bold',fontsize=13)
    ax.axvline(100,color=ORANGE,lw=1.6,ls='--')
    ax.set_yticks(yy,labs);ax.invert_yaxis();ax.set_xlim(0,143);ax.set_xlabel('Validation velocity error (%)  ·  lower is better',fontsize=12)
    ax.grid(axis='x',color='#E6EDF1');ax.set_axisbelow(True);ax.tick_params(length=0)
    fig.suptitle('Which reference model transferred best?',x=.04,ha='left',fontsize=18,fontweight='bold')
    fig.text(.04,.87,'Selected checkpoints · six validation parents · neural bars: mean ± SD across three seeds',fontsize=11,color=GRAY)
    fig.text(.5,.025,'Dashed line: predicting zero velocity gives 100% error.',ha='center',fontsize=11,color=ORANGE)
    return save(fig,'01b_model_comparison')

def diversity_design():
    fig,ax=blank(h=2.8)
    ax.text(2.4,2.57,'18 parents × 1 variant',ha='center',fontsize=19,fontweight='bold',color=TEAL)
    ax.text(7.6,2.57,'6 parents × 3 variants',ha='center',fontsize=19,fontweight='bold',color=ORANGE)
    colors=plt.cm.tab20(np.linspace(0,1,18))
    for i in range(18):
        x=.42+(i%9)*.47;y=1.84-(i//9)*.60
        ax.add_patch(FancyBboxPatch((x-.16,y-.18),.32,.36,boxstyle='round,pad=.03',facecolor=LIGHT,edgecolor=colors[i],lw=2))
        ax.add_patch(Circle((x,y),.07,color=colors[i]))
    for i in range(6):
        x=6.02+(i%3)*1.35;y=1.84-(i//3)*.60
        ax.add_patch(FancyBboxPatch((x-.43,y-.18),.86,.36,boxstyle='round,pad=.03',facecolor=LIGHT,edgecolor=colors[i],lw=2))
        for j in range(3):ax.add_patch(Circle((x+(j-1)*.24,y),.07,color=colors[i]))
    ax.text(5,1.5,'vs.',ha='center',fontsize=16,color=GRAY)
    ax.text(5,.55,'SAME BUDGET: 18 training geometries · 2,250 updates · same validation parents',ha='center',fontsize=13,fontweight='bold')
    ax.text(5,.13,'Schematic: each box is a source anatomy; each dot is a variant. Three paired subset draws; one training seed.',ha='center',fontsize=10.5,color=GRAY)
    return save(fig,'02a_parents_versus_variants_design')

def diversity_chart():
    d=comparison['diversity']['summaries']
    a=np.array(d['narrow']['last_parent_macro']['values'])*100;b=np.array(d['wide']['last_parent_macro']['values'])*100
    fig,ax=plt.subplots(figsize=(10,4.4));fig.subplots_adjust(left=.13,right=.91,bottom=.20,top=.78)
    for i,(v,w) in enumerate(zip(a,b)):
        ax.plot([0,1],[v,w],color='#9FAFBD',lw=2,zorder=1)
        ax.scatter([0,1],[v,w],c=[ORANGE,TEAL],s=85,zorder=3)
        ax.text(-.06,v,f'Draw {i+1}',ha='right',va='center',fontsize=11,color=GRAY)
    ax.text(1.25,76.6,f'{a.mean()-b.mean():.2f} points\nlower mean error',ha='center',va='center',fontsize=13,color=TEAL,fontweight='bold')
    ax.scatter([0,1],[a.mean(),b.mean()],s=180,marker='D',c=[NAVY,NAVY],edgecolors='white',zorder=4)
    ax.text(0,81,f'Mean {a.mean():.2f}%',ha='center',fontweight='bold',fontsize=16)
    ax.text(1,81,f'Mean {b.mean():.2f}%',ha='center',fontweight='bold',fontsize=16,color=TEAL)
    ax.set(xlim=(-.3,1.5),ylim=(65,83),xticks=[0,1],xticklabels=['More related variants\n6 parents × 3','More source anatomies\n18 parents × 1'])
    decorate(ax,'Final validation velocity error (%)')
    fig.suptitle('More anatomies won in all three pilot draws',x=.04,ha='left',fontsize=18,fontweight='bold')
    fig.text(.04,.86,'Connected dots = paired subset draws; diamonds = means. Vertical axis is zoomed.',fontsize=11,color=GRAY)
    return save(fig,'02b_diversity_pilot_results')

def pooling_diagram():
    fig,axes=plt.subplots(1,4,figsize=(10,3.9));fig.subplots_adjust(left=.01,right=.99,bottom=.25,top=.76,wspace=.13)
    points=np.array([[-.3,.25],[.20,.3],[.3,-.18],[-.66,-.45],[.74,.42],[-.73,.55]])
    titles=['Old rule / order 1','Old rule / order 2','Nearest / order 1','Nearest / order 2']
    selections=[[0,1,2],[5,4,3],[0,1,2],[0,1,2]]
    for ax,ttl,sel in zip(axes,titles,selections):
        ax.set(xlim=(-1.05,1.05),ylim=(-1.05,1.05),aspect='equal');ax.axis('off')
        ax.add_patch(Circle((0,0),.97,fill=False,ls='--',ec='#BCCBD5'))
        color=RED if ttl.startswith('Old') else TEAL
        for j,(x,y) in enumerate(points):
            if j in sel:ax.plot([0,x],[0,y],color=color,lw=2.5,zorder=1)
            ax.scatter(x,y,s=80,color=color if j in sel else '#CCD7DF',zorder=2)
            ax.text(x,y+.10,'ABCDEF'[j],ha='center',fontsize=11)
        ax.scatter(0,0,s=95,marker='s',color=NAVY,zorder=3)
        ax.set_title(ttl,fontsize=12,fontweight='bold',color=color)
    fig.text(.25,.16,'Same physical anchors → different connections',ha='center',color=RED,fontsize=12,fontweight='bold')
    fig.text(.75,.16,'Same physical anchors → same connections',ha='center',color=TEAL,fontsize=12,fontweight='bold')
    fig.suptitle('Fix which anchors connect to each surface point',x=.03,ha='left',fontsize=18,fontweight='bold')
    fig.text(.03,.86,'Square = surface point; circles = eligible anchors; lines = selected pooling connections.',fontsize=11,color=GRAY)
    fig.text(.5,.035,'Illustration uses a cap of 3. Actual repair selects the nearest 32 within the radius and includes exact cutoff ties.',ha='center',fontsize=10.5,color=GRAY)
    return save(fig,'03a_pooling_neighborhood_repair')

def diagnostic_values(folder,key='permutations',sub=None):
    vals=[]
    for case in [1005,3967,4698]:
        path=ROOT/f'{folder}/{case}/summary.json'
        for row in json.loads(path.read_text())[key]:
            if row.get('kind')=='identity':continue
            v=row[sub] if sub else row
            vals.append(v['relative_prediction_disagreement']*100)
    return np.array(vals)

def stability_chart(name,a,b,labels,note,threshold=False):
    fig,ax=plt.subplots(figsize=(10,3.0));fig.subplots_adjust(left=.23,right=.96,bottom=.25,top=.75)
    for i,(v,color) in enumerate([(a,RED),(b,TEAL)]):
        ax.scatter(v,np.full(len(v),1-i)+np.linspace(-.12,.12,len(v)),s=35,color=color,alpha=.8,zorder=3)
    ax.set_xscale('log');ax.set_xlim(1e-6,100);ax.set_ylim(-.45,1.55)
    ax.set_yticks([1,0],labels,fontsize=11);ax.set_xticks([1e-6,1e-4,.01,1,100],['0.000001','0.0001','0.01','1','100'])
    ax.grid(axis='x',color='#E6EDF1');ax.tick_params(length=0)
    ax.set_xlabel('Prediction change after reordering (%) · logarithmic scale',fontsize=11)
    ax.text(min(a)*.9,1.38,f'{min(a):.2f}–{max(a):.2f}%',fontsize=12,fontweight='bold',color=RED)
    ax.text(min(b)*.9,.38,f'Max {max(b):.7f}%',fontsize=12,fontweight='bold',color=TEAL)
    if threshold:ax.axvline(.001,color=GRAY,ls='--',lw=1);ax.text(.001,-.38,'Replay limit',ha='center',fontsize=9,color=GRAY)
    fig.text(.02,.94,'Measured stability with model weights held fixed',fontsize=16,fontweight='bold')
    fig.text(.02,.83,note,fontsize=10.5,color=GRAY)
    return save(fig,name)

def lr_design():
    fig,ax=blank(h=2.1)
    for x,t,b,c in [(.05,'A · ORIGINAL','Old pooling\nLearning rate 0.0001',GRAY),(3.45,'B · RATE ONLY','Old pooling\nLearning rate 0.0003',BLUE),(6.85,'C · POOLING CHANGE','Nearest pooling\nLearning rate 0.0003',TEAL)]:
        box(ax,x,.4,3.05,1.3,t,b,color=c,fs=14)
    arrow(ax,(3.12,1.05),(3.4,1.05));arrow(ax,(6.52,1.05),(6.8,1.05))
    ax.text(5,.05,'Same three seeds, data, supervision schedule and 6,750-update budget.',ha='center',fontsize=11,color=GRAY)
    return save(fig,'04a_matched_learning_rate_design')

def attribution_chart():
    keys=['upstream_lr0.0001','upstream_lr0.0003','nearest_lr0.0003']
    vals=[attribution['confirmation'][k]['selected_parent_macro'] for k in keys]
    means=np.array([v['mean']*100 for v in vals]); sds=np.array([v['sample_sd']*100 for v in vals])
    fig,ax=plt.subplots(figsize=(10,4.6));fig.subplots_adjust(left=.11,right=.97,bottom=.18,top=.79)
    ax.bar(range(3),means,color=[GRAY,BLUE,TEAL],width=.57,zorder=2)
    ax.errorbar(range(3),means,yerr=sds,fmt='none',ecolor=NAVY,capsize=5,zorder=3)
    for i,m in enumerate(means):ax.text(i,m+sds[i]+2.3,f'{m:.2f}%',ha='center',fontsize=18,fontweight='bold')
    ax.set(ylim=(0,78),xticks=[0,1,2],xticklabels=['A · Original','B · Rate only','C · Nearest pooling'])
    decorate(ax,'Selected validation velocity error (%)')
    fig.suptitle('How much improvement came from each change?',x=.03,ha='left',fontsize=18,fontweight='bold')
    fig.text(.03,.89,f'A → B: {means[0]-means[1]:.2f} percentage points from rate     B → C: {means[1]-means[2]:.2f} points from pooling',fontsize=13,color=TEAL,fontweight='bold')
    fig.text(.5,.025,'Mean ± SD across three seeds · six validation parents · lower is better',ha='center',fontsize=11,color=GRAY)
    return save(fig,'04b_learning_rate_attribution')

def anchor_diagram():
    fig,ax=blank(h=3.6)
    ax.text(.1,3.34,'Same geometry. Different row order. Different selected physical points.',fontsize=17,fontweight='bold')
    for yy,order,label in [(2.45,list('ABCD'),'Original rows'),(1.25,list('BADC'),'Shuffled rows')]:
        ax.text(.1,yy,label,fontsize=13,fontweight='bold',va='center')
        for j,letter in enumerate(order):
            xx=2.5+j*.85
            fc=ORANGE if j in [0,2] else LIGHT
            ax.add_patch(FancyBboxPatch((xx-.32,yy-.31),.64,.62,boxstyle='round,pad=.03',facecolor=fc,edgecolor='white'))
            ax.text(xx,yy,letter,ha='center',va='center',fontsize=20,fontweight='bold',color='white' if j in [0,2] else NAVY)
            ax.text(xx,yy-.49,f'row {j}',ha='center',fontsize=10,color=GRAY)
        arrow(ax,(5.65,yy),(6.35,yy),ORANGE)
        ax.text(6.55,yy,f'Anchors: {order[0]} + {order[2]}',fontsize=17,fontweight='bold',va='center',color=ORANGE)
    ax.text(5,.24,'Control: remap the SAME physical anchors after shuffling, then realign predictions before comparing.',ha='center',fontsize=11,color=TEAL,fontweight='bold')
    ax.text(5,2.98,'Illustration: always select array rows 0 and 2. Letters denote physical mesh points.',ha='center',fontsize=11,color=GRAY)
    return save(fig,'05a_mesh_row_anchor_problem')

def normalization_diagram():
    fig,ax=blank(h=2.7)
    box(ax,.15,.55,4.45,1.65,'GLOBAL SCALING','Training target: v / S\nS = one scale fitted on training data\nRestore units: prediction × S',color=TEAL,fs=17)
    box(ax,5.4,.55,4.45,1.65,'INLET-SPEED SCALING','Training target: v / U\nU = each geometry’s known inlet speed\nRestore units: prediction × U',color=ORANGE,fs=17)
    ax.text(5,.13,'Both use the same physical velocity reference. Inlet scaling changes how training errors are weighted.',ha='center',fontsize=11,color=GRAY)
    return save(fig,'06a_normalization_design')

def normalization_chart():
    a=np.array(global_result['confirmation']['selected_parent_macro']['values'])*100
    b=np.array(inlet_result['confirmation']['selected_parent_macro']['values'])*100
    fig=plt.figure(figsize=(10,4.5));ax=fig.add_axes([.10,.22,.52,.59])
    for i,(v,w) in enumerate(zip(a,b)):
        ax.plot([0,1],[v,w],color=TEAL if w<v else RED,lw=2,alpha=.75)
        ax.scatter([0,1],[v,w],c=[TEAL,ORANGE],s=70,zorder=3)
    ax.scatter([0,1],[a.mean(),b.mean()],c=NAVY,marker='D',s=160,zorder=4)
    ax.set(xlim=(-.25,1.25),ylim=(51,62.5),xticks=[0,1],xticklabels=['Global scaling','Inlet-speed scaling'])
    decorate(ax,'Selected validation error (%)')
    for i,m in enumerate([a.mean(),b.mean()]):ax.text(i,61.2,f'{m:.2f}%',ha='center',fontsize=17,fontweight='bold')
    info=fig.add_axes([.70,.20,.29,.62]);info.set(xlim=(0,3),ylim=(0,3));info.axis('off')
    info.text(1.5,2.55,'1 of 3',ha='center',fontsize=29,color=RED,fontweight='bold');info.text(1.5,2.05,'seeds improved',ha='center',fontsize=13)
    info.text(1.5,1.30,'2 of 6',ha='center',fontsize=29,color=RED,fontweight='bold');info.text(1.5,.80,'validation parents improved',ha='center',fontsize=12)
    info.text(1.5,.16,'Decision: keep global scaling',ha='center',fontsize=12,color=TEAL,fontweight='bold')
    fig.suptitle('The normalization change did not meet its goal',x=.02,ha='left',fontsize=18,fontweight='bold')
    fig.text(.02,.89,'Matched seeds and corrected evaluation policy · 6,750 updates per run',fontsize=11,color=GRAY)
    fig.text(.5,.055,'Connected dots = paired training seeds; diamonds = means. Vertical axis is zoomed.',ha='center',fontsize=10.5,color=GRAY)
    return save(fig,'06b_normalization_results')

def add_hyperlink(p,text,url):
    h=OxmlElement('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True))
    r=OxmlElement('w:r');pr=OxmlElement('w:rPr');col=OxmlElement('w:color');col.set(qn('w:val'),'087F8C');pr.append(col);r.append(pr)
    t=OxmlElement('w:t');t.text=text;r.append(t);h.append(r);p._p.append(h)

def document(figures):
    doc=Document();sec=doc.sections[0]
    sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.top_margin=Inches(.63);sec.bottom_margin=Inches(.59);sec.left_margin=sec.right_margin=Inches(.6)
    sec.header_distance=Inches(.23);sec.footer_distance=Inches(.23)
    normal=doc.styles['Normal'];normal.font.name='Calibri';normal.font.size=Pt(11);normal.font.color.rgb=RGBColor.from_string('17324D')
    normal.paragraph_format.space_after=Pt(6);normal.paragraph_format.line_spacing=1.08
    for name,size in [('Title',25),('Heading 1',23),('Heading 2',13)]:
        doc.styles[name].font.name='Calibri';doc.styles[name].font.size=Pt(size);doc.styles[name].font.color.rgb=RGBColor.from_string('17324D')
    hdr=sec.header.paragraphs[0];hdr.text='ANEUMO  /  SPRINT 4 VISUAL BRIEF';hdr.runs[0].font.size=Pt(9);hdr.runs[0].font.color.rgb=RGBColor.from_string('617182')
    hdr.paragraph_format.space_after=Pt(0)
    f=sec.footer.paragraphs[0];f.text='Prepared 15 November 2026  •  Historical experiments: 4–8 October 2026';f.runs[0].font.size=Pt(8);f.runs[0].font.color.rgb=RGBColor.from_string('617182')
    f.add_run(' '*5)
    fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');f._p.append(fld)
    doc.core_properties.title='Aneumo — Sprint 4 visual research brief'
    doc.core_properties.subject='Six completed research steps, illustrated from saved evidence'
    doc.core_properties.author='Aneumo project — prepared with AI assistance'
    doc.core_properties.comments='Charts are generated from saved project JSON records. Diagrams are labeled schematics. No new training or held-out test evaluation.'

    pages=[
      dict(k='PROJECT OVERVIEW',title='Learning blood flow from vessel shape',
       text='The aim is to predict blood velocity in an unfamiliar aneurysm geometry from its shape and known inlet conditions. This sprint tested reference models, anatomy diversity, and whether arbitrary data ordering changes predictions.',
       figs=[('00a',3.12),('00b',2.19)],
       takeaway='A parent is one source anatomy; variants are related shape modifications. Keeping whole families together prevents relatives from crossing the training/validation boundary.',
       limit='This is a supervised velocity study. WSS prediction and clinical usefulness remain unvalidated; the six cards do not establish a new architecture.',
       source='Actual images: case 4698 / parent 258 (training). Project scope and data roles: PARENT_EXPERIMENT_20261004.md.'),
      dict(k='CARD 01  ·  COMPLETED MODEL COMPARISON',title='30 parents, three model settings',
       text='The cohort contains 30 source anatomies with three variants each. Models learn from 18 parents and are compared on six different validation parents. Six further parents are reserved for final testing.',
       figs=[('01a',1.86),('01b',3.36)],
       takeaway='AB-GATr was the strongest learned reference in this comparison: 61.34% selected validation error. The absolute error was still large.',
       limit='These are pre-repair development results. Error is parent-averaged relative L2 velocity, not classification accuracy; 100% corresponds to predicting zero velocity.',
       source='Evidence: parent_final_20261006/analysis/summary.json; parent_split_18_6_6.json. All final-test evaluation counts are zero.'),
      dict(k='CARD 02  ·  COMPLETED DIVERSITY PILOT',title='More parents or more variants?',
       text='With room for only 18 training geometries, does it help more to collect different source anatomies or more variants of the same anatomies? Six pilot runs compared both choices across three paired subset draws.',
       figs=[('02a',2.04),('02b',3.21)],
       takeaway='More parents reduced mean final validation error from 74.66% to 70.01%: 4.65 percentage points lower. All three draw-level comparisons favored more parents.',
       limit='Preliminary: one training seed and validation split; subset-fitted normalization; older pooling/anchors. This motivates the corrected replication, which is not completed by this pilot.',
       source='Evidence: parent_final_20261006/analysis/summary.json → diversity. Here the plotted metric is FINAL-checkpoint error.'),
      dict(k='CARD 03  ·  COMPLETED POOLING REPAIR',title='Make neighborhoods follow distance',
       text='Anchors are representative mesh points. The old capped radius query could choose different connections when the same anchors were listed in another order. The repair uses nearest eligible anchors and preserves exact cutoff ties.',
       figs=[('03a',2.85),('03b',2.19)],
       takeaway='The same physical anchor set now gives the same physical connections in the tested replays. Maximum prediction disagreement fell from 13.66% to 0.0000563%.',
       limit='Fixed weights; three training geometries; no optimizer updates. This checks ordering stability, not improved validation accuracy or behavior on every possible mesh.',
       source='Evidence: anchor_order_20261006 and nearest_pooling_replay_20261006 / {1005,3967,4698}/summary.json.'),
      dict(k='CARD 04  ·  COMPLETED ATTRIBUTION TEST',title='Separate pooling from learning rate',
       text='The first improved run changed both the pooling rule and the learning rate (the size of training updates). A matched-rate comparison tested how much of the observed improvement remained when the rate was held fixed.',
       figs=[('04a',1.53),('04b',3.36)],
       takeaway='Of the 5.44-point improvement, 3.45 points came from changing the rate under old pooling, and 1.99 points remained from pooling at the matched rate.',
       limit='This is an attribution within the tested recipe, not a universal effect. All three paired seeds improved overall, but validation parent 453 worsened under the pooling change in every seed.',
       source='Evidence: parent_followup_20261007/matched_lr_snapshot/summary.json. Selected validation; same three seeds and six parents.'),
      dict(k='CARD 05  ·  COMPLETED ANCHOR DIAGNOSIS',title='Row numbers are not physical identities',
       text='Fixing the neighbors did not fix anchor selection. Evaluation still selected anchors by array-row positions. Shuffling mesh rows could therefore select different physical anchors even though the vessel itself had not changed.',
       figs=[('05a',2.63),('05b',2.19)],
       takeaway='Preserving and remapping the same physical anchors nearly eliminated the disagreement. The diagnostic isolated anchor selection as the source of this measured row-order sensitivity.',
       limit='The control is a diagnostic, not the final selector. A subsequent geometry-based selector passed finite replay checks; near ties still require explicit handling.',
       source='Evidence: parent_followup_20261007/batch_order/{1005,3967,4698}/summary.json. Thirty-six trials; three training geometries.'),
      dict(k='CARD 06  ·  COMPLETED NORMALIZATION TEST',title='Test inlet scaling; retain global scaling',
       text='After the geometry-anchor replay passed, three fresh global-scale runs and three inlet-scale runs used matched seeds and budgets. Normalization changes target scale during training; predictions are converted back to physical velocity.',
       figs=[('06a',1.97),('06b',3.29)],
       takeaway='Inlet scaling increased mean selected error by 0.41 percentage points. It missed all three improvement criteria, so the decision was to retain global scaling for this recipe.',
       limit='Next: complete the corrected parent-diversity replication. Keep reserved test parents out of development, and validate WSS references before extending the claim to wall stress.',
       source='Evidence: parent_followup_20261008/completion_snapshot/summary_global.json and summary_persample.json. Negative result, completed study.'),
    ]
    for i,p in enumerate(pages):
        if i:doc.add_page_break()
        tag=doc.add_paragraph();tag.paragraph_format.space_after=Pt(3)
        r=tag.add_run(p['k']);r.bold=True;r.font.size=Pt(9);r.font.color.rgb=RGBColor.from_string('087F8C')
        h=doc.add_paragraph(p['title'],'Heading 1');h.paragraph_format.space_before=Pt(0);h.paragraph_format.space_after=Pt(6)
        doc.add_paragraph(p['text'])
        for key,height in p['figs']:
            ip=doc.add_paragraph();ip.paragraph_format.space_before=Pt(0);ip.paragraph_format.space_after=Pt(3)
            run=ip.add_run();shape=run.add_picture(str(figures[key]),width=Inches(7.3))
            shape._inline.docPr.set('descr',figures[key].stem.replace('_',' '))
        p1=doc.add_paragraph();r=p1.add_run('What this establishes. ');r.bold=True;p1.add_run(p['takeaway'])
        p2=doc.add_paragraph();r=p2.add_run('Scope / next step. ');r.bold=True;p2.add_run(p['limit'])
        p3=doc.add_paragraph(p['source']);p3.paragraph_format.space_after=Pt(1)
        for r in p3.runs:r.font.size=Pt(8);r.font.color.rgb=RGBColor.from_string('617182')
        if i==5:
            pp=doc.add_paragraph();pp.paragraph_format.space_after=Pt(0)
            rr=pp.add_run('Related reading: ');rr.font.size=Pt(8)
            add_hyperlink(pp,'Shen et al., ECCV 2020, §3.4 — sampling and grouping order dependence',
                'https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123650528.pdf')
            for r in pp.runs:r.font.size=Pt(8)
    dest=OUT/'Aneumo_Sprint_4_Visual_Brief.docx';doc.save(dest)
    narrative=sum(len(p[k].split()) for p in pages for k in ['text','takeaway','limit'])
    return dest,narrative,pages

def main():
    figures={}
    for k,fn in [('00a',overview_mesh),('00b',overview_flow),('01a',split_figure),('01b',comparison_chart),
        ('02a',diversity_design),('02b',diversity_chart),('03a',pooling_diagram),('04a',lr_design),
        ('04b',attribution_chart),('05a',anchor_diagram),('06a',normalization_diagram),('06b',normalization_chart)]:
        figures[k]=fn();print('Made',figures[k].name,flush=True)
    a=diagnostic_values('runs/anchor_order_20261006');b=diagnostic_values('runs/nearest_pooling_replay_20261006')
    assert len(a)==12 and len(b)==12
    figures['03b']=stability_chart('03b_pooling_replay_results',a,b,['Old pooling','Nearest pooling'],
        'Each dot = one nonidentity anchor-order replay; 12 per policy across three training geometries.',True)
    c=diagnostic_values('runs/parent_followup_20261007/batch_order','trials','natural')
    d=diagnostic_values('runs/parent_followup_20261007/batch_order','trials','remapped_control')
    assert len(c)==36 and len(d)==36
    figures['05b']=stability_chart('05b_anchor_remapping_control',c,d,['Row-index anchors','Same anchors remapped'],
        'Each dot = one mesh-row permutation; 36 trials per condition. Corrected pooling in both conditions.')
    dest,narrative,pages=document(figures)
    audit={'prepared_date':'2026-11-15','docx':dest.name,'narrative_word_count':narrative,
      'figure_count':len(figures),'new_training_runs':0,'test_target_arrays_read':0,
      'images':'Actual training geometry and CFD reference plus explicitly labeled explanatory schematics.',
      'source_files':{k:{'path':v,'sha256':hashlib.sha256((ROOT/v).read_bytes()).hexdigest()} for k,v in SOURCES.items()},
      'pooling_before_percent':[float(a.min()),float(a.max())],'pooling_after_max_percent':float(b.max()),
      'anchor_before_percent':[float(c.min()),float(c.max())],'anchor_remap_max_percent':float(d.max()),
      'figures':{k:str(v.relative_to(OUT)) for k,v in figures.items()},
      'metric_notes':{'comparison':'selected validation; means and SD across three fresh seeds',
        'diversity':'final validation; paired subset draws, one optimization seed',
        'stability':'relative prediction disagreement; neither accuracy nor generalization error',
        'normalization':'selected validation; matched three seeds, six reused validation parents'}}
    (OUT/'evidence_manifest.json').write_text(json.dumps(audit,indent=2)+'\n')
    notes=['ANEUMO — SPRINT 4 VISUAL BRIEF','Prepared 15 November 2026. Historical results: October 4–8, 2026.',
      'All figures were created from existing records. No training or final-test evaluation was performed.',
      'The actual geometry/flow image uses training case 4698, parent 258; CFD reference is not model output.',
      'Schematics explain mechanisms and are not experimental mesh plots. Figure captions identify their simplifications.',
      'Parent IDs identify source anatomies, not independently verified patient identities.',
      'Scientific status: existing architecture, development evidence; no established novel predictor or validated WSS result.',
      'Selected means checkpoint selected using validation. Final means last optimizer update. These must not be pooled.',
      'Seed SD is variability across training starts, not a confidence interval over independent patients.',
      'Prepared with AI assistance; student and collaborator contributions should be recorded separately.',
      '', 'PRIMARY LOCAL SOURCES (relative to project root):']
    notes += [f'{k}: {v}' for k,v in SOURCES.items()]
    notes += ['', 'ORDER DIAGNOSTIC SOURCES:']
    for folder in ['runs/anchor_order_20261006','runs/nearest_pooling_replay_20261006','runs/parent_followup_20261007/batch_order']:
        notes += [f'{folder}/{c}/summary.json' for c in [1005,3967,4698]]
    notes += ['', 'LITERATURE:', 'Shen et al. (ECCV 2020), 3D-Rotation-Equivariant Quaternion Neural Networks, section 3.4.',
      'https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123650528.pdf',
      '', 'REBUILD:', '.venv/bin/python reports/sprint4_visuals_20261115/build_visual_report.py',
      'Render DOCX to PDF with LibreOffice, then inspect all seven pages.']
    (OUT/'Evidence_and_Figure_Notes.txt').write_text('\n'.join(notes)+'\n')
    print(json.dumps({'docx':str(dest),'figures':len(figures),'narrative_words':narrative,
        'pooling_range_pct':[a.min(),a.max()],'control_max_pct':d.max()},indent=2),flush=True)

if __name__=='__main__':main()
