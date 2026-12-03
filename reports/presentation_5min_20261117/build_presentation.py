"""Create an editable, seven-slide research talk and separate rehearsal files."""
from pathlib import Path
from collections import Counter
import json
import re
import shutil
import hashlib
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from docx import Document
from docx.shared import Inches as DInches, Pt as DPt, RGBColor as DColor
from docx.oxml import OxmlElement as DElem
from docx.oxml.ns import qn

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
ASSET=OUT/'assets'
BLUE='1F77B4'; INK='202020'; GRAY='666666'; LIGHT='F2F4F5'; TEAL='348E99'
W,H=13.333333,7.5
FOLDER=json.loads((OUT/'drive_folder.json').read_text())['url']
LITERATURE=OUT/'literature'/'bibliography_50.json'

def rgb(s):return RGBColor.from_string(s)
def text(slide,x,y,w,h,value,size=24,bold=False,color=INK,align=PP_ALIGN.LEFT,url=None):
    shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=shape.text_frame;tf.clear();tf.word_wrap=True
    tf.margin_left=tf.margin_right=Inches(.02);tf.margin_top=tf.margin_bottom=0
    for i,line in enumerate(value.split('\n')):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
        p.alignment=align;p.space_after=Pt(3)
        run=p.add_run();run.text=line;run.font.name='Arial';run.font.size=Pt(size)
        run.font.bold=bold;run.font.color.rgb=rgb(color)
        if url:run.hyperlink.address=url
    return shape

def bullets(slide,x,y,w,items,size=22,h=1.2):
    shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
    tf=shape.text_frame;tf.clear();tf.word_wrap=True;tf.margin_left=tf.margin_right=0
    tf.margin_top=tf.margin_bottom=0
    for i,item in enumerate(items):
        p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=item
        p.space_after=Pt(8);p.level=0
        pp=p._p.get_or_add_pPr();pp.set('marL','228600');pp.set('indent','-171450')
        b=OxmlElement('a:buChar');b.set('char','•');pp.append(b)
        for r in p.runs:r.font.name='Arial';r.font.size=Pt(size);r.font.color.rgb=rgb(INK)
    return shape

def rect(slide,x,y,w,h,fill='FFFFFF',line='BBBBBB',radius=False):
    shape=slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
        Inches(x),Inches(y),Inches(w),Inches(h))
    shape.fill.solid();shape.fill.fore_color.rgb=rgb(fill)
    shape.line.color.rgb=rgb(line);shape.line.width=Pt(1)
    shape._element.spPr.append(OxmlElement('a:effectLst'))
    if radius:shape.adjustments[0]=.08
    return shape

def photo(slide,path,x,y,w,h):
    im=Image.open(path);iw,ih=im.size
    fit=min(w/iw,h/ih);ww,hh=iw*fit,ih*fit
    return slide.shapes.add_picture(str(path),Inches(x+(w-ww)/2),Inches(y+(h-hh)/2),
                                   width=Inches(ww),height=Inches(hh))

def arrow(slide,x,y,w=.5,h=.22,color=GRAY):
    s=slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW,Inches(x),Inches(y),Inches(w),Inches(h))
    s._element.spPr.append(OxmlElement('a:effectLst'))
    s.fill.solid();s.fill.fore_color.rgb=rgb(color);s.line.fill.background();return s

def line(slide,x1,y1,x2,y2,color='BBBBBB',width=1):
    s=slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x1),Inches(y1),Inches(x2),Inches(y2))
    s._element.spPr.append(OxmlElement('a:effectLst'))
    s.line.color.rgb=rgb(color);s.line.width=Pt(width);return s

def circle(slide,x,y,r=.07,color=BLUE):
    s=slide.shapes.add_shape(MSO_SHAPE.OVAL,Inches(x-r),Inches(y-r),Inches(2*r),Inches(2*r))
    s._element.spPr.append(OxmlElement('a:effectLst'))
    s.fill.solid();s.fill.fore_color.rgb=rgb(color);s.line.fill.background();return s

def family(slide,x,y,color=BLUE,variants=3):
    rect(slide,x,y,.46,.28,fill='FFFFFF',line=color,radius=True)
    if variants==1:circle(slide,x+.23,y+.14,.045,color)
    else:
        for j in range(variants):circle(slide,x+.10+j*.13,y+.14,.037,color)

def header(slide,title,num):
    text(slide,.55,.30,12.2,.58,title,30,True)
    line(slide,.55,1.00,12.78,1.00,'D8D8D8')
    text(slide,12.1,7.12,.7,.2,str(num),10,color=GRAY,align=PP_ALIGN.RIGHT)

def footer(slide,value,url=None):
    text(slide,.57,7.10,11.4,.22,value,9,color=GRAY,url=url)

def picture_assets():
    src=ROOT/'reports/project_diagram_20261116'
    for name in ['hemodynamics_prediction_diagram.png','vessel_geometry.png','predicted_velocity.png']:
        shutil.copy2(src/name,ASSET/name)
    plt.style.use('default')
    plt.rcParams.update({'font.size':13,'axes.titlesize':15,'axes.labelsize':13})
    d=json.loads((ROOT/'runs/parent_final_20261006/analysis/summary.json').read_text())
    vals=[np.array(d['diversity']['summaries'][k]['last_parent_macro']['values'])*100 for k in ['narrow','wide']]
    m=[v.mean() for v in vals];sd=[v.std(ddof=1) for v in vals]
    fig,ax=plt.subplots(figsize=(6.0,3.5))
    ax.bar([0,1],m,yerr=sd,capsize=4,color='C0',width=.52)
    for x,v,s in zip([0,1],m,sd):ax.text(x,v+s+2,f'{v:.2f}%',ha='center',fontsize=14)
    ax.set(ylim=(0,95),xticks=[0,1],xticklabels=['6 parents × 3','18 parents × 1'],ylabel='Final velocity error (%)')
    ax.set_title('Anatomy-diversity pilot')
    fig.tight_layout();fig.savefig(ASSET/'pilot_chart.png',dpi=220);plt.close(fig)
    before=[];after=[]
    for case in [1005,3967,4698]:
        for folder,dest in [('anchor_order_20261006',before),('nearest_pooling_replay_20261006',after)]:
            j=json.loads((ROOT/f'runs/{folder}/{case}/summary.json').read_text())
            dest.extend(r['relative_prediction_disagreement']*100 for r in j['permutations'] if r['kind']!='identity')
    maxima=[max(before),max(after)]
    fig,ax=plt.subplots(figsize=(6.0,3.5))
    ax.bar([0,1],maxima,color='C0',width=.52)
    ax.text(0,maxima[0]+.55,f'{maxima[0]:.2f}%',ha='center',fontsize=14)
    ax.text(1,.55,f'{maxima[1]:.7f}%',ha='center',fontsize=13)
    ax.set(ylim=(0,17),xticks=[0,1],xticklabels=['Old pooling','Nearest pooling'],ylabel='Maximum prediction change (%)')
    ax.set_title('Anchor-order replay')
    fig.tight_layout();fig.savefig(ASSET/'stability_chart.png',dpi=220);plt.close(fig)

def add_notes(slide,item,sources,extra=''):
    start=item['start_seconds'];end=start+item['duration_seconds']
    stamp=lambda s:f'{s//60}:{s%60:02d}'
    notes=f"SLIDE {item['number']} — {stamp(start)}–{stamp(end)} ({item['duration_seconds']} seconds)\n\nSPOKEN SCRIPT\n{item['script']}\n\nVISUAL CUE\n{item['visual_suggestion']}\n\nEVIDENCE — NOT SPOKEN\n{sources}"
    if extra:notes+='\n\n'+extra
    slide.notes_slide.notes_text_frame.text=notes

def citations(papers):
    out=[]
    for i,p in enumerate(papers,1):
        authors=p.get('authors','')
        if isinstance(authors,list):authors=', '.join(authors)
        out.append(f"[{i}] {authors} ({p.get('year','')}). {p['title']}. {p.get('venue','')}. {p['url']}")
    return out

def make_deck(items,papers,resource_url):
    prs=Presentation();prs.slide_width=Inches(W);prs.slide_height=Inches(H)
    prs.core_properties.title='Anatomical Generalization and Permutation Robustness in Geometric Neural Surrogates for Aneurysmal Blood Flow'
    prs.core_properties.subject='Five-minute research update; seven slides with timed speaker notes'
    prs.core_properties.author='Aneumo project'
    prs.core_properties.comments='Prepared with AI assistance from saved project evidence; plain Matplotlib figures and editable diagrams.'
    deck=[]
    for item in items:
        s=prs.slides.add_slide(prs.slide_layouts[6]);header(s,item['title'],item['number']);deck.append(s)

    # 1: accessible opening; large actual geometry and predicted velocity.
    s=deck[0]
    text(s,.62,1.17,12.0,.76,items[0]['plain_sentence'],22)
    photo(s,ASSET/'hemodynamics_prediction_diagram.png',.55,1.98,12.25,4.33)
    bullets(s,.8,6.48,5.8,[items[0]['bullets'][0]],20,h=.4)
    bullets(s,7.05,6.48,5.7,[items[0]['bullets'][1]],20,h=.4)
    footer(s,'Actual training geometry and saved prediction, case 4698. Neural-network symbol is schematic; not clinical validation.')

    # 2: actual siblings introduce lineage; a compact record of completed work.
    s=deck[1]
    text(s,.75,1.27,5.35,.4,'One source anatomy, three related variants',21,True)
    rect(s,2.05,1.93,2.15,.42,fill=LIGHT,line='CCCCCC')
    text(s,2.1,1.98,2.05,.28,'Parent 258',17,align=PP_ALIGN.CENTER)
    for x,case in [(1.0,4697),(2.55,4698),(4.1,4700)]:
        line(s,3.1,2.35,x+.58,2.65)
        photo(s,ASSET/f'parent258_variant_{case}.png',x,2.62,1.18,2.0)
    text(s,.9,4.79,5.4,.42,'Relatives must stay in the same split.',20,align=PP_ALIGN.CENTER)
    for y,title,detail in [(1.53,'Leakage audit','Earlier 40 geometries traced to 2 parents'),
                           (2.78,'New cohort','30 parents / 90 geometries'),
                           (4.03,'Model + evaluator checks','Baselines, pooling, anchors and normalization')]:
        rect(s,6.75,y,5.85,.89,fill='FFFFFF',line='BBBBBB')
        text(s,6.98,y+.08,5.35,.30,title,22,True)
        text(s,6.98,y+.46,5.35,.26,detail,17,color=GRAY)
    bullets(s,.85,5.62,11.7,items[1]['bullets'],21,h=1.2)
    footer(s,'Sources: ancestry recovery; parent comparison (Oct 4–8); saved-model replay (Nov 13). Parent means source anatomy.')

    # 3: what is established in literature versus this study's bounded contribution.
    s=deck[2]
    text(s,.75,1.27,7.5,.40,'A geometric surrogate predicts steady velocity.',23)
    photo(s,ASSET/'vessel_geometry.png',.7,2.0,1.75,2.35)
    arrow(s,2.45,3.00,.42,.24)
    rect(s,3.0,2.68,2.05,.88,fill=LIGHT,line='BBBBBB')
    text(s,3.05,2.93,1.95,.35,'AB-GATr',24,True,align=PP_ALIGN.CENTER)
    arrow(s,5.18,3.00,.42,.24)
    photo(s,ASSET/'predicted_velocity.png',5.7,2.0,1.75,2.35)
    rect(s,8.05,1.45,4.55,3.37,fill='FFFFFF',line='BBBBBB')
    text(s,8.3,1.68,4.05,.35,'Published prior work',22,True)
    text(s,8.3,2.25,4.05,1.16,'AneumoBench already tests\nanatomy allocation with\nfixed data and training budgets.',20)
    text(s,8.3,3.75,4.05,.62,'Our focus: AB-GATr replication\nand ordering robustness.',20,bold=True)
    bullets(s,.85,5.35,11.7,items[2]['bullets'],22,h=1.45)
    footer(s,'Prior art: Li et al., AneumoBench v2 (2026), §5.2. A new architecture or first-in-field allocation result is not established.',
           'https://arxiv.org/html/2505.14717v2#S5.SS2')

    # 4: complete family split and equal-sized pilot allocations, editable objects.
    s=deck[3]
    photo(s,ASSET/'parent258_variant_4698.png',.61,1.55,1.2,1.62)
    text(s,1.96,1.36,10.7,.43,'30 parents × 3 variants = 90 geometries',25,True)
    for x,w,title,sub,n,color in [(2.0,5.1,'18 training parents','54 geometries',18,BLUE),
                                  (7.42,2.33,'6 validation','18 geometries',6,TEAL),
                                  (10.08,2.33,'6 reserved test','18 geometries',6,GRAY)]:
        rect(s,x,2.02,w,1.58,fill='FFFFFF',line=color)
        text(s,x+.08,2.13,w-.16,.30,title,18,True,align=PP_ALIGN.CENTER)
        cols=9 if n==18 else 3
        for i in range(n):
            xx=x+.25+(i%cols)*(w-.5)/cols;yy=2.66+(i//cols)*.37
            family(s,xx,yy,color)
        text(s,x+.08,3.34,w-.16,.25,sub,14,color=GRAY,align=PP_ALIGN.CENTER)
    text(s,.8,4.03,11.8,.38,'Same 18-geometry training budget',24,True,align=PP_ALIGN.CENTER)
    for x,title,sub in [(1.12,'18 parents × 1 variant','More distinct anatomies'),(7.0,'6 parents × 3 variants','More related variants')]:
        rect(s,x,4.57,5.15,.88,fill=LIGHT,line='CCCCCC')
        text(s,x+.1,4.66,4.95,.32,title,23,True,align=PP_ALIGN.CENTER)
        text(s,x+.1,5.06,4.95,.25,sub,17,color=GRAY,align=PP_ALIGN.CENTER)
    text(s,6.28,4.80,.57,.3,'vs.',21,align=PP_ALIGN.CENTER)
    bullets(s,.85,5.80,11.7,items[3]['bullets'],20,h=1.15)
    footer(s,'Completed pilot: 3 paired subset draws, 1 seed, 2,250 updates per run; six shared validation parents. Old evaluator; normalization fitted per subset.')

    # 5: simple charts; two distinct metrics stay separate.
    s=deck[4]
    photo(s,ASSET/'pilot_chart.png',.66,1.31,6.03,3.50)
    photo(s,ASSET/'stability_chart.png',6.79,1.31,5.88,3.50)
    text(s,.91,4.88,5.35,.58,'Pre-repair pilot; 3 subset draws, 1 seed.\nMean ± SD; lower error is better.',15,color=GRAY)
    text(s,7.03,4.88,5.35,.58,'Maximum over 12 reorderings / policy.\nThis measures consistency, not accuracy.',15,color=GRAY)
    photo(s,ASSET/'predicted_velocity.png',11.95,5.58,.70,1.16)
    bullets(s,.88,5.65,10.95,items[4]['bullets'],22,h=1.24)
    footer(s,'Sources: parent_final_20261006/analysis/summary.json; anchor_order_20261006 and nearest_pooling_replay_20261006. Development results only.')

    # 6: tools shown by function, not a wall of logos.
    s=deck[5]
    text(s,.75,1.30,11.85,.40,'Python connects the workflow.',24)
    stages=[(.75,'Mesh preparation','PyVista / VTK\nNumPy / SciPy'),
            (4.95,'Model training','PyTorch / CUDA\nAB-GATr + Transolver'),
            (9.15,'Evaluation','Matplotlib\npytest + saved manifests')]
    for x,ttl,body in stages:
        rect(s,x,2.15,3.42,1.52,fill='FFFFFF',line='BBBBBB')
        text(s,x+.12,2.31,3.18,.36,ttl,23,True,align=PP_ALIGN.CENTER)
        text(s,x+.12,2.88,3.18,.65,body,20,align=PP_ALIGN.CENTER)
    arrow(s,4.36,2.80,.38,.25);arrow(s,8.56,2.80,.38,.25)
    photo(s,ASSET/'vessel_geometry.png',1.2,3.88,1.15,1.55)
    photo(s,ASSET/'predicted_velocity.png',10.3,3.88,1.15,1.55)
    text(s,3.15,4.16,6.96,.70,'Versioned code + frozen configurations\nData and checkpoint hashes',22,align=PP_ALIGN.CENTER)
    bullets(s,.86,5.72,11.7,items[5]['bullets'],21,h=1.12)
    footer(s,'Verified against requirements-abgatr.txt, requirements-benchmark.txt, dataset/mesh code, diagnostic scripts and saved run inventories.')

    # 7: six cornerstone works; full bibliography lives in notes and companion PDF.
    s=deck[6]
    groups=[(.75,'Data & existing benchmark',[
        ('Li et al. · AneumoBench','2025 v1; 2026 v2','https://arxiv.org/abs/2505.14717v2'),
        ('Rygiel et al. · AB-GATr','2026; versioned preprints','https://arxiv.org/abs/2605.18816v2')]),
       (4.95,'Learning on geometry',[
        ('Wu et al. · Transolver','ICML 2024','https://proceedings.mlr.press/v235/wu24r.html'),
        ('Qi et al. · PointNet++','NeurIPS 2017','https://proceedings.neurips.cc/paper/2017/hash/d8bf84be3800d12f74d8b05e9b89836f-Abstract.html')]),
       (9.15,'Sampling & validation',[
        ('Shen et al. · Order invariance','ECCV 2020, §3.4','https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123650528.pdf'),
        ('Roberts et al. · Grouped CV','Ecography 2017','https://doi.org/10.1111/ecog.02881')])]
    for x,title,refs in groups:
        rect(s,x,1.44,3.42,2.79,fill='FFFFFF',line='BBBBBB')
        text(s,x+.13,1.63,3.16,.65,title,20,True)
        for j,(label,venue,url) in enumerate(refs):
            text(s,x+.14,2.42+j*.85,3.13,.37,label,16,url=url,color=BLUE)
            text(s,x+.14,2.85+j*.85,3.13,.28,venue,14,color=GRAY)
    photo(s,ASSET/'hemodynamics_prediction_diagram.png',1.02,4.43,5.5,1.85)
    text(s,7.0,4.70,5.38,.62,f'{len(papers)}-paper reference library',25,True,url=resource_url,color=BLUE)
    text(s,7.0,5.38,5.38,.56,'Complete citations, links and\nreview-status notes',18,color=GRAY)
    bullets(s,.87,6.47,11.7,['Read key papers; use the full bibliography for follow-up.'],20,h=.40)
    footer(s,'Paper titles and versions checked 17 Nov 2026. Bibliography records review depth; it is not a claim that every paper was read in full.')

    sources=[
      'reports/project_diagram_20261116/figure_provenance.json\nTraining case 4698; saved velocity prediction; illustrative model symbol.',
      'reports/presentation_5min_20261117/evidence/project_results_audit.json\nbenchmarks/PARENT_EXPERIMENT_20261004.md',
      'Li et al., AneumoBench, arXiv:2505.14717v2, §5.2: https://arxiv.org/html/2505.14717v2#S5.SS2\nExisting AB-GATr: https://arxiv.org/abs/2605.18816v1\nShen et al., ECCV 2020, §3.4: https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123650528.pdf\nNo new-architecture or first-in-field allocation claim is supported.',
      'benchmarks/ancestry_recovery_20261004/parent_split_18_6_6.json\nbenchmarks/parent_active_mesh_20261004/diversity_plan.json\nThe cohort is a frozen legacy Aneumo subset; updated paper inventory is not substituted into local records.',
      'runs/parent_final_20261006/analysis/summary.json → diversity.last_parent_macro\nruns/anchor_order_20261006/*/summary.json\nruns/nearest_pooling_replay_20261006/*/summary.json\nPilot predates pooling/anchor repairs; one optimization seed and subset-fitted normalization. No reserved-test result.',
      'requirements-abgatr.txt\nrequirements-benchmark.txt\nsrc/dataset.py\nscripts/prepare_active_volume_dataset.py\nscripts/audit_figures.py\nreports/presentation_5min_20261117/evidence/project_results_audit.json → stack_verified',
      'Complete source library: '+resource_url]
    all_refs='REFERENCE LIBRARY — NOT SPOKEN\n'+'\n\n'.join(citations(papers))
    for i,(s,item,source) in enumerate(zip(deck,items,sources)):
        extra=all_refs if i==6 else ''
        if i==4:extra='Additional checks (not needed in the five-minute script): matched-LR pooling 57.89% → 55.90% selected validation; global/inlet normalization 56.87% / 57.28%. Nov13 replay: 54 saved cases, no training updates, old/amended CPU predictions identical. Corrected fourth baseline + 24 diversity runs remain pending.'
        add_notes(s,item,source,extra)
    dest=OUT/'Aneumo_5_Minute_Presentation.pptx';prs.save(dest)
    return dest

def dhyperlink(p,label,url):
    h=DElem('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True))
    r=DElem('w:r');rp=DElem('w:rPr');color=DElem('w:color');color.set(qn('w:val'),BLUE);rp.append(color);r.append(rp)
    t=DElem('w:t');t.text=label;r.append(t);h.append(r);p._p.append(h)

def doc_style(doc,title):
    sec=doc.sections[0];sec.top_margin=sec.bottom_margin=DInches(.65);sec.left_margin=sec.right_margin=DInches(.75)
    style=doc.styles['Normal'];style.font.name='Calibri';style.font.size=DPt(11);style.paragraph_format.space_after=DPt(7)
    doc.styles['Title'].font.size=DPt(24);doc.styles['Heading 1'].font.size=DPt(16)
    doc.core_properties.title=title;doc.core_properties.author='Aneumo project'
    footerp=sec.footer.paragraphs[0];footerp.text='Aneumo project • 17 November 2026';footerp.runs[0].font.size=DPt(9)

def make_script(items):
    doc=Document();doc_style(doc,'Aneumo — timed five-minute speaker script')
    doc.add_heading('Five-minute speaker script',0)
    doc.add_paragraph('Seven slides • 300 seconds • Speak at a steady pace and leave brief pauses for the diagrams.')
    doc.add_paragraph('Plain-language description: '+items[0]['plain_sentence'])
    lines=['ANEUMO — FIVE-MINUTE SPEAKER SCRIPT','Total allotted time: 5:00','']
    for item in items:
        start=item['start_seconds'];end=start+item['duration_seconds']
        stamp=lambda v:f'{v//60}:{v%60:02d}'
        title=f"{item['number']}. {item['title']} — {stamp(start)}–{stamp(end)}"
        doc.add_heading(title,1);doc.add_paragraph(item['script'])
        p=doc.add_paragraph('Visual cue: '+item['visual_suggestion'])
        for r in p.runs:r.font.size=DPt(9);r.font.color.rgb=DColor.from_string(GRAY)
        lines.extend([title,item['script'],''])
    doc.add_heading('Presenter checks',1)
    doc.add_paragraph('The diversity pilot is preliminary and predates the evaluator repairs. A low reordering disagreement is not a low prediction error. The September 2026 AneumoBench revision is direct prior art for the allocation question. The corrected replication and final reserved test are not complete.')
    doc.save(OUT/'Speaker_Script.docx');(OUT/'Speaker_Script.txt').write_text('\n'.join(lines)+'\n')

def make_bibliography(papers):
    doc=Document();doc_style(doc,'Aneumo — reference library')
    doc.add_heading(f'{len(papers)}-paper reference library',0)
    doc.add_paragraph('Aneumo presentation • 17 November 2026')
    doc.add_paragraph('Sources are grouped by their role in the project. Review status distinguishes prior discussion, citation-only records, and newly checked abstracts or sections. Inclusion does not certify that the student or assistant has read every paper in full.')
    doc.add_paragraph('Version note: the frozen dataset and model history cite the historical Aneumo and AB-GATr releases. Their updated 2026 papers have revised titles and claims. AneumoBench v2 directly studies fixed-budget source allocation, so that general question is prior art.')
    cite=citations(papers)
    for i,paper in enumerate(papers):
        p=doc.add_paragraph();p.paragraph_format.keep_with_next=True
        r=p.add_run(f"[{i+1}] {paper['title']}");r.bold=True
        authors=paper.get('authors','');authors=', '.join(authors) if isinstance(authors,list) else authors
        p=doc.add_paragraph(f"{authors} ({paper.get('year','')}). {paper.get('venue','')}")
        p.paragraph_format.space_after=DPt(3);p.paragraph_format.keep_with_next=True
        p=doc.add_paragraph();dhyperlink(p,paper['url'],paper['url']);p.paragraph_format.keep_with_next=True
        role=paper.get('role','');status=paper.get('review_status','')
        if isinstance(status,dict):status=json.dumps(status,ensure_ascii=False)
        p=doc.add_paragraph(f"Role: {role}\nReview status: {status}")
        for r in p.runs:r.font.size=DPt(10)
        versions=paper.get('versions')
        version_note=paper.get('version_note',paper.get('version_notes'))
        if version_note:
            p=doc.add_paragraph('Version note: '+str(version_note))
            for r in p.runs:r.font.size=DPt(9)
        if versions:
            for version in versions:
                p=doc.add_paragraph(f"{version.get('version','')} ({version.get('year','')}): {version.get('title','')} ")
                if version.get('url'):dhyperlink(p,version['url'],version['url'])
                for r in p.runs:r.font.size=DPt(9)
    dest=OUT/'Reference_Library.docx';doc.save(dest);return dest

def main():
    payload=json.loads(LITERATURE.read_text());papers=payload['papers']
    assert 45<=len(papers)<=60
    items=json.loads((OUT/'evidence/timed_script_draft.json').read_text())['slides']
    # Keep the introduction one sentence and accessible to nontechnical listeners.
    items[0]['plain_sentence']='This project teaches a computer to predict blood flow from a vessel’s shape, then checks whether it works on unfamiliar shapes.'
    items[4]['script']='The initial diversity pilot favored more source anatomies in all three paired draws. Mean final validation error was seventy point zero one percent with more parents, compared with seventy-four point six six percent with more related variants. Smaller errors mean closer agreement with the simulation. That is a four point six five percentage-point reduction, but the pilot used the older evaluation pipeline, so the result needs replication. The second graph measures something different: consistency. Reordering identical anchors originally changed predictions by as much as thirteen point six six percent. Choosing pooling neighbors by distance nearly eliminated that change in the tested cases. Other controls separated learning-rate effects and found no benefit from inlet-speed normalization. The corrected diversity comparison remains unfinished, and the final-test parents remain reserved.'
    elapsed=0
    for item in items:
        item['start_seconds']=elapsed;elapsed+=item['duration_seconds']
        item['script_word_count']=len(item['script'].split())
    assert elapsed==300
    assert 'AneumoBench' in items[2]['script']
    script_payload={'duration_seconds':elapsed,'spoken_word_count':sum(i['script_word_count'] for i in items),'slides':items}
    (OUT/'presentation_content.json').write_text(json.dumps(script_payload,indent=2)+'\n')
    picture_assets()
    resource=FOLDER
    linkfile=OUT/'bibliography_drive_file.json'
    if linkfile.exists():resource=json.loads(linkfile.read_text())['url']
    deck=make_deck(items,papers,resource)
    make_script(items);make_bibliography(papers)
    verification={'slides':7,'duration_seconds':elapsed,'spoken_words':script_payload['spoken_word_count'],
      'reference_count':len(papers),'resource_url':resource,'source_records':[
        'evidence/project_results_audit.json','evidence/timed_script_draft.json','literature/bibliography_50.json'],
      'novelty_review':'Acknowledges AneumoBench v2 prior art; model-specific replication and robustness, not a new architecture.'}
    (OUT/'build_manifest.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps({'pptx':str(deck),**verification},indent=2))

if __name__=='__main__':main()
