"""Plain Matplotlib versions of the six result graphs, using saved results."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from docx import Document

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
OUT = BASE / 'plain_matplotlib'
FIG = OUT / 'graphs'
FIG.mkdir(parents=True, exist_ok=True)

plt.style.use('default')
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14,
                     'axes.labelsize': 12, 'savefig.facecolor': 'white'})

SOURCES = {
    'comparison': 'runs/parent_final_20261006/analysis/summary.json',
    'attribution': 'runs/parent_followup_20261007/matched_lr_snapshot/summary.json',
    'global': 'runs/parent_followup_20261008/completion_snapshot/summary_global.json',
    'inlet': 'runs/parent_followup_20261008/completion_snapshot/summary_persample.json',
}

def load(key):
    return json.loads((ROOT / SOURCES[key]).read_text())

records = {}

def save(fig, name, rows, note):
    fig.tight_layout(rect=(0, .085, 1, 1))
    fig.text(.5, .025, note, ha='center', fontsize=10)
    fig.savefig(FIG / (name + '.png'), dpi=220)
    fig.savefig(FIG / (name + '.svg'))
    plt.close(fig)
    with (FIG / (name + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    records[name] = {'note': note, 'data': rows}

def comparison():
    data = load('comparison')
    keys = ['abgatr', 'full_fixed', 'control']
    labels = ['AB-GATr + local adapter', 'Transolver: full context',
              'Transolver: sampled context', 'Geometry retrieval']
    stats = [data['confirmation'][k]['selected_parent_macro'] for k in keys]
    means = [s['mean'] * 100 for s in stats]
    sd = [s['sample_sd'] * 100 for s in stats]
    retrieval = next(j for j in data['jobs'] if j['name'] == 'retrieval')
    means.append(retrieval['selected_parent_macro'] * 100)
    sd.append(0)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(labels))
    ax.barh(y, means, color='C0', height=.6)
    ax.errorbar(means[:3], y[:3], xerr=sd[:3], fmt='none', color='black', capsize=4)
    for yy, m, s in zip(y, means, sd):
        ax.text(m+s+1.5, yy, f'{m:.2f}%', va='center', fontsize=11)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 142)
    ax.set_xlabel('Validation velocity error (%)')
    ax.set_title('Model comparison')
    rows = []
    for label, stat in zip(labels, stats):
        for seed, value in zip(data['confirmation_seeds'], stat['values']):
            rows.append({'condition': label, 'repeat': seed, 'error_percent': value*100})
    rows.append({'condition': labels[-1], 'repeat': 'not trained', 'error_percent': means[-1]})
    save(fig, '01b_model_comparison', rows,
         'Selected checkpoints. Error bars: SD across 3 seeds. Six validation parents. Lower is better.')

def mean_bars(name, title, labels, values, ylabel, note, height, repeat_names):
    means = np.array([np.mean(v) for v in values])
    sd = np.array([np.std(v, ddof=1) for v in values])
    fig, ax = plt.subplots(figsize=(10, height))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sd, capsize=4, color='C0', width=.55)
    upper = float(max(means+sd))
    ax.set_ylim(0, upper*1.22)
    for xx, mean, err in zip(x, means, sd):
        ax.text(xx, mean+err+upper*.035, f'{mean:.2f}%', ha='center', fontsize=12)
    ax.set_xticks(x, labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    rows = [{'condition': label.replace('\n', ' '), 'repeat': repeat,
             'error_percent': float(value)}
            for label, vals in zip(labels, values) for repeat, value in zip(repeat_names, vals)]
    save(fig, name, rows, note)

def stability_values(folder, sub=None):
    rows = []
    for case in [1005, 3967, 4698]:
        data = json.loads((ROOT / folder / str(case) / 'summary.json').read_text())
        for trial in data['trials' if sub else 'permutations']:
            if trial.get('kind') == 'identity':
                continue
            result = trial[sub] if sub else trial
            rows.append({'case': case, 'permutation': trial['name'],
                         'region': trial.get('region', 'surface anchors'),
                         'change_percent': result['relative_prediction_disagreement'] * 100})
    return rows

def stability(name, title, labels, groups):
    maxima = [max(row['change_percent'] for row in group) for group in groups]
    fig, ax = plt.subplots(figsize=(10, 3.0))
    y = np.arange(2)
    ax.barh(y, maxima, color='C0', height=.55)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    upper = max(maxima)
    ax.set_xlim(0, upper * 1.24)
    for yy, value in zip(y, maxima):
        label = f'{value:.2f}%' if value > .01 else f'{value:.7f}%'
        ax.text(value+upper*.02, yy, label, va='center', fontsize=11)
    ax.set_xlabel('Maximum prediction change (%)')
    ax.set_title(title)
    rows = [dict(condition=label, **row) for label, group in zip(labels, groups) for row in group]
    count = len(groups[0])
    assert len(groups[1]) == count
    save(fig, name, rows, f'Maximum over {count} reorderings per condition on 3 training geometries. Fixed model weights.')

def main():
    comparison()
    pilot = load('comparison')['diversity']['summaries']
    mean_bars('02b_diversity_pilot_results', 'Parents versus variants',
              ['6 parents × 3 variants', '18 parents × 1 variant'],
              [np.array(pilot[k]['last_parent_macro']['values'])*100 for k in ['narrow', 'wide']],
              'Final validation velocity error (%)',
              'Mean ± SD across 3 paired subset draws; one training seed. Lower is better.',
              4.4, ['Draw 1', 'Draw 2', 'Draw 3'])
    stability('03b_pooling_replay_results', 'Effect of anchor order',
              ['Original pooling', 'Nearest-neighbor pooling'],
              [stability_values('runs/anchor_order_20261006'),
               stability_values('runs/nearest_pooling_replay_20261006')])
    att = load('attribution')['confirmation']
    mean_bars('04b_learning_rate_attribution', 'Pooling and learning rate',
              ['Original pooling\nLR = 0.0001', 'Original pooling\nLR = 0.0003',
               'Nearest pooling\nLR = 0.0003'],
              [np.array(att[k]['selected_parent_macro']['values'])*100
               for k in ['upstream_lr0.0001', 'upstream_lr0.0003', 'nearest_lr0.0003']],
              'Validation velocity error (%)',
              'Selected checkpoints. Mean ± SD across 3 seeds. Six validation parents. Lower is better.',
              4.6, [2345, 3456, 4567])
    stability('05b_anchor_remapping_control', 'Effect of mesh-row order',
              ['Row-index anchors', 'Same physical anchors'],
              [stability_values('runs/parent_followup_20261007/batch_order', 'natural'),
               stability_values('runs/parent_followup_20261007/batch_order', 'remapped_control')])
    mean_bars('06b_normalization_results', 'Velocity normalization',
              ['Global scaling', 'Inlet-speed scaling'],
              [np.array(load(k)['confirmation']['selected_parent_macro']['values'])*100
               for k in ['global', 'inlet']],
              'Validation velocity error (%)',
              'Selected checkpoints. Mean ± SD across 3 matched seeds. Six validation parents. Lower is better.',
              4.5, [2345, 3456, 4567])

    original = BASE / 'Aneumo_Sprint_4_Visual_Brief.docx'
    doc = Document(original)
    replaced = []
    lookup = {name.replace('_', ' '): name for name in records}
    for shape in doc.inline_shapes:
        desc = shape._inline.docPr.get('descr')
        if desc in lookup:
            name = lookup[desc]
            embed = shape._inline.graphic.graphicData.pic.blipFill.blip.embed
            doc.part.related_parts[embed]._blob = (FIG / (name + '.png')).read_bytes()
            replaced.append(name)
    assert set(replaced) == set(records), replaced
    dest = OUT / 'Aneumo_Sprint_4_Simple_Graphs.docx'
    doc.save(dest)
    assert [p.text for p in doc.paragraphs] == [p.text for p in Document(original).paragraphs]
    readme = '''PLAIN MATPLOTLIB GRAPHS

Six result graphs redrawn with the default Matplotlib style, standard fonts,
one bar color, ordinary linear axes, short titles, and labeled error bars.
The experimental results and Word document text are unchanged.

01: Model comparison, selected-checkpoint mean ± SD over 3 seeds.
02: Diversity pilot, final-checkpoint mean ± SD over 3 subset draws.
03: Largest prediction change over 12 anchor-order trials per condition.
04: Learning-rate attribution, selected-checkpoint mean ± SD over 3 seeds.
05: Largest prediction change over 36 mesh-row trials per condition.
06: Normalization, selected-checkpoint mean ± SD over 3 matched seeds.

The stability graphs summarize the largest observed change on a linear axis;
the small corrected values are printed explicitly. They are not accuracy scores.
SD is variability across the stated repeats, not a confidence interval.
CSV files retain all per-repeat values from the original experiment records.
PNG files can be pasted into Word or attached to cards. SVG files are vector copies.

Rebuild from the project root:
.venv/bin/python reports/sprint4_visuals_20261115/simplify_graphs.py
'''
    (OUT / 'README.txt').write_text(readme)
    manifest = {'graphs_replaced': replaced, 'document_text_preserved': True,
                'source_document_sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
                'sources': SOURCES, 'figures': records}
    (OUT / 'plot_data.json').write_text(json.dumps(manifest, indent=2) + '\n')
    with zipfile.ZipFile(OUT / 'Simple_Matplotlib_Graphs.zip', 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(FIG.iterdir()):
            z.write(p, 'graphs/' + p.name)
        for name in ['README.txt', 'plot_data.json']:
            z.write(OUT/name, name)
        z.write(Path(__file__), 'simplify_graphs.py')
    print(json.dumps({'docx': str(dest), 'replaced_graphs': replaced}, indent=2))

if __name__ == '__main__':
    main()
