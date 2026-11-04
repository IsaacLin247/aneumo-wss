"""Download publisher source XLSX; inspect directly with Python standard-library XML.
Run: python research_review/2026-09-22_fresh_biophysics/evidence/data_audit/evolution_68876/audit.py
Requires requests; no spreadsheet package. Preserves source bytes and SHA256.
"""
import collections
import hashlib
import io
import json
from pathlib import Path
import xml.etree.ElementTree as E
import zipfile
import requests

DEST = Path(__file__).resolve().parent
BASE = 'https://cdn.elifesciences.org/articles/68876/'
FILES = ['elife-68876-fig1-data1-v2.xlsx', 'elife-68876-fig2-data1-v2.xlsx',
         'elife-68876-fig3-data1-v2.xlsx', 'elife-68876-table1-data1-v2.xlsx']
NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}


def sheets(blob):
    z = zipfile.ZipFile(io.BytesIO(blob))
    shared = [''.join(t.itertext()) for t in E.fromstring(z.read('xl/sharedStrings.xml'))]
    names = [x.attrib['name'] for x in E.fromstring(z.read('xl/workbook.xml')).find('m:sheets', NS)]
    # These four workbooks use consecutively numbered worksheets in workbook order.
    for i, name in enumerate(names, 1):
        root = E.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
        rows = []
        for row in root.findall('.//m:sheetData/m:row', NS):
            cells = {}
            for cell in row:
                val = cell.find('m:v', NS)
                if val is not None:
                    col = ''.join(ch for ch in cell.get('r') if ch.isalpha())
                    cells[col] = shared[int(val.text)] if cell.get('t') == 's' else val.text
            if cells:
                rows.append(cells)
        yield name, root.find('m:dimension', NS).get('ref'), rows


manifest = {'checked_date': '2026-09-22', 'article': 'https://doi.org/10.7554/eLife.68876',
            'files': []}
for filename in FILES:
    url = BASE + filename
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    blob = response.content
    (DEST / filename).write_bytes(blob)
    entry = {'filename': filename, 'url': url, 'bytes': len(blob),
             'sha256': hashlib.sha256(blob).hexdigest(), 'sheets': []}
    for name, dimension, rows in sheets(blob):
        item = {'name': name, 'dimension': dimension, 'populated_rows_including_headers': len(rows)}
        if name == 'Fig1_C':
            headers = rows[0]
            data = [{headers[k]: v for k, v in r.items()} for r in rows[1:]]
            item.update(data_rows=len(data), columns=list(headers.values()))
            for key in ['Experiment', 'Transfer', 'Treatment_group', 'Culture', 'Treatment', 'Reader', 'Plate']:
                item[key + '_counts'] = dict(collections.Counter(row.get(key) for row in data))
            histories = collections.Counter(row.get('Lineage') for row in data)
            item['unique_lineages'] = len(histories)
            item['observations_per_lineage_distribution'] = dict(collections.Counter(histories.values()))
        entry['sheets'].append(item)
    manifest['files'].append(entry)
(DEST / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps(manifest, indent=2))
