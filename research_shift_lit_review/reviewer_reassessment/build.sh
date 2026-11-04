#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 - <<'PY'
from pathlib import Path
parts = [Path('evidence/reviewer_sources.bib'), Path('evidence/identifiability.bib'), Path('evidence/instability.bib'), Path('evidence/robust_phenotype.bib'), Path('../evidence/methods_references.bib'), Path('../evidence/hemodynamics_references.bib'), Path('../evidence/forward_references.bib')]
import re
seen=set()
records=[]
for p in parts:
    text=p.read_text()
    for chunk in re.split(r'(?m)(?=^@)',text):
        match=re.match(r'@\w+\{([^,]+),',chunk)
        if match and match[1].casefold() not in seen:
            records.append(chunk.strip())
            seen.add(match[1].casefold())
Path('references.bib').write_text('% Assembled by build.sh; only cited entries print.\n\n'+'\n\n'.join(records)+'\n')
PY
latexmk -pdf -interaction=nonstopmode -halt-on-error reassessment.tex
