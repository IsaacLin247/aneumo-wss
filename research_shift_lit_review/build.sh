#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python3 - <<'PY'
from pathlib import Path
root = Path('.')
parts = ['foundations_references.bib', 'hemodynamics_references.bib', 'methods_references.bib', 'forward_references.bib']
text = '\n\n'.join((root / 'evidence' / p).read_text() for p in parts)
(root / 'references.bib').write_text('% Assembled by build.sh from evidence/*_references.bib\n' + text)
PY
latexmk -pdf -interaction=nonstopmode -halt-on-error literature_review.tex
