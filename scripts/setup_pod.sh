#!/usr/bin/env bash
# Run ON the RunPod box (from the cloned repo root). Self-contained: installs deps,
# pulls Aneumo from HuggingFace (license-respecting — no redistribution), regenerates
# WSS labels + working set with the same deterministic code as local. Idempotent-ish.
set -eo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)

WORK_CASES="1 9 10 20 30 36 40"
CASES_CSV="1,9,10,20,30,36,40"
CONDS_CSV="0.001,0.0035,0.004"

# venv inheriting the image torch (2.8/cu128)
if [ ! -d .venv ]; then python3 -m venv --system-site-packages .venv; fi
. .venv/bin/activate
pip install -q --upgrade pip
pip install -q pyyaml scipy meshio pyvista huggingface_hub numpy 2>&1 | tail -1
python -c "import torch;print('torch',torch.__version__,torch.cuda.is_available(),torch.cuda.device_count())"

# data
mkdir -p data/extracted
if [ ! -f data/1.zip ] && [ ! -d data/extracted/1 ]; then
  python - <<PY
from huggingface_hub import snapshot_download
snapshot_download(repo_id="SAIS-Life-Science/Aneumo", repo_type="dataset",
                  allow_patterns=["1.zip"], local_dir="data")
PY
fi
if [ ! -d data/extracted/1 ]; then
  echo "[setup] extracting cases $WORK_CASES"
  PAT=""; for c in $WORK_CASES; do PAT="$PAT $c/*"; done
  ( cd data && unzip -q -o 1.zip $PAT -d extracted )
fi
echo "[setup] extracted cases: $(ls data/extracted | tr '\n' ' ')"

# WSS labels + working set
python scripts/generate_wss.py --cases "$CASES_CSV" --conds "$CONDS_CSV" --workers 32
python scripts/make_working_set.py
echo "[setup] working set: $(ls working_set/*.npz 2>/dev/null | wc -l) samples"
echo "[setup] DONE"
