#!/usr/bin/env bash
# Scale 40 -> 120 geometries (CPU). Downloads Aneumo archives 41.zip (cases 41-80) and
# 81.zip (81-120) from HuggingFace, generates validated WSS, rebuilds the working set
# PRESERVING the 8 held-out test geometries (so more-data is a clean comparison).
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p data runs
echo "SCALE_START $(date -u)" > runs/scale_status.txt
pip install -q pyvista meshio scipy huggingface_hub 2>&1 | tail -1 >> runs/scale_status.txt
python - <<PY >> runs/scale_status.txt 2>&1
from huggingface_hub import snapshot_download
snapshot_download(repo_id="SAIS-Life-Science/Aneumo", repo_type="dataset",
                  allow_patterns=["41.zip","81.zip"], local_dir="data")
PY
( cd data && for z in 41 81; do [ -f $z.zip ] && unzip -q -o $z.zip -d extracted; done )
echo "EXTRACTED $(ls data/extracted 2>/dev/null | wc -l) cases $(date -u)" >> runs/scale_status.txt
python scripts/generate_wss.py --cases "$(seq -s, 41 120)" --conds 0.001,0.0035,0.004 --workers 100 >> runs/scale_status.txt 2>&1
python scripts/build_working_set.py --cases 1-120 --test-cases 11,12,13,16,20,26,31,40 --skip-existing >> runs/scale_status.txt 2>&1
echo "SCALE_DONE $(date -u): $(ls working_set/*.npz | wc -l) npz" >> runs/scale_status.txt
touch runs/scale_done.flag
