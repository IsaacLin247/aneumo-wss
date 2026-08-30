#!/usr/bin/env bash
# Scale 120 -> 200 geometries. Download Aneumo 121.zip (cases 121-160) + 161.zip (161-200),
# WSS, rebuild working set preserving the same 8 test geometries.
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p data runs
echo "SCALE2_START $(date -u)" > runs/scale2_status.txt
pip install -q pyvista meshio scipy huggingface_hub 2>&1 | tail -1 >> runs/scale2_status.txt
# xet backend throws "Background writer channel closed" on this pod -> disable it, retry, serialize
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
python - <<PY >> runs/scale2_status.txt 2>&1
import time
from huggingface_hub import hf_hub_download
for z in ("121.zip","161.zip"):
    for attempt in range(5):
        try:
            hf_hub_download(repo_id="SAIS-Life-Science/Aneumo", repo_type="dataset",
                            filename=z, local_dir="data", force_download=(attempt>0))
            print(f"OK {z}"); break
        except Exception as e:
            print(f"retry {attempt} {z}: {type(e).__name__} {e}"); time.sleep(10)
    else:
        print(f"GAVE UP {z}")
PY
( cd data && for z in 121 161; do [ -f $z.zip ] && unzip -q -o $z.zip -d extracted; done )
echo "EXTRACTED $(ls data/extracted 2>/dev/null | wc -l) cases $(date -u)" >> runs/scale2_status.txt
python scripts/generate_wss.py --cases "$(seq -s, 121 200)" --conds 0.001,0.0035,0.004 --workers 100 >> runs/scale2_status.txt 2>&1
python scripts/build_working_set.py --cases 1-200 --test-cases 11,12,13,16,20,26,31,40 --skip-existing >> runs/scale2_status.txt 2>&1
N=$(ls working_set/*.npz | wc -l)
if [ "$N" -ge 600 ]; then echo "SCALE2_DONE $(date -u): $N npz" >> runs/scale2_status.txt; touch runs/scale2_done.flag; else echo "SCALE2_FAILED $(date -u): only $N npz (download/extract incomplete)" >> runs/scale2_status.txt; fi
