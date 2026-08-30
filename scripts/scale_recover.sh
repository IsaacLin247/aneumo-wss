#!/usr/bin/env bash
# Recover the 200-geometry scale-up after "Disk quota exceeded" on the RunPod volume.
# The raw VTK + zips for cases 1-120 are dead weight (their working_set npz already exist),
# so free them, then extract 121.zip (cases 121-160), retry 161.zip (161-200), deleting each
# zip right after extraction to keep peak disk low. Threshold 480 npz (160 geoms) counts as
# success so a second 161.zip failure still leaves us a useful 120->160 increase.
cd /workspace/aneumo-wss && . .venv/bin/activate
S=runs/scale_recover_status.txt
echo "RECOVER_START $(date -u)" > $S
# --- free space: raw VTK for already-built cases (41-120) + already-extracted zips ---
for c in $(seq 41 120); do rm -rf "data/extracted/$c"; done
rm -f data/41.zip data/81.zip data/.cache/huggingface/download/161.zip.lock
echo "after cleanup: data=$(du -sh data | cut -f1), extracted cases=$(ls data/extracted 2>/dev/null | wc -l)" >> $S
# --- extract 121.zip -> cases 121-160, then drop the zip ---
if [ -f data/121.zip ]; then unzip -q -o data/121.zip -d data/extracted >> $S 2>&1; rm -f data/121.zip; fi
echo "after 121 extract: $(ls data/extracted | wc -l) cases, data=$(du -sh data | cut -f1)" >> $S
# --- download + extract 161.zip -> cases 161-200 (xet backend disabled; retry) ---
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
python - >> $S 2>&1 <<'PY'
import time
from huggingface_hub import hf_hub_download
for a in range(6):
    try:
        hf_hub_download(repo_id="SAIS-Life-Science/Aneumo", repo_type="dataset",
                        filename="161.zip", local_dir="data", force_download=(a > 0))
        print("OK 161.zip"); break
    except Exception as e:
        print(f"retry {a} 161.zip: {type(e).__name__} {e}"); time.sleep(10)
else:
    print("GAVE UP 161.zip")
PY
if [ -f data/161.zip ]; then unzip -q -o data/161.zip -d data/extracted >> $S 2>&1; rm -f data/161.zip; fi
echo "after 161 extract: $(ls data/extracted | wc -l) cases, data=$(du -sh data | cut -f1)" >> $S
# --- WSS for the new cases, then (re)build the working set (skip existing 1-120) ---
python scripts/generate_wss.py --cases "$(seq -s, 121 200)" --conds 0.001,0.0035,0.004 --workers 100 >> $S 2>&1
python scripts/build_working_set.py --cases 1-200 --test-cases 11,12,13,16,20,26,31,40 --skip-existing >> $S 2>&1
N=$(ls working_set/*.npz | wc -l)
echo "FINAL npz=$N ($((N/3)) geoms) $(date -u)" >> $S
if [ "$N" -ge 480 ]; then touch runs/scale2_done.flag; echo "SCALE_DONE" >> $S; else echo "SCALE_PARTIAL" >> $S; fi
