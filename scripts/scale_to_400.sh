#!/usr/bin/env bash
# Scale 200 -> 400 geometries. Frees the raw VTK for cases 1-200 (their npz already exist),
# then downloads archives 201/241/281/321/361.zip (cases 201-400), extracting + deleting each
# zip immediately to stay under the RunPod volume quota. xet backend disabled (it hangs here).
cd /workspace/aneumo-wss && . .venv/bin/activate
S=runs/scale4_status.txt
echo "SCALE4_START $(date -u)" > $S
export HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0
rm -f runs/scale4_done.flag
for c in $(seq 1 200); do rm -rf "data/extracted/$c"; done      # raw for 1-200 no longer needed
rm -f data/*.zip data/.cache/huggingface/download/*.lock 2>/dev/null
echo "after cleanup: data=$(du -sh data 2>/dev/null|cut -f1), extracted=$(ls data/extracted 2>/dev/null|wc -l)" >> $S
for Z in 201 241 281 321 361; do
  python - >> $S 2>&1 <<PY
import time
from huggingface_hub import hf_hub_download
for a in range(5):
    try:
        hf_hub_download(repo_id="SAIS-Life-Science/Aneumo", repo_type="dataset",
                        filename="${Z}.zip", local_dir="data", force_download=(a>0))
        print("OK ${Z}.zip"); break
    except Exception as e:
        print("retry", a, "${Z}", type(e).__name__, str(e)[:80]); time.sleep(10)
else:
    print("GAVE UP ${Z}.zip")
PY
  if [ -f data/${Z}.zip ]; then unzip -q -o data/${Z}.zip -d data/extracted >> $S 2>&1; rm -f data/${Z}.zip; fi
  echo "after ${Z}: extracted=$(ls data/extracted|wc -l) cases, data=$(du -sh data 2>/dev/null|cut -f1)" >> $S
done
python scripts/generate_wss.py --cases "$(seq -s, 201 400)" --conds 0.001,0.0035,0.004 --workers 64 >> $S 2>&1
python scripts/build_working_set.py --cases 1-400 --test-cases 11,12,13,16,20,26,31,40 --skip-existing >> $S 2>&1
N=$(ls working_set/*.npz | wc -l)
echo "SCALE4_FINAL npz=$N ($((N/3)) geoms) $(date -u)" >> $S
touch runs/scale4_done.flag
