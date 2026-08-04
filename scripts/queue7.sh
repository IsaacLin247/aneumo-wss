#!/usr/bin/env bash
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
echo "Q7_START $(date -u)" > runs/q7_status.txt
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/q7_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/q7_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/q7_status.txt; }
# bigger PE+SDF on the 112-shape set (bigger models need more iters -> avoid the earlier
# under-optimization that made the 512 model look worse).
run g_pesdf_h384_full120 --model transolver --fourier 2.0 --sdf --hidden 384 --iters 150000 --tag g_pesdf_h384_full120
run g_pesdf_h512_full120 --model transolver --fourier 2.0 --sdf --hidden 512 --layers 6 --iters 200000 --tag g_pesdf_h512_full120
echo "ALL_DONE $(date -u)">>runs/q7_status.txt; touch runs/q7_done.flag
