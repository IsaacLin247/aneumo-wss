#!/usr/bin/env bash
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
while [ ! -f runs/night2_done.flag ]; do sleep 120; done   # wait for centering sweep
echo "START $(date -u)" > runs/night3_status.txt
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/night3_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/night3_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/night3_status.txt; }
run transolver_c_nw      --model transolver       --iters 80000 --nearwall 8 --tag transolver_c_nw
run transolver_c_sdf     --model transolver --sdf --iters 80000 --tag transolver_c_sdf
run transolver_augc_sdfnw --model transolver --aug --sdf --nearwall 8 --iters 80000 --tag transolver_augc_sdfnw
echo "ALL_DONE $(date -u)">>runs/night3_status.txt; touch runs/night3_done.flag
