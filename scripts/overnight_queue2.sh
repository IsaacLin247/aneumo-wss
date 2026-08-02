#!/usr/bin/env bash
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
echo "START $(date -u)" > runs/night2_status.txt
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/night2_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/night2_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/night2_status.txt; }
run transolver_base_c --model transolver       --iters 80000 --tag transolver_base_c
run transolver_aug_c  --model transolver --aug --iters 80000 --tag transolver_aug_c
run deeponet_base_c   --model deeponet         --iters 60000 --tag deeponet_base_c
echo "ALL_DONE $(date -u)">>runs/night2_status.txt; touch runs/night2_done.flag
