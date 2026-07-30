#!/usr/bin/env bash
# Overnight D2/D3 experiment queue (run on the pod, in tmux). Sequential on one GPU;
# each experiment checkpoints + writes result.json. Priority-ordered so the key
# aug-vs-noaug and Transolver-vs-DeepONet comparisons land first.
cd /workspace/aneumo-wss
. .venv/bin/activate
mkdir -p runs
echo "START $(date -u)" > runs/overnight_status.txt

run () {  # name, args...
  local name="$1"; shift
  echo "[$(date -u +%H:%M)] START $name" >> runs/overnight_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${name}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $name" >> runs/overnight_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $name" >> runs/overnight_status.txt
}

# 1-2: the augmentation ablation (same iters, only difference is --aug)
run transolver_base --model transolver          --iters 80000  --tag transolver_base
run transolver_aug  --model transolver --aug     --iters 80000  --tag transolver_aug
# 3: head-to-head baseline
run deeponet_base   --model deeponet             --iters 60000  --tag deeponet_base
# 4: sensor-count study on the augmented Transolver (Phase D5)
run transolver_aug_s10k --model transolver --aug --n-sensors 10000 --iters 80000 --tag transolver_aug_s10k
# 5 (stretch): longer augmented run for the best headline number
run transolver_aug_long --model transolver --aug --iters 150000 --tag transolver_aug_long

echo "ALL_DONE $(date -u)" >> runs/overnight_status.txt
touch runs/overnight_done.flag
