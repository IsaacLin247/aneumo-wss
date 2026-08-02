#!/usr/bin/env bash
# Overfit sweep + capacity diagnostic (Phase D2 capacity question). Waits for the
# centering sweep (night2) to finish so it owns the GPU. All runs: centered, no aug.
#   Overfit sweep : fit N shapes at base capacity -> does TRAIN error rise with N?
#   Capacity diag : fix N=8, grow the model -> does TRAIN error drop with capacity?
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
while [ ! -f runs/night2_done.flag ]; do sleep 120; done
echo "START $(date -u)" > runs/night4_status.txt
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/night4_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/night4_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/night4_status.txt; }
# --- overfit sweep: base capacity (256/5/32), vary #geometries ---
run osweep_n2 --model transolver --n-train-geom 2 --iters 25000 --tag osweep_n2
run osweep_n4 --model transolver --n-train-geom 4 --iters 35000 --tag osweep_n4
run osweep_n8 --model transolver --n-train-geom 8 --iters 50000 --tag osweep_n8
# --- capacity diagnostic: fixed N=8, grow the model ---
run cap_h384_n8  --model transolver --n-train-geom 8 --hidden 384 --iters 50000 --tag cap_h384_n8
run cap_big_n8   --model transolver --n-train-geom 8 --hidden 512 --layers 6 --slices 64 --iters 50000 --tag cap_big_n8
echo "ALL_DONE $(date -u)">>runs/night4_status.txt; touch runs/night4_done.flag
