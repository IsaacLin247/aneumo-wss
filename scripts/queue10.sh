#!/usr/bin/env bash
# Sensor-count sweep probing the SPARSE end (5k already ~= full density: 20.6% vel / 15% WSS).
# Clinical question: how few input sensors can still recover held-out WSS? Then, once the
# 200-geometry working set is ready (scale2_done.flag), run the best model on 200 shapes.
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
echo "Q10_START $(date -u)" > runs/q10_status.txt
BEST="--model transolver --fourier 2.0 --sdf --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4"
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/q10_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/q10_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/q10_status.txt; }
# sparse end (plateaus by ~70k -> 90k iters is plenty)
run s_sweep_500  $BEST --n-sensors 500   --iters 90000 --tag s_sweep_500
run s_sweep_1k   $BEST --n-sensors 1000  --iters 90000 --tag s_sweep_1k
run s_sweep_2k   $BEST --n-sensors 2000  --iters 90000 --tag s_sweep_2k
run s_sweep_10k  $BEST --n-sensors 10000 --iters 90000 --tag s_sweep_10k
# best model on 200 geometries once data scaling finishes (more-data lever)
echo "[$(date -u +%H:%M)] waiting for scale2_done.flag" >> runs/q10_status.txt
while [ ! -f runs/scale2_done.flag ]; do sleep 60; done
run g_512_full200 $BEST --iters 200000 --tag g_512_full200
echo "ALL_DONE $(date -u)">>runs/q10_status.txt; touch runs/q10_done.flag
