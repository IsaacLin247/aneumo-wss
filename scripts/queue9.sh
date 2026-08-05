#!/usr/bin/env bash
# (A) Sensor-count sweep on the best model (512/6L +warmup, PE+SDF) — how sparse can the
# input point cloud be and still recover WSS (the clinical sparse-measurement question)?
# (B) then, once data scaling finishes, the best model on 200 geometries (more-data lever).
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
echo "Q9_START $(date -u)" > runs/q9_status.txt
BEST="--model transolver --fourier 2.0 --sdf --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4"
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/q9_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/q9_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/q9_status.txt; }
run s_sweep_5k  $BEST --n-sensors 5000  --iters 120000 --tag s_sweep_5k
run s_sweep_10k $BEST --n-sensors 10000 --iters 120000 --tag s_sweep_10k
run s_sweep_20k $BEST --n-sensors 20000 --iters 120000 --tag s_sweep_20k
echo "[$(date -u +%H:%M)] waiting for data scale to 200" >> runs/q9_status.txt
while [ ! -f runs/scale2_done.flag ]; do sleep 60; done
run g_512_full200 $BEST --iters 200000 --tag g_512_full200
echo "ALL_DONE $(date -u)">>runs/q9_status.txt; touch runs/q9_done.flag
