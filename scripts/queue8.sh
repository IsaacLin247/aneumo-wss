#!/usr/bin/env bash
# Plateau-break attempt: properly-optimized larger PE+SDF on 112 shapes (warmup + grad
# clip + lower peak LR, which the naive 512 run lacked). Does a bigger model that ACTUALLY
# trains beat the hidden-384 result (23.5% vel / 15.9% WSS)?
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
echo "Q8_START $(date -u)" > runs/q8_status.txt
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/q8_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/q8_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/q8_status.txt; }
run g_pesdf_h512_warm   --model transolver --fourier 2.0 --sdf --hidden 512 --layers 5 --warmup 4000 --grad-clip 1.0 --lr 5e-4 --iters 200000 --tag g_pesdf_h512_warm
run g_pesdf_h512L6_warm --model transolver --fourier 2.0 --sdf --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4 --iters 200000 --tag g_pesdf_h512L6_warm
echo "ALL_DONE $(date -u)">>runs/q8_status.txt; touch runs/q8_done.flag
