#!/usr/bin/env bash
# GPU queue. First the "combine levers" experiments on the current 40-geometry set
# (PE+SDF is the best config; test augmentation now that we overfit, + per-sample non-dim).
# Then, once geometry scaling finishes, the more-data experiments (same 8 test shapes).
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
echo "QNEXT_START $(date -u)" > runs/qnext_status.txt
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/qnext_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/qnext_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/qnext_status.txt; }
# --- no new data: combine the levers on 40 geometries ---
run g_pesdf_aug       --model transolver --fourier 2.0 --sdf --aug                       --iters 80000 --tag g_pesdf_aug
run g_pesdf_unorm     --model transolver --fourier 2.0 --sdf --field-norm persample      --iters 80000 --tag g_pesdf_unorm
run g_pesdf_aug_unorm --model transolver --fourier 2.0 --sdf --aug --field-norm persample --iters 80000 --tag g_pesdf_aug_unorm
# --- more geometries (112 train vs 32, same 8 test): the biggest generalization lever ---
echo "[$(date -u +%H:%M)] waiting for geometry scaling" >> runs/qnext_status.txt
while [ ! -f runs/scale_done.flag ]; do sleep 60; done
run g_pesdf_full120     --model transolver --fourier 2.0 --sdf                --iters 100000 --tag g_pesdf_full120
run g_pesdf_aug_full120 --model transolver --fourier 2.0 --sdf --aug         --iters 100000 --tag g_pesdf_aug_full120
echo "ALL_DONE $(date -u)">>runs/qnext_status.txt; touch runs/qnext_done.flag
