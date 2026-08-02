#!/usr/bin/env bash
# Representation experiments (the D2 diagnostic's implied fix): does Fourier positional
# encoding and/or SDF-to-wall break the ~10% multi-geometry TRAIN-fit floor? All global
# frame, no aug. First 3 fit 8 shapes (floor test); last is full-32 (generalization).
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
echo "START $(date -u)" > runs/night5_status.txt
run(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n">>runs/night5_status.txt
  python scripts/run_generalization.py "$@" > "runs/gen_${n}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $n">>runs/night5_status.txt \
    || echo "[$(date -u +%H:%M)] FAIL  $n">>runs/night5_status.txt; }
run rep_pe_n8     --model transolver --n-train-geom 8 --fourier 2.0          --iters 50000 --tag rep_pe_n8
run rep_sdf_n8    --model transolver --n-train-geom 8 --sdf                  --iters 50000 --tag rep_sdf_n8
run rep_pesdf_n8  --model transolver --n-train-geom 8 --fourier 2.0 --sdf    --iters 50000 --tag rep_pesdf_n8
run rep_pesdf_full --model transolver --fourier 2.0 --sdf                    --iters 80000 --tag rep_pesdf_full
echo "ALL_DONE $(date -u)">>runs/night5_status.txt; touch runs/night5_done.flag
