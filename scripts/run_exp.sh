#!/usr/bin/env bash
# Run a single generalization experiment SOLO, detached, with per-run local-disk checkpoints
# (insulated from the flaky network volume). Usage: run_exp.sh <tag> <run_generalization args...>
cd /workspace/aneumo-wss && . .venv/bin/activate
export CKPT_DIR=/dev/shm/ckpts
tag="$1"; shift
echo "[$(date -u +%H:%M)] START $tag" >> runs/exp_status.txt
python -u scripts/run_generalization.py "$@" --tag "$tag" > "runs/exp_${tag}.log" 2>&1 \
  && echo "[$(date -u +%H:%M)] DONE  $tag" >> runs/exp_status.txt \
  || echo "[$(date -u +%H:%M)] FAIL  $tag" >> runs/exp_status.txt
