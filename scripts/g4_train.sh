#!/usr/bin/env bash
# Best config (Fourier 1.25 + relweight) on the enlarged 400-geometry set. Waits for the data
# pipeline (scale4_done.flag), then trains SOLO on GPU. Local /dev/shm checkpoint.
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
export CKPT_DIR=/dev/shm/ckpts
S=runs/g4_status.txt
echo "G4_START $(date -u)" > $S
echo "[$(date -u +%H:%M)] waiting for scale4_done.flag" >> $S
while [ ! -f runs/scale4_done.flag ]; do sleep 120; done
NGEOM=$(( $(ls working_set/*.npz | wc -l) / 3 ))
echo "[$(date -u +%H:%M)] scaling done: $NGEOM geoms; starting g4_scaled" >> $S
python -u scripts/run_generalization.py --model transolver --fourier 1.25 --sdf \
  --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4 \
  --wss-loss relweight --wss-relw0 0.2 --iters 200000 --tag g4_scaled > runs/exp_g4_scaled.log 2>&1 \
  && echo "[$(date -u +%H:%M)] DONE g4_scaled $(grep -E 'it +[0-9]' runs/exp_g4_scaled.log|tail -1|grep -oE 'wss [0-9.]+$')" >> $S \
  || echo "[$(date -u +%H:%M)] FAIL g4_scaled" >> $S
touch runs/g4_done.flag
