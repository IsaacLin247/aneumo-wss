#!/usr/bin/env bash
# Round-1 improvement screening (200 geoms, 90k iters, matched cosine schedule). All pure flags.
# Judge each on global te_wss (goal a) AND scripts/analyze_model.py wss_lowshear (goal b), separately.
# Per-run local /dev/shm checkpoints so analyze_model can run per experiment.
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
export CKPT_DIR=/dev/shm/ckpts
S=runs/round1_status.txt
echo "ROUND1_START $(date -u)" > $S
B="--model transolver --hidden 512 --layers 6 --fourier 2.0 --sdf --warmup 4000 --grad-clip 1.0 --lr 5e-4 --iters 90000"
run(){ local tag="$1"; shift; echo "[$(date -u +%H:%M)] START $tag" >> $S
  python -u scripts/run_generalization.py $B "$@" --tag "$tag" > "runs/exp_${tag}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $tag $(grep -oE 'te_wss [0-9.]+' runs/exp_${tag}.log | tail -1)" >> $S \
    || echo "[$(date -u +%H:%M)] FAIL  $tag" >> $S; }
run r1_base90k                                        # E0 anchor (matched control)
run r1_relw02   --wss-loss relweight --wss-relw0 0.2  # E1 sac fix (judge on wss_lowshear)
run r1_slices64 --slices 64                           # E2 physics-attention token resolution
run r1_wd05     --weight-decay 0.05                   # E3 generalization gap
run r1_fsig15   --fourier 1.5                         # E4 lower PE bandwidth (less memorization)
run r1_wssw3    --wss-weight 3.0                      # E5 WSS-term upweight
echo "ROUND1_DONE $(date -u)" >> $S; touch runs/round1_done.flag
