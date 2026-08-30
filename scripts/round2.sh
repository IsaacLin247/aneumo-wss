#!/usr/bin/env bash
# Round 2: combine the Round-1 winners at FULL 200k length (the beat-13.8% attempt).
#   Foundation = Fourier sigma 1.5 (E4, best all-around) + relweight WSS loss (E1, the sac fix).
# Per-run local /dev/shm checkpoints. Judge on global te_wss AND analyze_model wss_lowshear.
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
export CKPT_DIR=/dev/shm/ckpts
S=runs/round2_status.txt
echo "ROUND2_START $(date -u)" > $S
B="--model transolver --hidden 512 --layers 6 --fourier 1.5 --sdf --warmup 4000 --grad-clip 1.0 --lr 5e-4"
run(){ local tag="$1"; shift; echo "[$(date -u +%H:%M)] START $tag" >> $S
  python -u scripts/run_generalization.py $B "$@" --tag "$tag" > "runs/exp_${tag}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $tag $(grep -E 'it +[0-9]' runs/exp_${tag}.log | tail -1 | grep -oE 'wss [0-9.]+$')" >> $S \
    || echo "[$(date -u +%H:%M)] FAIL  $tag" >> $S; }
# 1) the deliverable: fourier1.5 + relweight at full length (both goals)
run r2_combo        --wss-loss relweight --wss-relw0 0.2 --iters 200000
# 2) cheap screen: push Fourier bandwidth lower still (1.5 helped -> does 1.25?)
run r2_f125         --fourier 1.25 --iters 90000
# 3) global-WSS push variant: + moderate WSS-term upweight
run r2_combo_wssw   --wss-loss relweight --wss-relw0 0.2 --wss-weight 2.0 --iters 200000
echo "ROUND2_DONE $(date -u)" >> $S; touch runs/round2_done.flag
