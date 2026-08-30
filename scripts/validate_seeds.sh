#!/usr/bin/env bash
# Statistical validation: is the campaign's gain real, or seed noise?
# Paired seed replication of PLAIN (pre-campaign: fourier 2.0, mse WSS loss) vs COMBO
# (fourier 1.5 + relweight) on the SAME 200-geometry split, seeds {0,1,2}, 90k iters.
# -> mean +/- std test WSS per config; if COMBO's spread sits clearly below PLAIN's, the gain
# is real. Runs AFTER Round 2 (serial GPU). Resilient: skips any (config,seed) already at 90k.
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
export CKPT_DIR=/dev/shm/ckpts
S=runs/validate_status.txt
echo "VALIDATE_START $(date -u)" > $S
echo "[$(date -u +%H:%M)] waiting for round2_done.flag" >> $S
while [ ! -f runs/round2_done.flag ]; do sleep 120; done
echo "[$(date -u +%H:%M)] Round 2 done; starting seed replication" >> $S
PLAIN="--model transolver --fourier 2.0 --sdf --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4 --iters 90000"
COMBO="--model transolver --fourier 1.5 --sdf --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4 --wss-loss relweight --wss-relw0 0.2 --iters 90000"
run(){ local tag="$1"; shift
  if grep -q "it  90000" "runs/exp_${tag}.log" 2>/dev/null; then echo "[skip] $tag already done" >> $S; return; fi
  echo "[$(date -u +%H:%M)] START $tag" >> $S
  python -u scripts/run_generalization.py "$@" --tag "$tag" > "runs/exp_${tag}.log" 2>&1 \
    && echo "[$(date -u +%H:%M)] DONE  $tag $(grep -E 'it +[0-9]' runs/exp_${tag}.log | tail -1 | grep -oE 'wss [0-9.]+$')" >> $S \
    || echo "[$(date -u +%H:%M)] FAIL  $tag" >> $S; }
# interleave configs per seed so a pod death still leaves PAIRED data for completed seeds
for s in 0 1 2; do
  run val_plain_s$s $PLAIN --seed $s
  run val_combo_s$s $COMBO --seed $s
done
echo "VALIDATE_DONE $(date -u)" >> $S; touch runs/validate_done.flag
