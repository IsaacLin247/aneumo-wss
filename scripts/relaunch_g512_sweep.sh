#!/usr/bin/env bash
# Relaunch the more-data run + sparse sweep after the flaky mfs volume killed queue_final
# mid-g_512_scaled (gate + F4 already completed). Checkpoints to LOCAL disk (/root/ckpts,
# not the mfs volume) to avoid the 47MB checkpoint write that likely triggered the kill;
# only the small CSV log stays on /workspace so progress is readable.
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
export CKPT_DIR=/dev/shm/ckpts        # checkpoints to local RAM disk, not the network volume
mkdir -p "$CKPT_DIR"
S=runs/qrelaunch_status.txt
echo "QRELAUNCH_START $(date -u)" > $S
BEST="--model transolver --fourier 2.0 --sdf --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4"
step(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n" >> $S
  ( "$@" ) > "runs/${n}.log" 2>&1 && echo "[$(date -u +%H:%M)] DONE  $n" >> $S \
    || echo "[$(date -u +%H:%M)] FAIL  $n" >> $S; }
step g_512_scaled python scripts/run_generalization.py $BEST --iters 150000 --tag g_512_scaled
step s_sweep_500 python scripts/run_generalization.py $BEST --n-sensors 500  --iters 70000 --tag s_sweep_500
step s_sweep_1k  python scripts/run_generalization.py $BEST --n-sensors 1000 --iters 70000 --tag s_sweep_1k
step s_sweep_2k  python scripts/run_generalization.py $BEST --n-sensors 2000 --iters 70000 --tag s_sweep_2k
echo "QRELAUNCH_DONE $(date -u)" >> $S; touch runs/qrelaunch_done.flag
