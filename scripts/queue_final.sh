#!/usr/bin/env bash
# Post-recovery GPU queue, run SOLO (no disk/CPU-heavy work concurrent -> avoids the OOM/quota
# collisions that killed earlier runs). Waits for the geometry scale-up to finish, then:
#   1. physics overfit gate (F3, off vs on)         quick, completes the physics gate
#   2. F4 physics-constrained sparse reconstruction  the physics payoff (off vs on, sparse)
#   3. best model on the enlarged geometry set       the "more data" lever
#   4. sparse sensor sweep 500/1k/2k                  clinical how-few-sensors curve
cd /workspace/aneumo-wss && . .venv/bin/activate && mkdir -p runs
S=runs/qfinal_status.txt
echo "QFINAL_START $(date -u)" > $S
BEST="--model transolver --fourier 2.0 --sdf --hidden 512 --layers 6 --warmup 4000 --grad-clip 1.0 --lr 5e-4"
step(){ local n="$1"; shift; echo "[$(date -u +%H:%M)] START $n" >> $S
  ( "$@" ) > "runs/${n}.log" 2>&1 && echo "[$(date -u +%H:%M)] DONE  $n" >> $S \
    || echo "[$(date -u +%H:%M)] FAIL  $n" >> $S; }

echo "[$(date -u +%H:%M)] waiting for scale2_done.flag" >> $S
while [ ! -f runs/scale2_done.flag ]; do sleep 60; done
NGEOM=$(( $(ls working_set/*.npz | wc -l) / 3 ))
echo "[$(date -u +%H:%M)] scaling done: $NGEOM geoms" >> $S

# 1. physics overfit gate (off vs on)
step gate_final bash scripts/gate_both.sh

# 2. F4 physics-constrained sparse reconstruction (single geometry, off vs on)
step f4_sparse python -u scripts/physics_sparse_recon.py --device cuda --iters 6000 \
  --hidden 256 --layers 4 --phys-weight 3.0 --sensors 2000 500 200

# 3. best model on the enlarged geometry set (more-data lever)
step g_512_scaled python scripts/run_generalization.py $BEST --iters 150000 --tag g_512_scaled

# 4. sparse sensor sweep (5k already ~= full density; probe the sparse end)
step s_sweep_500 python scripts/run_generalization.py $BEST --n-sensors 500  --iters 70000 --tag s_sweep_500
step s_sweep_1k  python scripts/run_generalization.py $BEST --n-sensors 1000 --iters 70000 --tag s_sweep_1k
step s_sweep_2k  python scripts/run_generalization.py $BEST --n-sensors 2000 --iters 70000 --tag s_sweep_2k

echo "QFINAL_DONE $(date -u)" >> $S; touch runs/qfinal_done.flag
