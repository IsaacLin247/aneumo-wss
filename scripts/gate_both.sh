#!/usr/bin/env bash
# Physics overfit gate: physics-OFF (data-only baseline) vs physics-ON, same geometry.
# Shows whether the NS-residual loss actually reduces the model's own residual.
cd /workspace/aneumo-wss && . .venv/bin/activate
echo "########## PHYSICS OFF (data-only baseline) ##########"
python -u scripts/physics_overfit_gate.py --device cuda --iters 4000 --hidden 256 --layers 4 \
  --phys-weight 0 --tag off
echo "########## PHYSICS ON (weight 2.0) ##########"
python -u scripts/physics_overfit_gate.py --device cuda --iters 4000 --hidden 256 --layers 4 \
  --phys-weight 2.0 --tag on
echo "########## GATE_BOTH_DONE ##########"
