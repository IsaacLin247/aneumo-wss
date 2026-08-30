### Reproduce

```bash
python -m venv .venv && . .venv/bin/activate
pip install numpy torch pyyaml pyvista scipy meshio matplotlib
bash scripts/setup_pod.sh
python scripts/validate_wss_poiseuille.py
python scripts/overfit_gate.py --model both --sample 1_m0.0035 --iters 40000
```
