#!/usr/bin/env bash
set -euo pipefail
cd /workspace/aneumo-wss_replication_20261010
uv venv --python 3.11 .venv-abgatr
uv pip install --python .venv-abgatr/bin/python torch==2.5.1+cu124 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv-abgatr/bin/python -r requirements-abgatr.txt -r requirements-benchmark.txt --find-links https://data.pyg.org/whl/torch-2.5.0+cu124.html
uv pip freeze --python .venv-abgatr/bin/python > runs/setup_20261010/environment.lock.txt
.venv-abgatr/bin/python scripts/check_abgatr.py --device cuda > runs/setup_20261010/cuda_check.json
