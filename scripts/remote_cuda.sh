#!/usr/bin/env bash
# Linux, Python 3.11+, NVIDIA driver, CUDA 12.x or 13.x. Stop on any failed validation.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -c 'import sys; assert sys.version_info >= (3,11), "Python 3.11+ required"'
python3 -m venv .venv
source .venv/bin/activate
major=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\).*/\1/p' | head -1)
case "$major" in
    12|13) ;;
    *) echo "Could not detect CUDA 12/13 driver capability. Check nvidia-smi."; exit 1 ;;
esac
python -m pip install "cupy-cuda${major}x[ctk]" "numpy>=2" scipy pandas pyarrow pyyaml scikit-learn xgboost joblib
export PYTHONPATH=src LSV_BACKEND=cuda OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'import cupy as cp; cp.show_config(); print(cp.cuda.Device().compute_capability)'
python scripts/check_phase5_solver.py --backend cuda
python scripts/phase5_data.py --mode pilot
python scripts/run_phase5.py --mode pilot
python -m pip freeze > results/phase5_cuda/environment.txt
