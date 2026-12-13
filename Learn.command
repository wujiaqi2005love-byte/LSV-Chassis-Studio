#!/bin/zsh
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m app.r7 "$@" || { echo '计算未完成，请检查参数或依赖。'; if [[ -t 0 ]]; then read -k 1; fi; exit 1; }
