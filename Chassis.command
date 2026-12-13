#!/bin/zsh
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ -x /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 ]]; then
 exec /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 -m app.serve "$@"
fi
exec python3 -m app.serve "$@"
