#!/bin/zsh
cd "$(dirname "$0")" || exit 1
folder="$1"
if [[ -z "$folder" ]]; then
 folder="$(osascript -e 'POSIX path of (choose folder with prompt "选择车辆与零件目录 CSV 文件夹")')" || exit 1
fi
export PYTHONPATH=src:. VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m app.catalog "$folder" || { echo '请检查上方报错及 CSV 单位'; read -k 1; exit 1; }
