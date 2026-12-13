#!/bin/zsh
cd "$(dirname "$0")" || exit 1
export PYTHONPATH=src:. VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
args=()
if (( $# )); then
 args=("$@")
else
 echo 'R4 虚拟试车 · 留空使用默认值'
 read 'sourceChoice?1 四款基型与示例目录   2 自选零件目录 [1]  '
 if [[ "$sourceChoice" == 2 ]]; then
  folder="$(osascript -e 'POSIX path of (choose folder with prompt "选择按 R3 模板填写的车辆和零件目录")')" || exit 1
  args+=(--folder "$folder")
 fi
 read 'roadSeed?随机路面种子 [42]  '
 read 'roadGrade?路面等级 B/C/D/E [各车型默认]  '
 read 'hump?障碍高度 mm [各车型默认]  '
 read 'velocity?越障速度 km/h [各车型默认]  '
 [[ -n "$roadSeed" ]] && args+=(--seed "$roadSeed")
 [[ -n "$roadGrade" ]] && args+=(--grade "$roadGrade")
 [[ -n "$hump" ]] && args+=(--height-mm "$hump")
 [[ -n "$velocity" ]] && args+=(--obstacle-kmh "$velocity")
fi
python3 -m app.drive "${args[@]}" || { echo '试验未完成，请检查输入及上面的提示。'; read -k 1; exit 1; }
