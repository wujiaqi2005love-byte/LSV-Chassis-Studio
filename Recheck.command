#!/bin/zsh
cd "$(dirname "$0")" || exit 1
file="$1"
if [[ -z "$file" ]]; then
 file="$(osascript -e 'POSIX path of (choose file with prompt "选择 LSV-input 参数文件" of type {"public.json"})')" || exit 1
fi
exec ./Chassis.command "$file"
