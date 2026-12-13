#!/bin/zsh
cd "$(dirname "$0")" || exit 1
file="$1"
if [[ -z "$file" ]]; then
 file="$(osascript -e 'POSIX path of (choose file with prompt "选择 R5 逆向设计需求 JSON" of type {"public.json"})')" || exit 1
fi
exec ./Inverse.command --request "$file"
