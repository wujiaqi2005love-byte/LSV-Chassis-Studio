#!/usr/bin/env bash
# Run from a Mac with access to the Linux GPU host. No stored credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
host="${LSV_HOST:-wujiaqi@10.11.160.209}"
tmp=$(mktemp -d /tmp/lsv-ssh.XXXXXXXX)
socket="$tmp/control"
cleanup() {
    ssh -S "$socket" -O exit "$host" >/dev/null 2>&1 || true
    rmdir "$tmp" 2>/dev/null || true
}
trap cleanup EXIT
ssh -o ConnectTimeout=10 -o ControlPersist=60 -o ForwardAgent=no -M -S "$socket" -fnN "$host"
remote() { ssh -S "$socket" "$host" "$@"; }
remote 'uname -s; nvidia-smi --query-gpu=name,driver_version,memory.free --format=csv; python3 --version'
dir=$(remote 'umask 077; mktemp -d lsv-cuda.XXXXXXXX')
[[ "$dir" =~ ^lsv-cuda\.[a-zA-Z0-9]+$ ]] || exit 1
echo "Remote directory ~/$dir"
COPYFILE_DISABLE=1 tar --exclude='__pycache__' --exclude='.DS_Store' -czf - \
    src configs/platforms configs/phase5.yaml scripts/phase5_data.py scripts/run_phase5.py \
    scripts/check_phase5_solver.py scripts/phase5_selection.py scripts/remote_cuda.sh \
    results/phase5/pilot/paired.parquet pyproject.toml | remote "tar -xzf - -C '$dir'"
remote "cd '$dir' && bash scripts/remote_cuda.sh"
mkdir -p "results/$dir"
remote "cd '$dir' && tar -czf - results/phase5_cuda" | tar -xzf - -C "results/$dir"
echo "Downloaded results/$dir/results/phase5_cuda"
