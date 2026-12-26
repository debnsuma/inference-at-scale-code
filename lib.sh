# Shared by every chapter's run.sh. Not meant to be run on its own.
#
#   run <name> <command ...>
#
# runs the command, shows what it prints, and keeps a copy of the output and of the
# numbers the script saved in results/<machine>/<chapter>/.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)   # the folder that holds the chapters
TAG=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | awk 'NR==1' \
    | tr '[:upper:]' '[:lower:]' | sed -E 's/[^a-z0-9]+/-/g; s/^-//; s/-$//')
TAG=${TAG:-cpu}
mkdir -p "results/$TAG"
uv run python -c "
import json, torch
gpu = torch.cuda.is_available()
print(json.dumps({'gpu': torch.cuda.get_device_name(0) if gpu else 'CPU',
                  'gpu_count': torch.cuda.device_count(),
                  'memory_gb': round(torch.cuda.mem_get_info()[1] / 2**30, 1) if gpu else 0,
                  'torch': torch.__version__}))
" > "results/$TAG/machine.json"

run() {
    local name=$1
    shift
    local out="results/$TAG/$CHAPTER"
    mkdir -p "$out"
    rm -f "$HERE/$CHAPTER"/*.json   # a stale file from a run by hand must not be filed under this name
    echo
    echo "\$ $*"
    "$@" | tee "$out/$name.txt"
    for saved in "$HERE/$CHAPTER"/*.json; do
        [ -f "$saved" ] && mv "$saved" "$out/$name.json"
    done
    return 0
}
