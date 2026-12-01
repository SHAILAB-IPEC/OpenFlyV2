#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config=${1:-configs/mam_msp.json}

launch=(--standalone)
if [[ ${NNODES:-1} != 1 ]]; then
    launch=(--nnodes="$NNODES" --node-rank="${NODE_RANK:?}" --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}")
fi
exec torchrun "${launch[@]}" --nproc-per-node="${NPROC_PER_NODE:-8}" train.py "$config"
