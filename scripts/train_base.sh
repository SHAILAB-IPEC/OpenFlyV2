#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config=${1:-configs/train.json}

launch=(--standalone)
if [[ ${NNODES:-1} != 1 ]]; then
    launch=(--nnodes="$NNODES" --node-rank="${NODE_RANK:?}" --master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:-29500}")
fi
torchrun "${launch[@]}" --nproc-per-node="${NPROC_PER_NODE:-8}" train.py "$config"

if [[ ${NODE_RANK:-0} == 0 ]]; then
    python - "$config" "${BASE_LINK:-outputs/base-epoch1}" <<'PYCODE'
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

config, link = map(Path, sys.argv[1:])
output = Path(json.loads(config.read_text())["output_dir"])
step = json.loads((output / "trainer_state.json").read_text())["global_step"]
checkpoint = (output / f"checkpoint-final-{step}").resolve(strict=True)
link.parent.mkdir(parents=True, exist_ok=True)
if link.exists() and not link.is_symlink():
    raise SystemExit(f"Checkpoint alias is occupied: {link}")
with TemporaryDirectory(dir=link.parent) as tmp:
    alias = Path(tmp) / "checkpoint"
    alias.symlink_to(os.path.relpath(checkpoint, link.parent.resolve()))
    alias.replace(link)
print(f"{link} -> {checkpoint}")
PYCODE
fi
