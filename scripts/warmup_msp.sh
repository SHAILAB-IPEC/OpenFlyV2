#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec python -m training.pretrain_msp "${1:-configs/msp_head.json}" --fit-components
