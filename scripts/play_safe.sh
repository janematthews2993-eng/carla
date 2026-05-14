#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="/home/li/桌面/safe_e2e_env"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "$ENV_DIR/bin/python" "$PROJECT_ROOT/train_safe.py" \
  --play \
  --scenario all \
  --enable-display \
  --no-carla-render-offscreen \
  "$@"
