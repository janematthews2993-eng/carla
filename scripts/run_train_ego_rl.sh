#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/li/桌面/safe_e2e_env/bin/python"

# Ignore SIGINT only during interpreter startup. sigint_safe_run.py restores
# Python's normal Ctrl+C handler before train_ego_rl.py starts.
trap '' INT
exec "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/sigint_safe_run.py" \
  "${PROJECT_ROOT}/train_ego_rl.py" "$@"
