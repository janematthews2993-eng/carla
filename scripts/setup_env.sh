#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="/home/li/桌面/safe_e2e_env"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

python3 -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install --upgrade pip setuptools wheel
"$ENV_DIR/bin/python" -m pip install -r "$PROJECT_ROOT/requirements.txt"
"$ENV_DIR/bin/python" -m pip check
"$ENV_DIR/bin/python" "$PROJECT_ROOT/scripts/check_system.py"
