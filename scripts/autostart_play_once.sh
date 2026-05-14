#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/li/桌面/safe-e2e-driving-main"
AUTOSTART_FILE="$HOME/.config/autostart/safe-e2e-play-once.desktop"
LOG_DIR="$PROJECT_ROOT/logs"
LOG_FILE="$LOG_DIR/play_autostart_$(date +%Y%m%d-%H%M%S).log"

rm -f "$AUTOSTART_FILE"
mkdir -p "$LOG_DIR"
cd "$PROJECT_ROOT"

{
  echo "Started: $(date -Is)"
  echo "Waiting for NVIDIA driver..."
  for _ in $(seq 1 60); do
    if nvidia-smi >/dev/null 2>&1; then
      nvidia-smi
      break
    fi
    sleep 2
  done

  echo "Running trained-model playback..."
  ./scripts/play_safe.sh --play_episodes "${PLAY_EPISODES:-1}"
} 2>&1 | tee "$LOG_FILE"

status=${PIPESTATUS[0]}
echo "Exit status: $status" | tee -a "$LOG_FILE"
echo "Log: $LOG_FILE"
read -r -p "Press Enter to close this terminal..." _
exit "$status"
