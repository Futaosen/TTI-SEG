#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

LATEST_LOG=$(ls -t "$REPO_ROOT"/logs/train_*.log 2>/dev/null | head -1)
if [ -z "${LATEST_LOG:-}" ]; then
    echo "❌ No training logs found"
    exit 1
fi
echo "======================================"
echo "Viewing: $LATEST_LOG"
echo "======================================"
echo "Press Ctrl+C to stop"
echo ""
tail -n 50 -f "$LATEST_LOG" | grep --line-buffered -E "epoch|Epoch|loss|mIoU|GPU|wandb|Error|error|Exception"
