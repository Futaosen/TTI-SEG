#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

clear
echo "======================================"
echo "TTI-Seg Training Status"
echo "======================================"
echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"
echo ""
echo "1️⃣ Training Process:"
if pgrep -f "scripts/training/train.py" > /dev/null; then
    PID=$(pgrep -f "scripts/training/train.py")
    echo "   ✅ Running (PID: $PID)"
    ps -p "$PID" -o pid,user,%cpu,%mem,etime,cmd | tail -1
else
    echo "   ❌ Not running"
fi
echo ""
echo "2️⃣ GPU Status:"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader | \
      awk -F, '{printf "   GPU %s (%s): %s util, %s/%s mem, %s temp, %s power\n", $1, $2, $3, $4, $5, $6, $7}'
else
  echo "   (nvidia-smi not found)"
fi
echo ""
echo "3️⃣ Latest Checkpoints:"
if ls "$REPO_ROOT"/checkpoints/*.ckpt &>/dev/null; then
    ls -lht "$REPO_ROOT"/checkpoints/*.ckpt | head -3 | awk '{printf "   %s %s %s - %s (%s)\n", $6, $7, $8, $9, $5}'
else
    echo "   No checkpoints yet"
fi
echo ""
echo "4️⃣ Recent Progress (last 3 lines):"
if ls "$REPO_ROOT"/logs/train_*.log &>/dev/null; then
    tail -3 "$REPO_ROOT"/logs/train_*.log 2>/dev/null | sed 's/^/   /'
else
    echo "   No logs found"
fi
echo ""
echo "5️⃣ WandB Dashboard:"
if ls "$REPO_ROOT"/logs/train_*.log &>/dev/null; then
    WANDB_LINK=$(grep -h "wandb.ai" "$REPO_ROOT"/logs/train_*.log 2>/dev/null | tail -1 | grep -oE 'https://[^ ]+')
    if [ -n "$WANDB_LINK" ]; then
        echo "   🔗 $WANDB_LINK"
    else
        echo "   ⏳ Link not available yet (check in a few seconds)"
    fi
else
    echo "   ⏳ Waiting for training to start..."
fi
echo ""
echo "======================================"
echo "Refresh: watch -n 5 $SCRIPT_DIR/quick_status.sh"
echo "Stop training: kill -SIGTERM \$(pgrep -f scripts/training/train.py)"
echo "======================================"
