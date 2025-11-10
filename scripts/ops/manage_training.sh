#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

show_menu() {
    clear
    echo "======================================"
    echo "TTI-Seg Training Manager"
    echo "======================================"
    echo ""
    echo "1) Show status"
    echo "2) View logs (filtered)"
    echo "3) View full logs"
    echo "4) Watch GPU usage"
    echo "5) List checkpoints"
    echo "6) Get WandB link"
    echo "7) Stop training (graceful)"
    echo "8) Force stop training"
    echo "9) Exit"
    echo ""
    read -p "Select option: " choice
    case $choice in
        1) "$SCRIPT_DIR"/quick_status.sh; read -p "Press Enter to continue..." ;;
        2) "$SCRIPT_DIR"/view_logs.sh ;;
        3) tail -f "$REPO_ROOT"/logs/train_*.log ;;
        4) watch -n 2 nvidia-smi ;;
        5) ls -lht "$REPO_ROOT"/checkpoints/*.ckpt 2>/dev/null | head -10; read -p "Press Enter..." ;;
        6) grep "wandb.ai" "$REPO_ROOT"/logs/train_*.log | tail -1; read -p "Press Enter..." ;;
        7) if pgrep -f scripts/training/train.py > /dev/null; then echo "Stopping training gracefully..."; kill -SIGTERM $(pgrep -f scripts/training/train.py); echo "✅ Signal sent."; else echo "❌ No training process found"; fi; read -p "Press Enter..." ;;
        8) if pgrep -f scripts/training/train.py > /dev/null; then echo "Force stopping training..."; kill -SIGKILL $(pgrep -f scripts/training/train.py); echo "✅ Training force stopped"; else echo "❌ No training process found"; fi; read -p "Press Enter..." ;;
        9) exit 0 ;;
        *) echo "Invalid option"; sleep 2 ;;
    esac
    show_menu
}
show_menu
