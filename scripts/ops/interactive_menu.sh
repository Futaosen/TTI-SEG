#!/usr/bin/env bash
set -euo pipefail

# TTI-Seg Interactive Menu
# - Sync repo via rsync
# - Launch training (4x GPU baseline)
# - 1-GPU sanity run
# - Download datasets
# - Generate Track-L from PASTIS
# - Resume from last checkpoint
# - Tail logs, WandB link, stop training, GPU watch

# -------------------------
# Configuration (edit here)
# -------------------------
SERVER_HOST=${SERVER_HOST:-"vialab-gpu2.cs.ucdavis.edu"}
SERVER_USER=${SERVER_USER:-"ycyyxxu"}
SERVER_PATH=${SERVER_PATH:-"/data0/ycyyxxu/Jac11e_Projekt/TTI_SEG"}
LOCAL_PATH=${LOCAL_PATH:-"$(pwd)"}

# SSH options (tweak if needed)
SSH_OPTS=${SSH_OPTS:-"-o BatchMode=yes -o StrictHostKeyChecking=accept-new"}

# -------------------------
# Helpers
# -------------------------
header() {
  echo "======================================"
  echo "$1"
  echo "======================================"
}

require_ssh() {
  header "Checking SSH to $SERVER_USER@$SERVER_HOST"
  if ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" "echo OK" >/dev/null 2>&1; then
    echo "✅ SSH OK"
  else
    echo "❌ SSH failed. Check SERVER_HOST/USER and auth."
    exit 1
  fi
}

sync_dry_run() {
  header "Sync DRY RUN"
  rsync -avzn --progress --exclude-from='.rsyncignore' \
    "$LOCAL_PATH/" "$SERVER_USER@$SERVER_HOST:$SERVER_PATH/"
}

sync_now() {
  header "Sync NOW"
  rsync -avz --progress --exclude-from='.rsyncignore' \
    "$LOCAL_PATH/" "$SERVER_USER@$SERVER_HOST:$SERVER_PATH/"
  echo "✅ Sync complete"
}

launch_4gpu() {
  header "Launch 4-GPU baseline"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" <<EOF
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate tti-seg
export TTI_SEG_ROOT="$SERVER_PATH"
cd "$SERVER_PATH"
export HYDRA_FULL_ERROR=1 NCCL_ASYNC_ERROR_HANDLING=1
if pgrep -f 'scripts/train.py' >/dev/null; then pkill -SIGTERM -f scripts/train.py || true; sleep 5; fi
mkdir -p logs checkpoints
TS=\

\$(date +%Y%m%d_%H%M%S)
RUN_NAME=pastis_baseline_\
\$TS
nohup python -u scripts/train.py \
  paths=server \
  ++data.dataset=pastis \
  data.data_dir=./data/raw/pastis \
  ++data.batch_size=12 \
  ++data.num_workers=8 \
  ++data.normalize=minmax \
  ++data.num_frames=20 \
  model.hazard_head=null \
  +model.num_classes=19 \
  +model.ignore_index=0 \
  model.seg_head.num_classes=19 \
  trainer.devices=4 \
  trainer.strategy=ddp \
  trainer.max_epochs=10 \
  logger.use_wandb=true \
  logger.wandb.project=tti-seg \
  logger.wandb.name=\"\$RUN_NAME\" \
  logger.wandb.tags='[baseline,pastis,ddp,4gpu]' \
  > logs/train_\$TS.log 2>&1 & echo \$! > logs/train_\$TS.pid
echo "PID=\$(cat logs/train_\$TS.pid)"
echo "LOG=logs/train_\$TS.log"
echo "RUN=\$RUN_NAME"
sleep 10
grep -h "wandb.ai" logs/train_\$TS.log | tail -1 || echo "WandB link not yet available"
tail -n 60 logs/train_\$TS.log || true
EOF
}

sanity_1gpu() {
  header "1-GPU Sanity Run"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" <<EOF
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate tti-seg
export TTI_SEG_ROOT="$SERVER_PATH"
cd "$SERVER_PATH"
python -u scripts/train.py \
  paths=server \
  ++data.dataset=pastis \
  data.data_dir=./data/raw/pastis \
  ++data.batch_size=8 \
  ++data.num_workers=4 \
  ++data.normalize=minmax \
  ++data.num_frames=16 \
  model.hazard_head=null \
  +model.num_classes=19 \
  +model.ignore_index=0 \
  model.seg_head.num_classes=19 \
  trainer.devices=1 \
  trainer.strategy=auto \
  trainer.max_epochs=1 \
  logger.use_wandb=true \
  logger.wandb.project=tti-seg \
  logger.wandb.name='pastis_local_sanity'
EOF
}

datasets_all() {
  header "Download datasets (best-effort)"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" <<EOF
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate tti-seg
cd "$SERVER_PATH"
python scripts/download_needed_datasets.py --all \
  --pastis-root ./data/raw/pastis \
  --track-l-output ./data/track_l/full/track_l.zarr
EOF
}

trackl_from_pastis() {
  header "Generate Track-L from PASTIS"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" <<EOF
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate tti-seg
cd "$SERVER_PATH"
python scripts/download_needed_datasets.py \
  --track-l-from-pastis \
  --pastis-root ./data/raw/pastis \
  --track-l-output ./data/processed/track_l/track_l.zarr \
  --track-l-samples 1000 \
  --force-overwrite
EOF
}

resume_last() {
  header "Resume last checkpoint"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" <<'EOF'
set -euo pipefail
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate tti-seg
cd "$TTI_SEG_ROOT"
CKPT=$(ls -t checkpoints/*.ckpt 2>/dev/null | head -1 || true)
if [[ -z "$CKPT" ]]; then echo "No checkpoint found"; exit 1; fi
TS=$(date +%Y%m%d_%H%M%S)
RUN_NAME=resume_$TS
nohup python -u scripts/train.py \
  paths=server \
  ++data.dataset=pastis \
  data.data_dir=./data/raw/pastis \
  ++data.batch_size=12 \
  ++data.num_workers=8 \
  ++data.normalize=minmax \
  ++data.num_frames=20 \
  model.hazard_head=null \
  +model.num_classes=19 \
  +model.ignore_index=0 \
  model.seg_head.num_classes=19 \
  trainer.devices=4 \
  trainer.strategy=ddp \
  trainer.max_epochs=100 \
  ckpt_path="$CKPT" \
  logger.use_wandb=true \
  logger.wandb.project=tti-seg \
  logger.wandb.name="$RUN_NAME" \
  > logs/train_$TS.log 2>&1 & echo $! > logs/train_$TS.pid
echo "Resumed from: $CKPT"
EOF
}

tail_logs() {
  header "Tail logs (latest)"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" "cd '$SERVER_PATH' && tail -f logs/train_*.log"
}

stop_training() {
  header "Stop training (graceful)"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" "pgrep -f 'scripts/train.py' >/dev/null && pkill -SIGTERM -f scripts/train.py && echo 'Signal sent' || echo 'No training process'"
}

wandb_link() {
  header "WandB link"
  ssh $SSH_OPTS "$SERVER_USER@$SERVER_HOST" "cd '$SERVER_PATH' && grep -h 'wandb.ai' logs/train_*.log 2>/dev/null | tail -1 || echo 'No link yet'"
}

gpu_watch() {
  header "GPU Watch (Ctrl+C to exit)"
  ssh -t $SSH_OPTS "$SERVER_USER@$SERVER_HOST" "watch -n 2 nvidia-smi"
}

show_menu() {
  require_ssh
  echo ""
  echo "Server: $SERVER_USER@$SERVER_HOST"
  echo "Path:   $SERVER_PATH"
  echo ""
  PS3=$'Select an action: '
  select opt in \
    "Sync (dry-run)" \
    "Sync (now)" \
    "Launch 4-GPU baseline" \
    "1-GPU sanity run" \
    "Download datasets (all)" \
    "Generate Track-L from PASTIS" \
    "Resume last checkpoint" \
    "Tail logs" \
    "Stop training" \
    "WandB link" \
    "GPU watch" \
    "Exit"
  do
    case $REPLY in
      1) sync_dry_run ;;
      2) sync_now ;;
      3) launch_4gpu ;;
      4) sanity_1gpu ;;
      5) datasets_all ;;
      6) trackl_from_pastis ;;
      7) resume_last ;;
      8) tail_logs ;;
      9) stop_training ;;
      10) wandb_link ;;
      11) gpu_watch ;;
      12) break ;;
      *) echo "Invalid option" ;;
    esac
  done
}

show_menu

