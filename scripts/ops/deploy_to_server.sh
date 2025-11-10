#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# TTI-Seg: All-in-one Deployment to Remote Server (4x RTX 6000)
# - Sync code via rsync (uses ./.rsyncignore)
# - Create remote dirs
# - Setup conda env + CUDA PyTorch
# - Verify setup
# - Optional: sync/download data
# - Optional: sanity check and background training
# ============================================================================

# --- Update these for your server ---
SERVER_HOST="vialab-gpu2.cs.ucdavis.edu"
SERVER_USER="ycyyxxu"



SERVER_PATH="/data0/ycyyxxu/Jac11e_Projekt/TTI_SEG"
LOCAL_PATH="$(pwd)"

# --- Optional behavior flags ---
SYNC_DATA=${SYNC_DATA:-"no"}       # yes/no — rsync ./data/* to server paths
RUN_SANITY=${RUN_SANITY:-"yes"}    # yes/no — quick sanity run on 1 GPU

echo "=================================="
echo "TTI-Seg: Deploy to Server"
echo "=================================="

if [[ "$SERVER_HOST" == "your-server.domain.edu" || \
      "$SERVER_USER" == "your-username" || \
      "$SERVER_PATH" == "/home/your-username/tti-seg" ]]; then
  echo "Error: Please edit scripts/deploy_to_server.sh and set SERVER_HOST, SERVER_USER, SERVER_PATH."
  exit 1
fi

# Ensure .rsyncignore exists (we ship it in repo, but keep fallback)
if [[ ! -f .rsyncignore ]]; then
  cat > .rsyncignore << 'EOF'
# Version control
.git/
.gitignore

# Python
__pycache__/
*.pyc
*.pyo
*.egg-info/
.pytest_cache/
.mypy_cache/

# Data (sync separately)
data/
*.zarr/
*.h5
*.hdf5

# Outputs (don't sync)
checkpoints/
experiments/
logs/
outputs/
wandb/
lightning_logs/

# Environment
.env
venv/
env/
.conda/

# Temporary
.cache/
*.swp
*.swo
*~
.DS_Store
Thumbs.db

# Large files
*.zip
*.tar.gz
*.ckpt
*.pth
*.pt

# IDE
.vscode/
.idea/
*.sublime-*

# Jupyter
.ipynb_checkpoints/
*.ipynb

# Misc
nohup.out
slurm-*.out
EOF
fi

echo "\n[Phase 1] Testing SSH connection..."
ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "${SERVER_USER}@${SERVER_HOST}" "echo '✅ SSH connection successful!'"

echo "\n[Phase 2] Ensuring remote base path exists: ${SERVER_PATH}"
ssh "${SERVER_USER}@${SERVER_HOST}" "mkdir -p '${SERVER_PATH}'"

echo "\n[Phase 2] rsync DRY RUN (no files copied)"
rsync -avzn --progress \
  --exclude-from='.rsyncignore' \
  "${LOCAL_PATH}/" \
  "${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/"

echo "\nThis was a DRY RUN. Review output above."
read -r -p "Proceed with ACTUAL sync? (yes/no): " CONFIRM
if [[ "${CONFIRM}" != "yes" ]]; then
  echo "Sync cancelled."
  exit 0
fi

echo "\n[Phase 2] Starting ACTUAL rsync..."
rsync -avz --progress \
  --exclude-from='.rsyncignore' \
  "${LOCAL_PATH}/" \
  "${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/"
echo "✅ Code sync complete!"

echo "\n[Phase 3] Creating remote directories..."
ssh "${SERVER_USER}@${SERVER_HOST}" <<ENDSSH
set -euo pipefail
cd "${SERVER_PATH}"

# Create directory structure consistent with configs/paths/*.yaml
mkdir -p data/raw/{pastis,breizhcrops,cropharvest}
mkdir -p data/processed/{track_l,metadata}
mkdir -p data/interim data/external data/cache
mkdir -p experiments/{checkpoints,logs,predictions,figures} experiments/runs
mkdir -p pretrained logs

echo "✅ Directories created"
command -v tree >/dev/null 2>&1 && tree -L 2 -d || ls -R | head -n 200
ENDSSH

echo "\n[Phase 3] Setting up Python environment (conda) on server..."
ssh "${SERVER_USER}@${SERVER_HOST}" <<'ENDSSH'
set -euo pipefail
cd "${SERVER_PATH}"
chmod +x scripts/setup_environment.sh || true
# Adjusted path after repo reorg
if [[ -x scripts/setup/setup_environment.sh ]]; then
  bash scripts/setup/setup_environment.sh
else
  bash scripts/setup_environment.sh
fi
ENDSSH

echo "\n[Phase 3] Verifying server setup..."
ssh "${SERVER_USER}@${SERVER_HOST}" <<'ENDSSH'
set -euo pipefail
cd "${SERVER_PATH}"
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate tti-seg
# Adjusted path after repo reorg
if [[ -f scripts/ops/verify_server_setup.py ]]; then
  python -u scripts/ops/verify_server_setup.py
else
  python -u scripts/verify_server_setup.py
fi
ENDSSH

if [[ "${SYNC_DATA}" == "yes" ]]; then
  echo "\n[Phase 4] Syncing local data to server (if present)..."
  if [[ -d "${LOCAL_PATH}/data/raw/pastis" ]]; then
    echo "Syncing PASTIS..."
    rsync -avz --progress \
      "${LOCAL_PATH}/data/raw/pastis/" \
      "${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/data/raw/pastis/"
  fi
  if [[ -d "${LOCAL_PATH}/data/processed/track_l" ]]; then
    echo "Syncing Track-L..."
    rsync -avz --progress \
      "${LOCAL_PATH}/data/processed/track_l/" \
      "${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/data/processed/track_l/"
  fi
  echo "✅ Data sync complete!"
else
  echo "\n[Phase 4] Skipping data sync (set SYNC_DATA=yes to enable)."
  echo "You can also download on the server with:"
  echo "  ssh ${SERVER_USER}@${SERVER_HOST} \"cd ${SERVER_PATH}; source ~/miniconda3/etc/profile.d/conda.sh; conda activate tti-seg; python scripts/data/download_pastis.py --root ./data/raw/pastis\""
  echo "  ssh ${SERVER_USER}@${SERVER_HOST} \"cd ${SERVER_PATH}; source ~/miniconda3/etc/profile.d/conda.sh; conda activate tti-seg; \\
      python scripts/preprocessing/prepare_track_l.py --source-dataset pastis --source-root ./data/raw/pastis \\
      --output-path ./data/processed/track_l/track_l.zarr --num-samples 100 --validate\""
fi

echo "\n[Phase 5] Server-specific Hydra paths config is included: configs/paths/server.yaml"
echo "Use it in runs with: paths=server"

if [[ "${RUN_SANITY}" == "yes" ]]; then
  echo "\n[Phase 6] Running quick sanity check on server (1 GPU, fast_dev_run)..."
  ssh "${SERVER_USER}@${SERVER_HOST}" <<'ENDSSH'
set -euo pipefail
cd "${SERVER_PATH}"
source ~/miniconda3/etc/profile.d/conda.sh || true
conda activate tti-seg
python -u scripts/training/train.py \
  paths=server \
  debug=true \
  trainer.devices=1 \
  trainer.strategy=auto \
  trainer.fast_dev_run=5
ENDSSH
  echo "✅ Sanity check complete!"
else
  echo "\n[Phase 6] Skipping sanity check (set RUN_SANITY=yes to enable)."
fi

cat <<MSG

==================================
✅ Deployment complete
==================================

Next steps:
- Example training (interactive, on server):
    ssh ${SERVER_USER}@${SERVER_HOST}
    cd ${SERVER_PATH}
    source ~/miniconda3/etc/profile.d/conda.sh && conda activate tti-seg
    bash scripts/training/run_experiment.sh paths=server experiment=baseline_pastis trainer.devices=4

- Background training from local (nohup):
    ssh ${SERVER_USER}@${SERVER_HOST} \"cd ${SERVER_PATH}; \
      source ~/miniconda3/etc/profile.d/conda.sh && conda activate tti-seg; \
      nohup bash scripts/training/run_experiment.sh paths=server experiment=baseline_pastis trainer.devices=4 \
        > logs/training_\$(date +%Y%m%d_%H%M%S).log 2>&1 & echo \$!\"

- Monitor:
    ssh ${SERVER_USER}@${SERVER_HOST} "tail -f ${SERVER_PATH}/logs/*.log"
    ssh ${SERVER_USER}@${SERVER_HOST} "watch -n 1 nvidia-smi"
    rsync -avz --progress ${SERVER_USER}@${SERVER_HOST}:${SERVER_PATH}/experiments/ ./experiments_from_server/

MSG
