#!/usr/bin/env bash
set -euo pipefail

# Setup Miniconda env and install dependencies for TTI-Seg
# - Creates/updates conda env `tti-seg` from environment.yml
# - Installs project in editable mode
# - Prints CUDA/PyTorch info

ENV_NAME=${ENV_NAME:-"tti-seg"}

echo "=================================="
echo "Setting up Python environment (${ENV_NAME})"
echo "=================================="

# 1) Ensure Miniconda is installed (idempotent)
if [[ ! -x "$HOME/miniconda3/bin/conda" ]]; then
  echo "Conda not found. Installing Miniconda to ~/miniconda3..."
  OS="Linux"
  ARCH="x86_64"
  URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-${OS}-${ARCH}.sh"

  TMP_SH="/tmp/miniconda.sh"
  if command -v wget >/dev/null 2>&1; then
    wget -O "$TMP_SH" "$URL"
  elif command -v curl >/dev/null 2>&1; then
    curl -L -o "$TMP_SH" "$URL"
  else
    echo "Error: neither wget nor curl is available to download Miniconda."
    exit 1
  fi

  bash "$TMP_SH" -b -p "$HOME/miniconda3"
  rm -f "$TMP_SH"
  "$HOME/miniconda3/bin/conda" init bash || true
fi

# 2) Activate conda (add to PATH and source)
export PATH="$HOME/miniconda3/bin:$PATH"
source "$HOME/miniconda3/etc/profile.d/conda.sh" || true

# Accept Anaconda repository Terms of Service non-interactively (Conda >=24)
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main || true
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r || true

# Prefer flexible channel priority to improve solvability across channels
conda config --set channel_priority flexible || true

# Install mamba for faster/more reliable solves
conda install -n base -c conda-forge -y mamba || true

# 3) Create or update environment (prefer mamba)
if conda env list | grep -E "^${ENV_NAME}[[:space:]]" >/dev/null 2>&1; then
  echo "Environment ${ENV_NAME} already exists. Updating from environment.yml via mamba..."
  mamba env update -n "${ENV_NAME}" -f environment.yml --prune --channel-priority flexible
else
  echo "Creating environment ${ENV_NAME} from environment.yml via mamba..."
  mamba env create -n "${ENV_NAME}" -f environment.yml --channel-priority flexible || {
    echo "mamba failed to create env; attempting with conda...";
    conda env create -n "${ENV_NAME}" -f environment.yml;
  }
fi

conda activate "${ENV_NAME}"

# 4) Editable install of project (ensures local imports work)
if [[ -f setup.py ]]; then
  echo "Installing project in editable mode..."
  pip install -e .
fi

# 5) Show environment info
python - <<'PY'
import torch, sys
print("\nEnvironment verification:")
print(f"  Python: {sys.version.split()[0]}")
print(f"  Torch:  {torch.__version__}")
print(f"  CUDA available: {torch.cuda.is_available()}")
print(f"  CUDA version (build): {torch.version.cuda}")
print(f"  GPUs detected: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f"    [{i}] {props.name} | {props.total_memory/1024/1024/1024:.1f} GB")
print("")
PY

echo "✅ Environment setup finished."
