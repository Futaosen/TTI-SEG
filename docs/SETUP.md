# TTI-Seg Setup Guide

This document provides detailed instructions for setting up the TTI-Seg development environment.

---

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation Methods](#installation-methods)
3. [Environment Setup](#environment-setup)
4. [Data Setup](#data-setup)
5. [Pretrained Models](#pretrained-models)
6. [Verification](#verification)
7. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements

#### Minimum
- **OS**: Linux (Ubuntu 20.04+), macOS (12+), or Windows (with WSL2)
- **Python**: 3.10 or higher
- **CUDA**: 11.8+ (for GPU support)
- **GPU**: NVIDIA GPU with 16GB+ VRAM
- **RAM**: 32GB
- **Storage**: 500GB free space

#### Recommended
- **OS**: Ubuntu 22.04 LTS
- **Python**: 3.10
- **CUDA**: 12.1
- **GPU**: 4× NVIDIA RTX 6000 (24GB each)
- **RAM**: 128GB
- **Storage**: 2TB SSD

### Required Software

1. **Conda** or **Mamba** (recommended for faster installation)
   ```bash
   # Install Mambaforge (includes both conda and mamba)
   wget https://github.com/conda-forge/miniforge/releases/latest/download/Mambaforge-Linux-x86_64.sh
   bash Mambaforge-Linux-x86_64.sh
   ```

2. **Git**
   ```bash
   sudo apt-get install git
   ```

3. **CUDA Toolkit** (if using GPU)
   ```bash
   # Check CUDA version
   nvidia-smi

   # Install CUDA 12.1 (if needed)
   wget https://developer.download.nvidia.com/compute/cuda/12.1.0/local_installers/cuda_12.1.0_530.30.02_linux.run
   sudo sh cuda_12.1.0_530.30.02_linux.run
   ```

---

## Installation Methods

### Method 1: Quick Setup with Make (Recommended)

```bash
# Clone repository
git clone https://github.com/your-org/tti-seg.git
cd tti-seg

# Complete setup (environment + dependencies + hooks + directories)
make quickstart

# Activate environment
conda activate tti-seg
```

### Method 2: Manual Conda Setup

```bash
# Clone repository
git clone https://github.com/your-org/tti-seg.git
cd tti-seg

# Create conda environment
conda env create -f environment.yml

# Activate environment
conda activate tti-seg

# Install package in editable mode
pip install -e .

# Install development dependencies
pip install -e ".[dev,docs]"

# Install pre-commit hooks
pre-commit install

# Create necessary directories
make setup-dirs
```

### Method 3: Pip + Virtual Environment

```bash
# Clone repository
git clone https://github.com/your-org/tti-seg.git
cd tti-seg

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Upgrade pip
pip install --upgrade pip setuptools wheel

# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install all dependencies
pip install -r requirements.txt

# Install package in editable mode
pip install -e ".[dev,docs]"

# Install pre-commit hooks
pre-commit install

# Create necessary directories
mkdir -p data/{raw,processed,interim,external}
mkdir -p experiments/{logs,checkpoints,predictions,figures}
mkdir -p pretrained
```

### Method 4: Using Mamba (Faster than Conda)

```bash
# Clone repository
git clone https://github.com/your-org/tti-seg.git
cd tti-seg

# Create environment with mamba
mamba env create -f environment.yml

# Activate environment
conda activate tti-seg

# Install package
pip install -e ".[dev,docs]"

# Install pre-commit hooks
pre-commit install
```

---

## Environment Setup

### Verify CUDA Installation

```bash
# Check CUDA version
nvcc --version

# Check GPU availability in PyTorch
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}')"

# Or use make command
make check-gpu
```

Expected output:
```
CUDA available: True
GPU count: 4
GPU 0: NVIDIA RTX 6000 Ada Generation
GPU 1: NVIDIA RTX 6000 Ada Generation
GPU 2: NVIDIA RTX 6000 Ada Generation
GPU 3: NVIDIA RTX 6000 Ada Generation
```

### Configure Paths

Create a local paths configuration (not tracked by git):

```bash
# Copy default paths
cp configs/paths/default.yaml configs/paths/local.yaml

# Edit paths for your system
nano configs/paths/local.yaml
```

Update paths in `local.yaml`:
```yaml
# Local Paths Configuration
root_dir: "/path/to/your/tti_seg"
data_dir: "/path/to/your/data"  # Can be on separate drive
experiments_dir: "/path/to/your/experiments"
```

### Configure Weights & Biases (Optional)

```bash
# Login to W&B
wandb login

# Or set API key
export WANDB_API_KEY=your_api_key_here

# Test W&B
wandb verify
```

Update `configs/config.yaml`:
```yaml
logger:
  wandb:
    entity: "your-wandb-username"  # Your W&B username/team
    project: "tti-seg"
```

---

## Data Setup

### Directory Structure

The setup will create the following data structure:

```
data/
├── raw/                      # Raw downloaded data (gitignored)
│   ├── pastis/
│   ├── breizhcrops/
│   ├── cropharvest/
│   ├── usdm/
│   └── usda_yields/
├── processed/                # Processed data in Zarr/Parquet (gitignored)
│   ├── track_l/
│   ├── track_m/
│   └── metadata/
├── interim/                  # Intermediate processing (gitignored)
└── external/                 # External data like Sentinel-2 (gitignored)
```

### Download Public Datasets

#### Option 1: Automated Download (Recommended)

```bash
# Download all public datasets
make download-data

# Or download specific datasets
python scripts/setup/download_datasets.py --datasets pastis cropharvest
```

This will download:
- PASTIS (~5GB)
- CropHarvest metadata (~100MB, images downloaded on-the-fly)
- BreizhCrops field boundaries (~50MB)

#### Option 2: Manual Download

**PASTIS**:
```bash
# Using TorchGeo (automatic)
python -c "from torchgeo.datasets import PASTIS; PASTIS(root='data/raw/pastis', download=True)"

# Or manual download
wget https://zenodo.org/records/5012942/files/PASTIS.zip -P data/raw/
unzip data/raw/PASTIS.zip -d data/raw/pastis
```

**CropHarvest**:
```bash
pip install cropharvest
python -c "from cropharvest.datasets import CropHarvest; CropHarvest.create_benchmark_datasets(root='data/raw/cropharvest')"
```

**BreizhCrops**:
```bash
git clone https://github.com/dl4sits/breizhcrops.git data/raw/breizhcrops
cd data/raw/breizhcrops
python download.py
```

**USDM** (US Drought Monitor):
```bash
# Manual download from https://droughtmonitor.unl.edu/Data/GISData.aspx
# Or use provided script
python scripts/preprocessing/prepare_usdm.py --download
```

**USDA Yields**:
```bash
# Download from USDA NASS QuickStats
python scripts/preprocessing/prepare_usda_yields.py --download
```

### Preprocess Datasets

After downloading, preprocess datasets into unified format:

```bash
# Preprocess all datasets
make preprocess-all

# Or preprocess individually
make preprocess-pastis
make preprocess-track-l  # Generate synthetic data

# Or use Python scripts
python scripts/preprocessing/prepare_pastis.py
python scripts/preprocessing/prepare_track_l.py
```

This creates:
- `data/processed/track_l/` - Synthetic NDVI anomaly data (Zarr format)
- `data/processed/track_m/pastis/` - Processed PASTIS (Zarr format)
- `data/processed/metadata/` - Label tables (Parquet format)

---

## Pretrained Models

### Download Pretrained Weights

```bash
# Download all pretrained models
make download-weights

# Or use Python script
python scripts/setup/download_weights.py --models prithvi_eo satmae dinov2
```

This downloads:
- **Prithvi-EO** (~400MB) - From HuggingFace
- **SatMAE** (~350MB) - From Zenodo/GitHub
- **DINOv2** (~330MB) - From PyTorch Hub

Weights are saved to `pretrained/` directory.

### Manual Download

**Prithvi-EO**:
```python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="ibm-nasa-geospatial/Prithvi-EO-1.0-100M",
    filename="pytorch_model.bin",
    cache_dir="pretrained/"
)
```

**SatMAE**:
```bash
# Download from project page
wget https://zenodo.org/record/7369279/files/satmae_fmow_temporal.pth -P pretrained/
```

**DINOv2**:
```python
import torch

# Auto-downloads to torch cache
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
torch.save(model.state_dict(), 'pretrained/dinov2_vitb14.pth')
```

---

## Verification

### 1. Check Installation

```bash
# Run verification script
make verify-install
```

Expected output:
```
✓ tti_seg package imported successfully
✓ PyTorch 2.1.0
✓ Lightning 2.1.0
✓ TorchGeo 0.5.1
✓ Hydra 1.3.2
✓ CUDA available: True

Installation verified!
```

### 2. Run Tests

```bash
# Run fast tests (unit tests, no GPU required)
make test-fast

# Run full test suite
make test

# Check code quality
make lint
```

### 3. Check Environment Info

```bash
# Show environment details
make env-info
```

### 4. Test Data Loading

```bash
# Test PASTIS dataset loading
python -c "
from tti_seg.data.datasets.pastis import PASTISDataset
from torchgeo.datasets import PASTIS

ds = PASTIS(root='data/raw/pastis')
print(f'✓ PASTIS dataset loaded: {len(ds)} samples')
"
```

### 5. Test Model Loading

```bash
# Test Prithvi-EO loading
python -c "
from tti_seg.models.encoders.prithvi_encoder import PrithviEncoder

encoder = PrithviEncoder(pretrained=True)
print('✓ Prithvi-EO encoder loaded successfully')
"
```

### 6. Quick Training Test

```bash
# Overfit on a single batch (smoke test)
python scripts/training/train.py \
    experiment=baseline_pastis \
    trainer.max_epochs=2 \
    trainer.limit_train_batches=1 \
    trainer.limit_val_batches=1 \
    data.dataloader.batch_size=2
```

---

## Troubleshooting

### Common Issues

#### 1. CUDA Out of Memory

**Problem**: `RuntimeError: CUDA out of memory`

**Solutions**:
```bash
# Reduce batch size
python scripts/training/train.py data.dataloader.batch_size=4

# Use gradient accumulation
python scripts/training/train.py \
    data.dataloader.batch_size=4 \
    trainer.accumulate_grad_batches=4

# Use mixed precision
python scripts/training/train.py trainer.precision=16-mixed
```

#### 2. MMSegmentation Installation Fails

**Problem**: `ERROR: Could not build wheels for mmcv`

**Solution**:
```bash
# Install pre-built MMC V from OpenMMLab
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1.0/index.html

# Then install mmsegmentation
pip install mmsegmentation==1.2.1
```

#### 3. TorchGeo Dataset Download Fails

**Problem**: `URLError` or timeout when downloading datasets

**Solution**:
```bash
# Set longer timeout
export TORCHGEO_DOWNLOAD_TIMEOUT=300

# Or download manually and point to local path
# Edit configs/data/pastis.yaml:
# torchgeo_kwargs:
#   root: "/path/to/manually/downloaded/pastis"
#   download: false
```

#### 4. ImportError: No module named 'tti_seg'

**Problem**: Package not installed

**Solution**:
```bash
# Install in editable mode
pip install -e .

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/tti_seg"
```

#### 5. Hydra Config Errors

**Problem**: `ConfigCompositionException` or missing config files

**Solution**:
```bash
# Verify config structure
ls -R configs/

# Test config composition
python scripts/training/train.py --help
python scripts/training/train.py --cfg job
```

#### 6. W&B Not Logging

**Problem**: Experiments not appearing in Weights & Biases

**Solution**:
```bash
# Check W&B login
wandb login

# Test W&B
wandb verify

# Run in online mode
python scripts/training/train.py logger.wandb.offline=false
```

#### 7. Pre-commit Hooks Failing

**Problem**: `black` or `isort` formatting errors

**Solution**:
```bash
# Auto-fix formatting
make format

# Run pre-commit manually
pre-commit run --all-files
```

### Getting Help

1. **Check Documentation**: See [docs/](docs/) for detailed guides
2. **Search Issues**: [GitHub Issues](https://github.com/your-org/tti-seg/issues)
3. **Ask Questions**: Open a new issue with the "question" label
4. **Email**: your-email@example.com

---

## Next Steps

After successful setup:

1. **Explore Data**: Run `notebooks/01_data_exploration.ipynb`
2. **Train Baseline**: `make train-baseline`
3. **Read Architecture Docs**: See [docs/architecture.md](docs/architecture.md)
4. **Review Implementation Plan**: See [TTI-Seg(hz) Implementation Plan.pdf](TTI-Seg(hz)%20Implementation%20Plan.pdf)

---

## Development Environment

### VSCode (Recommended)

Install recommended extensions:
```json
{
  "recommendations": [
    "ms-python.python",
    "ms-python.vscode-pylance",
    "ms-toolsai.jupyter",
    "charliermarsh.ruff",
    "ms-azuretools.vscode-docker"
  ]
}
```

### PyCharm

1. Set interpreter: `File > Settings > Project > Python Interpreter`
2. Select conda environment: `tti-seg`
3. Enable PyTorch plugin for better autocomplete

### Jupyter Lab

```bash
# Start Jupyter Lab
make notebook

# Or manually
jupyter lab
```

---

**Setup complete! You're ready to start developing TTI-Seg!**
