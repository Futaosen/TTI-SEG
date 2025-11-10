# TTI-Seg: Time-to-Impact Segmentation for Agricultural Hazard Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.1+](https://img.shields.io/badge/pytorch-2.1+-red.svg)](https://pytorch.org/)
[![Lightning 2.1+](https://img.shields.io/badge/lightning-2.1+-purple.svg)](https://lightning.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A deep learning framework for pixel-level time-to-event prediction in agricultural remote sensing using multi-temporal satellite imagery (Sentinel-2).

**Target Conference**: CVPR 2026 (Submission: November 26, 2025)

---

## Overview

TTI-Seg is a multi-temporal satellite image segmentation system designed for agricultural hazard detection and prediction. The system processes temporal sequences of Sentinel-2 imagery to:

1. **Segment affected regions** at pixel-level (e.g., drought, crop failure)
2. **Predict hazard occurrence** at region-level
3. **Estimate time-to-impact** for early warning

### Key Features

- **Multi-temporal processing**: Handles variable-length satellite time series (T×C×H×W)
- **Multi-task learning**: Joint segmentation and hazard prediction
- **Pretrained backbones**: Integrates Prithvi-EO, SatMAE, and DINOv2
- **Spatial propagation**: Learned affinity-based segmentation refinement
- **Modular architecture**: Easy to swap components (encoders, heads, datasets)
- **Production-ready**: PyTorch Lightning, Hydra configs, multi-GPU training

---

## Architecture

```
Input: Satellite Time Series (T×C×H×W)
           ↓
    Temporal Encoder
    (Prithvi-EO / SatMAE / DINOv2)
           ↓
     Features (H'×W'×D)
      ↓               ↓
Segmentation     Hazard Prediction
    Head              Head
      ↓                  ↓
  Pixel Mask      Hazard Score
      ↓
Spatial Propagation
   (Optional)
      ↓
  Refined Mask
```

### Core Modules

1. **Temporal Encoder**: Processes multi-temporal satellite data
   - Prithvi-EO (IBM-NASA, 1TB pretraining on HLS)
   - SatMAE (Stanford, self-supervised)
   - DINOv2 + temporal fusion

2. **Segmentation Head**: Produces pixel-level hazard masks
   - FPN / UPerNet style decoder
   - Multi-scale feature fusion

3. **Hazard Prediction Head**: Region-level hazard classification/regression
   - Binary (event / no-event)
   - Time-to-event bins
   - Yield regression

4. **Spatial Propagation Module** (Optional): Refines segmentation
   - Learned affinity propagation
   - Graph-based refinement

---

## Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/your-org/tti-seg.git
cd tti-seg

# Create conda environment
make setup

# Activate environment
conda activate tti-seg

# Install package and hooks
make install-dev
make install-hooks

# Verify installation
make verify-install
```

See [SETUP.md](docs/SETUP.md) for detailed installation instructions.

### Download Data

```bash
# Download public datasets (PASTIS, etc.)
make download-data

# Download pretrained weights (Prithvi-EO, SatMAE, DINOv2)
make download-weights
```

### Train Baseline Model

```bash
# Train on PASTIS dataset with Prithvi-EO encoder
python scripts/training/train.py experiment=baseline_pastis

# Or use make command
make train-baseline
```

### Evaluate Model

```bash
# Evaluate trained model
python scripts/evaluation/evaluate.py checkpoint=path/to/checkpoint.ckpt
```

---

## Project Structure

```
TTI_SEG/
├── tti_seg/              # Main source code
│   ├── models/           # Model components
│   ├── data/             # Data loading and preprocessing
│   ├── training/         # Training loop and losses
│   └── utils/            # Utilities
├── configs/              # Hydra configurations
│   ├── model/            # Model configs
│   ├── data/             # Dataset configs
│   ├── training/         # Training configs
│   └── experiment/       # Full experiment configs
├── scripts/              # Standalone scripts
│   ├── preprocessing/    # Data preprocessing
│   ├── training/         # Training scripts
│   └── evaluation/       # Evaluation scripts
├── tests/                # Test suite
├── notebooks/            # Jupyter notebooks
└── docs/                 # Documentation
```

See [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) for complete details.

---

## Datasets

### Track-L: Synthetic NDVI Anomalies
- **Purpose**: Pre-train segmentation on hazard-like patterns
- **Size**: Thousands of synthetic samples
- **Generation**: NDVI z-scores + SLIC superpixels
- **Labels**: Binary hazard masks (affected / normal)

### Track-M: Real-World Data

#### 1. PASTIS (France)
- **Type**: Crop field segmentation
- **Size**: 2,433 patches (128×128 pixels)
- **Bands**: 10 Sentinel-2 bands
- **Labels**: 18 crop types + background

#### 2. BreizhCrops (Brittany, France)
- **Type**: Regional crop mapping
- **Size**: Entire Brittany region
- **Labels**: Field-level crop types

#### 3. CropHarvest (Global)
- **Type**: Point-based crop presence
- **Size**: ~95k points worldwide
- **Data**: Sentinel-1/2 + climate

#### 4. USDM (USA)
- **Type**: Drought monitoring (weak labels)
- **Labels**: Weekly drought severity (D0-D4)

#### 5. USDA Yields (USA)
- **Type**: County-level yields (weak labels)
- **Labels**: Yield anomalies (proxy for hazards)

---

## Usage Examples

### 1. Train with Different Encoder

```bash
# Prithvi-EO
python scripts/training/train.py model/encoder=prithvi_eo

# SatMAE
python scripts/training/train.py model/encoder=satmae

# DINOv2
python scripts/training/train.py model/encoder=dinov2
```

### 2. Multi-Task Training

```bash
# Joint segmentation + hazard prediction
python scripts/training/train.py \
    experiment=full_pipeline \
    training=multi_task
```

### 3. Custom Configuration

```bash
# Override specific parameters
python scripts/training/train.py \
    experiment=baseline_pastis \
    data.dataloader.batch_size=32 \
    training.learning_rate=1e-3 \
    trainer.max_epochs=100
```

### 4. Multi-Run Sweep

```bash
# Try multiple encoder backbones
python scripts/training/train.py -m \
    model/encoder=prithvi_eo,satmae,dinov2 \
    experiment=baseline_pastis
```

---

## Development

### Running Tests

```bash
# All tests
make test

# Fast tests only (unit tests, no GPU)
make test-fast

# With coverage
make coverage
```

### Code Quality

```bash
# Format code
make format

# Run linters
make lint

# Run pre-commit hooks
make pre-commit
```

### Adding New Components

#### 1. New Encoder

```python
# tti_seg/models/encoders/my_encoder.py
from tti_seg.models.encoders.base_encoder import BaseEncoder

class MyEncoder(BaseEncoder):
    def __init__(self, ...):
        super().__init__()
        # Your implementation

    def forward(self, x):
        # x: [B, T, C, H, W]
        # return: [B, D, H', W']
        ...
```

#### 2. New Dataset

```python
# tti_seg/data/datasets/my_dataset.py
from tti_seg.data.datasets.base_dataset import BaseDataset

class MyDataset(BaseDataset):
    def __getitem__(self, idx):
        # Return standardized format
        return {
            "image": ...,  # [T, C, H, W]
            "mask": ...,   # [H, W]
            "hazard_label": ...,
        }
```

Then add config in `configs/data/my_dataset.yaml`.

---

## Performance Targets

### Baseline (PASTIS)
- **Metric**: mIoU
- **Target**: > 70% (competitive with TSViT's 63.1%)

### Track-L (Synthetic)
- **Metric**: Anomaly detection F1
- **Target**: > 85%

### Track-M (Weak Labels)
- **Metric**: Hazard classification AUC
- **Target**: > 0.8

---

## Hardware Requirements

### Minimum
- **GPU**: 1× NVIDIA GPU with 16GB VRAM
- **RAM**: 32GB
- **Storage**: 500GB

### Recommended (Current Setup)
- **GPU**: 4× RTX 6000 (24GB each) + 2× RTX 4090
- **RAM**: 128GB
- **Storage**: 2TB SSD

### Training Time Estimates
- **Baseline PASTIS**: ~6-8 hours (4× RTX 6000)
- **Full Pipeline**: ~2-3 days (4× RTX 6000)

---

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{ttiseg2026,
  title={TTI-Seg: Time-to-Impact Segmentation for Agricultural Hazard Detection},
  author={Your Name},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2026}
}
```

---

## Acknowledgments

This project builds upon:
- [Prithvi-EO](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M) (IBM-NASA)
- [SatMAE](https://sustainlab-group.github.io/SatMAE/) (Stanford SustainLab)
- [DINOv2](https://github.com/facebookresearch/dinov2) (Meta AI)
- [TorchGeo](https://github.com/microsoft/torchgeo) (Microsoft)
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) (OpenMMLab)
- [PyTorch Lightning](https://lightning.ai/)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Contact

For questions or collaborations:
- **Email**: your-email@example.com
- **Issues**: [GitHub Issues](https://github.com/your-org/tti-seg/issues)
- **Project Board**: [GitHub Projects](https://github.com/your-org/tti-seg/projects)

---

## Timeline

**CVPR 2026 Submission Deadline**: November 26, 2025

### Milestones

- [x] **Week 1**: Project setup and planning ✓
- [ ] **Weeks 2-3**: Data pipeline and PASTIS integration
- [ ] **Weeks 4-5**: Baseline model training
- [ ] **Week 6**: Multi-task extension
- [ ] **Weeks 7-8**: Track-L synthetic data
- [ ] **Weeks 9-10**: Weak label integration
- [ ] **Weeks 11-15**: Advanced features and experiments
- [ ] **Weeks 16-20**: Paper writing and submission

---

**Built with ❤️ for advancing agricultural monitoring through deep learning**
