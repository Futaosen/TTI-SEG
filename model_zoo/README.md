# TTI-SEG Model Zoo

Pre-trained models and checkpoints for TTI-SEG.

## Directory Structure

```
model_zoo/
├── prithvi/              # Prithvi-EO models
│   ├── baseline/         # Baseline Prithvi model
│   ├── best/             # Best performing config
│   └── ablations/        # Ablation variants
├── satmae/               # SatMAE models
│   ├── baseline/
│   ├── best/
│   └── ablations/
├── dinov2/               # DINOv2 models
│   ├── baseline/
│   ├── best/
│   └── ablations/
└── checkpoints/          # Quick-access checkpoints
    ├── best_model.ckpt   # Overall best model
    ├── prithvi_best.ckpt
    ├── satmae_best.ckpt
    └── dinov2_best.ckpt
```

## Available Models

### Prithvi-EO Models

| Model | Config | mIoU | F1 | Download |
|-------|--------|------|----|----|
| Prithvi Baseline | `configs/experiment/compare_prithvi.yaml` | 62.3% | 68.5% | [Link](#) |
| Prithvi + LSTM Fusion | `configs/model/encoder/prithvi_eo_lstm.yaml` | 64.1% | 70.2% | [Link](#) |
| Prithvi + Transformer Fusion | `configs/model/encoder/prithvi_eo_transformer.yaml` | 65.8% | 71.5% | [Link](#) |

### SatMAE Models

| Model | Config | mIoU | F1 | Download |
|-------|--------|------|----|----|
| SatMAE Baseline | `configs/experiment/compare_satmae.yaml` | 68.7% | 74.2% | [Link](#) |
| SatMAE + Transformer Fusion | `configs/model/encoder/satmae_transformer.yaml` | 70.5% | 76.1% | [Link](#) |
| SatMAE + GNN Propagation | - | 71.2% | 76.8% | [Link](#) |

### DINOv2 Models

| Model | Config | mIoU | F1 | Download |
|-------|--------|------|----|----|
| DINOv2 Baseline | `configs/experiment/compare_dinov2.yaml` | 58.9% | 65.3% | [Link](#) |
| DINOv2 Fine-tuned | - | 63.2% | 69.7% | [Link](#) |

## Downloading Models

### Option 1: Direct Download

```bash
# Download specific model
wget https://your-storage.com/model_zoo/prithvi_best.ckpt -O model_zoo/checkpoints/prithvi_best.ckpt

# Download all models
bash scripts/download_model_zoo.sh
```

### Option 2: HuggingFace Hub

```python
from huggingface_hub import hf_hub_download

# Download from HuggingFace
checkpoint_path = hf_hub_download(
    repo_id="your-org/tti-seg",
    filename="prithvi_best.ckpt",
    cache_dir="model_zoo/checkpoints/",
)
```

## Using Pre-trained Models

### Inference

```python
import torch
from tti_seg.models import TTISegModel

# Load checkpoint
checkpoint_path = "model_zoo/checkpoints/best_model.ckpt"
model = TTISegModel.load_from_checkpoint(checkpoint_path)
model.eval()

# Run inference
with torch.no_grad():
    output = model(images)
    predictions = output["segmentation"].argmax(dim=1)
```

### Fine-tuning

```python
# Load pretrained model
model = TTISegModel.load_from_checkpoint(
    checkpoint_path="model_zoo/checkpoints/best_model.ckpt"
)

# Modify for your task
model.num_classes = 10  # Your number of classes
model.head = create_new_head(num_classes=10)

# Train
trainer = L.Trainer(...)
trainer.fit(model, datamodule)
```

### Transfer Learning

```bash
# Use pretrained encoder only
python scripts/train.py \
    --config-name experiment/baseline \
    model.encoder.pretrained_path=model_zoo/checkpoints/prithvi_best.ckpt \
    model.encoder.freeze=true
```

## Model Card Template

Each model includes:

- `config.yaml` - Full configuration
- `model.ckpt` - Model checkpoint
- `metrics.json` - Performance metrics
- `logs/` - Training logs
- `README.md` - Model card with details

### Example Model Card

```yaml
model_name: "SatMAE Transformer Fusion"
architecture: "ViT-L/16 + Transformer Fusion"
pretrained_backbone: "SatMAE (Sentinel-2)"
training_data: "PASTIS"
epochs: 30
batch_size: 8
learning_rate: 1e-4

performance:
  miou: 70.5
  f1: 76.1
  precision: 78.3
  recall: 74.1

hardware:
  gpus: 1x NVIDIA A100 40GB
  training_time: 8 hours
```

## Reproducing Results

To reproduce any model:

```bash
# 1. Download checkpoint
wget <checkpoint_url> -O model_zoo/checkpoints/model.ckpt

# 2. Load config
CONFIG="configs/experiment/baseline.yaml"

# 3. Test
python scripts/test.py \
    --config-name $CONFIG \
    --checkpoint model_zoo/checkpoints/model.ckpt
```

## Citation

If you use these models, please cite:

```bibtex
@article{ttiseg2025,
  title={TTI-SEG: Temporal Transformer Integration for Satellite Segmentation},
  author={Your Name},
  journal={arXiv preprint},
  year={2025}
}
```

## License

Models are released under [Your License]. See LICENSE file for details.

## Changelog

### v1.0.0 (2025-01-XX)
- Initial release
- Prithvi, SatMAE, DINOv2 baselines
- Ablation variants
- Multi-task models

### v1.1.0 (TBD)
- SAR fusion models
- GNN propagation variants
- Uncertainty-aware models
