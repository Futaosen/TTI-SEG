# Backbone Comparison Guide

This guide explains how to run quick experiments to compare pretrained backbones (Prithvi-EO, SatMAE, DINOv2) on the PASTIS dataset.

## Overview

Three pretrained Vision Transformer backbones are available:

| Backbone | Architecture | Params | Pretraining | Band Adaptation | Expected Performance |
|----------|-------------|--------|-------------|-----------------|---------------------|
| **Prithvi-EO** | ViT-B/16 | 100M | HLS satellite data | 6→10 bands | Good (satellite-native) |
| **SatMAE** | ViT-L/16 | 300M+ | Sentinel-2 data | 10→10 (perfect!) | Best (domain-matched) |
| **DINOv2** | ViT-L/14 | 300M+ | Natural images | 3→10 bands | Variable (domain shift) |

## Quick Start

### 1. Compare All Backbones (Recommended)

Run 5-epoch experiments for all three backbones:

```bash
python scripts/compare_backbones.py --all
```

This will:
- Train each backbone for 5 epochs on PASTIS
- Log metrics to wandb (if configured)
- Generate comparison summary
- Save results to `outputs/backbone_comparison/`

### 2. Test Specific Backbone

```bash
# Test Prithvi-EO only
python scripts/compare_backbones.py --backbone prithvi

# Test SatMAE only
python scripts/compare_backbones.py --backbone satmae

# Test DINOv2 only
python scripts/compare_backbones.py --backbone dinov2
```

### 3. Validate Configs (Dry Run)

```bash
# Validate all configs without training
python scripts/compare_backbones.py --all --dry-run
```

## Advanced Usage

### Custom Number of Epochs

```bash
# Run 10 epochs per backbone
python scripts/compare_backbones.py --all --epochs 10

# Run 1 epoch for quick smoke test
python scripts/compare_backbones.py --all --epochs 1
```

### Specify GPU

```bash
# Use GPU 0
python scripts/compare_backbones.py --all --gpu 0

# Use GPU 1
python scripts/compare_backbones.py --backbone satmae --gpu 1
```

### Pass Additional Arguments

```bash
# Override batch size
python scripts/compare_backbones.py --all --extra-args data.batch_size=4

# Disable wandb logging
python scripts/compare_backbones.py --all --extra-args logger=null

# Multiple overrides
python scripts/compare_backbones.py --all --extra-args \
    data.batch_size=4 \
    trainer.precision=32
```

## Manual Experiment Execution

You can also run experiments manually using the comparison configs:

```bash
# Prithvi-EO
python scripts/train.py --config-name experiment/compare_prithvi

# SatMAE
python scripts/train.py --config-name experiment/compare_satmae

# DINOv2
python scripts/train.py --config-name experiment/compare_dinov2
```

## Configuration Files

### Backbone Configs

Low-level backbone architecture configs:

- `configs/backbone/prithvi.yaml` - Prithvi-EO architecture
- `configs/backbone/satmae.yaml` - SatMAE architecture
- `configs/backbone/dinov2.yaml` - DINOv2 architecture

### Encoder Configs

Encoder instantiation configs (used in experiments):

- `configs/model/encoder/prithvi.yaml` - Prithvi encoder
- `configs/model/encoder/satmae.yaml` - SatMAE encoder
- `configs/model/encoder/dinov2.yaml` - DINOv2 encoder

### Experiment Configs

Full experiment configs for comparison:

- `configs/experiment/compare_prithvi.yaml` - 5-epoch Prithvi experiment
- `configs/experiment/compare_satmae.yaml` - 5-epoch SatMAE experiment
- `configs/experiment/compare_dinov2.yaml` - 5-epoch DINOv2 experiment

## Evaluation Metrics

Each experiment tracks:

### Segmentation Metrics
- **mIoU**: Mean Intersection over Union
- **Pixel Accuracy**: Overall pixel-level accuracy
- **F1 Score**: Harmonic mean of precision and recall
- **Precision/Recall**: Per-class and averaged

### Hazard Detection Metrics
- **AUROC**: Area under ROC curve
- **AUPRC**: Area under precision-recall curve
- **F1 Score**: Binary classification F1

### Training Metrics
- **Loss**: Multi-task loss (segmentation + hazard)
- **Learning Rate**: Tracked over time
- **GPU Memory**: Peak memory usage
- **Training Time**: Time per epoch

## Analyzing Results

### 1. Check Training Logs

```bash
# View latest results
ls -lrt outputs/backbone_comparison/

# Read specific experiment log
cat outputs/backbone_comparison/compare_prithvi_*/logs/training.log
```

### 2. View on wandb

If wandb is configured, view:
- Training curves (loss, mIoU, F1)
- Validation metrics over time
- Confusion matrices
- Example predictions

### 3. Compare Summary

The comparison script generates a JSON summary:

```bash
cat outputs/backbone_comparison/comparison_results_*.json
```

## Expected Results

Based on the model characteristics:

### SatMAE (Expected Winner)
- **Advantages**:
  - Perfect band match (10→10)
  - Trained on Sentinel-2 data
  - Largest model (1024 dim, 24 layers)
- **Expected Performance**: Highest mIoU (~60-70% after 5 epochs)

### Prithvi-EO (Strong Contender)
- **Advantages**:
  - Satellite-pretrained
  - Temporal MAE pretraining
- **Disadvantages**:
  - Smaller model (768 dim, 12 layers)
  - Band adaptation needed (6→10)
- **Expected Performance**: Good mIoU (~55-65% after 5 epochs)

### DINOv2 (Dark Horse)
- **Advantages**:
  - Strong general visual features
  - Register tokens
  - Smaller patches (14 vs 16)
- **Disadvantages**:
  - Large domain shift (natural→satellite)
  - Band mismatch (3→10)
- **Expected Performance**: Variable (may lag initially, ~50-60% after 5 epochs)

## Troubleshooting

### Out of Memory (OOM)

Reduce batch size:
```bash
python scripts/compare_backbones.py --all --extra-args data.batch_size=4
```

Or use gradient accumulation:
```bash
python scripts/compare_backbones.py --all --extra-args \
    data.batch_size=4 \
    trainer.accumulate_grad_batches=2
```

### Slow Training

Use mixed precision:
```bash
python scripts/compare_backbones.py --all --extra-args trainer.precision="16-mixed"
```

Enable benchmarking:
```bash
python scripts/compare_backbones.py --all --extra-args trainer.benchmark=true
```

### Download Failures

Pretrained weights are auto-downloaded from HuggingFace. If download fails:

1. Check internet connection
2. Verify HuggingFace is accessible
3. Manually download and specify path:

```yaml
# In encoder config (e.g., configs/model/encoder/prithvi.yaml)
pretrained_path: "/path/to/downloaded/weights.pt"
```

### Config Validation Errors

Validate a specific config:
```bash
python scripts/compare_backbones.py --backbone prithvi --dry-run
```

Check Hydra composition:
```bash
python scripts/train.py --config-name experiment/compare_prithvi --help
```

## Next Steps After Comparison

1. **Select Best Backbone**: Based on 5-epoch results
2. **Run Full Training**: Train winner for 30-50 epochs
3. **Fine-tune Hyperparameters**: Optimize learning rate, loss weights
4. **Ablation Studies**: Test architectural variants
5. **Cross-Dataset Evaluation**: Test on BreizhCrops

## Performance Optimization Tips

### For Prithvi-EO
```yaml
# configs/model/encoder/prithvi.yaml
freeze: false  # Fine-tune all layers
encoder_lr_multiplier: 0.1  # 10% of decoder LR
```

### For SatMAE
```yaml
# configs/model/encoder/satmae.yaml
freeze: false
encoder_lr_multiplier: 0.1  # Already well-matched, standard LR
```

### For DINOv2
```yaml
# configs/model/encoder/dinov2.yaml
freeze: false
encoder_lr_multiplier: 0.05  # Lower LR due to domain shift
warmup_epochs: 2  # Longer warmup
```

## Gradual Unfreezing (Advanced)

For better transfer learning, especially with DINOv2:

```python
# In your training script
from tti_seg.models.backbones.pretrained_utils import freeze_backbone_except_last_n_blocks

# Start with only last 6 blocks trainable
freeze_backbone_except_last_n_blocks(model.encoder.backbone, n_blocks=6)

# After 10 epochs, unfreeze more
freeze_backbone_except_last_n_blocks(model.encoder.backbone, n_blocks=12)

# After 20 epochs, train all
model.encoder.backbone.requires_grad = True
```

## References

- **Prithvi-EO**: [arxiv.org/abs/2310.18660](https://arxiv.org/abs/2310.18660)
- **SatMAE**: [arxiv.org/abs/2207.08051](https://arxiv.org/abs/2207.08051)
- **DINOv2**: [arxiv.org/abs/2304.07193](https://arxiv.org/abs/2304.07193)

## Support

For issues:
1. Check logs in `outputs/backbone_comparison/`
2. Validate configs with `--dry-run`
3. Test with smaller batch size or single epoch
4. Consult model documentation in `tti_seg/models/backbones/`
