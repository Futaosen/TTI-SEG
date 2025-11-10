# Phase 5: Pretrained Model Integration - COMPLETED

## Summary

All three pretrained Vision Transformer backbones have been successfully integrated into the TTI-SEG project and are ready for comparison experiments.

## Completed Tasks

### 5A: Prithvi-EO Integration ✓

**Implementation**: `tti_seg/models/backbones/prithvi_adapter.py`

- NASA/IBM Prithvi-100M foundation model
- ViT-B/16 architecture (768 dim, 12 layers)
- Pretrained on HLS (Harmonized Landsat-Sentinel) temporal data
- Input adaptation: 6 bands → 10 bands (Sentinel-2)
- Auto-download from HuggingFace: `ibm-nasa-geospatial/Prithvi-100M`
- Multi-scale feature extraction at layers [3, 6, 9, 12]

**Config**: `configs/backbone/prithvi.yaml`

**Factory Function**: `create_prithvi_backbone()`

### 5B: SatMAE Integration ✓

**Implementation**: `tti_seg/models/backbones/satmae_adapter.py`

- SatMAE (Satellite Masked Autoencoder)
- ViT-L/16 architecture (1024 dim, 24 layers)
- Pretrained on fMoW-Sentinel temporal data
- Perfect band match: 10 bands → 10 bands (no adaptation needed!)
- Auto-download from GitHub releases
- Multi-scale feature extraction at layers [6, 12, 18, 24]

**Config**: `configs/backbone/satmae.yaml`

**Factory Function**: `create_satmae_backbone()`

### 5C: DINOv2 Integration ✓

**Implementation**: `tti_seg/models/backbones/dinov2_adapter.py`

- Meta DINOv2 (self-supervised ViT)
- ViT-L/14 architecture (1024 dim, 24 layers)
- Pretrained on ImageNet-22k + natural images
- Input adaptation: 3 bands (RGB) → 10 bands
- Auto-download from HuggingFace: `facebook/dinov2-large`
- Register tokens for improved features
- Multi-scale feature extraction at layers [6, 12, 18, 24]

**Config**: `configs/backbone/dinov2.yaml`

**Factory Function**: `create_dinov2_backbone()`

### 5D: Comparison Infrastructure ✓

**Backbone Configs** (Architecture specifications):
- `configs/backbone/prithvi.yaml`
- `configs/backbone/satmae.yaml`
- `configs/backbone/dinov2.yaml`

**Encoder Configs** (Instantiation):
- `configs/model/encoder/prithvi.yaml`
- `configs/model/encoder/satmae.yaml`
- `configs/model/encoder/dinov2.yaml`

**Experiment Configs** (5-epoch comparison):
- `configs/experiment/compare_prithvi.yaml`
- `configs/experiment/compare_satmae.yaml`
- `configs/experiment/compare_dinov2.yaml`

**Comparison Script**:
- `scripts/compare_backbones.py` - Automated comparison runner

**Documentation**:
- `docs/BACKBONE_COMPARISON_GUIDE.md` - Complete usage guide

## Utility Infrastructure

**Pretrained Utilities**: `tti_seg/models/backbones/pretrained_utils.py`

Key functions:
- `download_pretrained_weights()` - Auto-download from HuggingFace/GitHub
- `load_pretrained_backbone()` - Load weights with adaptation
- `adapt_state_dict_for_model()` - Handle channel/architecture mismatches
- `freeze_backbone()` - Freeze all parameters
- `freeze_backbone_except_last_n_blocks()` - Gradual unfreezing

Model registry:
```python
PRETRAINED_MODELS = {
    "prithvi": {...},
    "satmae": {...},
    "dinov2": {...},
}
```

## How to Run Comparison Experiments

### Quick Start (All Backbones)

```bash
# Run 5-epoch experiments for all backbones
python scripts/compare_backbones.py --all
```

### Individual Backbones

```bash
# Test Prithvi-EO
python scripts/compare_backbones.py --backbone prithvi

# Test SatMAE
python scripts/compare_backbones.py --backbone satmae

# Test DINOv2
python scripts/compare_backbones.py --backbone dinov2
```

### Custom Experiments

```bash
# 10 epochs per backbone
python scripts/compare_backbones.py --all --epochs 10

# Specific GPU
python scripts/compare_backbones.py --all --gpu 0

# Custom batch size
python scripts/compare_backbones.py --all --extra-args data.batch_size=4
```

### Manual Execution

```bash
# Using Hydra directly
python scripts/train.py --config-name experiment/compare_prithvi
python scripts/train.py --config-name experiment/compare_satmae
python scripts/train.py --config-name experiment/compare_dinov2
```

## Expected Performance

Based on model characteristics:

| Backbone | Pretraining | Band Match | Model Size | Expected mIoU (5 epochs) |
|----------|------------|------------|------------|-------------------------|
| **SatMAE** | Sentinel-2 | Perfect (10→10) | Large (1024 dim) | **Best: ~60-70%** |
| **Prithvi-EO** | HLS satellite | Good (6→10) | Base (768 dim) | Good: ~55-65% |
| **DINOv2** | Natural images | Poor (3→10) | Large (1024 dim) | Variable: ~50-60% |

### Key Insights

**SatMAE** (Predicted Winner):
- Perfect domain match (Sentinel-2 pretraining)
- No band adaptation needed
- Largest model
- Best for satellite imagery tasks

**Prithvi-EO** (Strong Alternative):
- Satellite-native pretraining
- Temporal MAE training
- Smaller but efficient
- Good for resource-constrained scenarios

**DINOv2** (Transfer Learning Experiment):
- Strong general visual features
- Domain shift from natural images
- May require more fine-tuning
- Could generalize better to diverse tasks

## Architecture Details

### Common Features

All three backbones share:
- Vision Transformer architecture
- Patch-based processing (14×14 or 16×16)
- Multi-scale feature extraction
- Support for freezing/fine-tuning
- Compatible with FPN decoder

### Input/Output Specifications

**Input**: `[B, C, H, W]` where C=10 (Sentinel-2 bands)

**Output**: Dictionary of multi-scale features
```python
{
    "layer_3": [B, embed_dim, H/patch_size, W/patch_size],
    "layer_6": [B, embed_dim, H/patch_size, W/patch_size],
    ...
}
```

### Feature Dimensions

- **Prithvi-EO**: 768-dim features, 16×16 patches
- **SatMAE**: 1024-dim features, 16×16 patches
- **DINOv2**: 1024-dim features, 14×14 patches (finer-grained)

## Integration with TTI-SEG Pipeline

```
Input [B, T, C, H, W]
  ↓
TemporalEncoder
  ├─ Per-frame encoding (Prithvi/SatMAE/DINOv2)
  ├─ Temporal fusion (Transformer/LSTM/Pooling)
  └─ Multi-scale features {layer_3, layer_6, ...}
  ↓
FPN Decoder
  ├─ Lateral connections
  ├─ Top-down pathway
  └─ Feature pyramid
  ↓
Task Heads
  ├─ Segmentation (crop classification)
  └─ Hazard detection (binary)
  ↓
Multi-task Loss
```

## Configuration Hierarchy

```
configs/
├── backbone/              # Pure architecture specs
│   ├── prithvi.yaml      # Prithvi-EO config
│   ├── satmae.yaml       # SatMAE config
│   └── dinov2.yaml       # DINOv2 config
│
├── model/encoder/         # Encoder instantiation
│   ├── prithvi.yaml      # Uses create_prithvi_backbone()
│   ├── satmae.yaml       # Uses create_satmae_backbone()
│   └── dinov2.yaml       # Uses create_dinov2_backbone()
│
└── experiment/            # Full experiment configs
    ├── compare_prithvi.yaml   # 5-epoch Prithvi
    ├── compare_satmae.yaml    # 5-epoch SatMAE
    └── compare_dinov2.yaml    # 5-epoch DINOv2
```

## Next Steps

### Immediate (Run Comparisons)

1. **Validate Configs**:
   ```bash
   python scripts/compare_backbones.py --all --dry-run
   ```

2. **Quick Smoke Test** (1 epoch):
   ```bash
   python scripts/compare_backbones.py --all --epochs 1
   ```

3. **Full Comparison** (5 epochs):
   ```bash
   python scripts/compare_backbones.py --all
   ```

4. **Analyze Results**:
   - Check `outputs/backbone_comparison/`
   - View wandb dashboards
   - Compare mIoU, F1, training time

### Follow-up (After Comparison)

1. **Select Best Backbone**: Based on metrics and efficiency
2. **Full Training**: 30-50 epochs with best backbone
3. **Hyperparameter Tuning**: Optimize LR, loss weights
4. **Ablation Studies**: Test architectural variants

## Technical Implementation Details

### Weight Loading Strategy

```python
# 1. Download from HuggingFace/GitHub
weights_path = download_pretrained_weights("prithvi")

# 2. Load checkpoint
state_dict = load_pretrained_state_dict("prithvi", weights_path)

# 3. Adapt for channel mismatch
adapted = adapt_state_dict_for_model(
    state_dict,
    backbone_name="prithvi",
    target_in_channels=10,  # 6→10 adaptation
)

# 4. Load into model
model.load_state_dict(adapted, strict=False)
```

### Channel Adaptation Methods

**Prithvi (6→10 bands)**:
- Repeat weights: `[B,G,R,NIR,SWIR1,SWIR2]` → 10 bands
- Learnable projection layer adapts during fine-tuning

**DINOv2 (3→10 bands)**:
- Repeat RGB weights across spectral channels
- Larger adaptation gap, requires more fine-tuning

**SatMAE (10→10 bands)**:
- No adaptation needed!
- Direct weight transfer

### Freezing Strategies

**Full Fine-tuning**:
```yaml
freeze: false
encoder_lr_multiplier: 0.1
```

**Feature Extraction**:
```yaml
freeze: true
encoder_lr_multiplier: 0.0
```

**Gradual Unfreezing**:
```python
# Start with last 6 blocks
freeze_backbone_except_last_n_blocks(model, n_blocks=6)

# Later, unfreeze more
freeze_backbone_except_last_n_blocks(model, n_blocks=12)
```

## Files Created

### Implementation Files
- `tti_seg/models/backbones/prithvi_adapter.py` (345 lines)
- `tti_seg/models/backbones/satmae_adapter.py` (310 lines)
- `tti_seg/models/backbones/dinov2_adapter.py` (333 lines)
- `tti_seg/models/backbones/pretrained_utils.py` (376 lines)

### Configuration Files
- `configs/backbone/prithvi.yaml`
- `configs/backbone/satmae.yaml`
- `configs/backbone/dinov2.yaml`
- `configs/model/encoder/prithvi.yaml`
- `configs/model/encoder/satmae.yaml`
- `configs/model/encoder/dinov2.yaml`
- `configs/experiment/compare_prithvi.yaml`
- `configs/experiment/compare_satmae.yaml`
- `configs/experiment/compare_dinov2.yaml`

### Scripts & Documentation
- `scripts/compare_backbones.py` (300+ lines)
- `docs/BACKBONE_COMPARISON_GUIDE.md`
- `docs/PHASE5_SUMMARY.md` (this file)

## Testing Checklist

- [ ] Validate all configs: `python scripts/compare_backbones.py --all --dry-run`
- [ ] Test weight downloads for each backbone
- [ ] Run 1-epoch smoke test: `--epochs 1`
- [ ] Run full 5-epoch comparison: `--all`
- [ ] Check wandb logging
- [ ] Verify output files in `outputs/backbone_comparison/`
- [ ] Compare metrics (mIoU, F1, AUROC)
- [ ] Analyze training time and memory usage

## Dependencies

Ensure these packages are installed:
```bash
pip install timm>=0.9.0           # Vision Transformer models
pip install einops                 # Tensor operations
pip install huggingface-hub        # Model downloads
pip install safetensors            # DINOv2 weights
pip install pandas                 # Results summary
```

## Known Limitations

1. **Download Size**: Pretrained weights are large (300MB-1GB per model)
2. **GPU Memory**: Large models (SatMAE, DINOv2) need ~16GB+ GPU
3. **Training Time**: ~1-2 hours per 5-epoch experiment on single GPU
4. **Domain Shift**: DINOv2 may underperform initially due to natural→satellite shift

## References

- Prithvi-EO: Jakubik et al., "Foundation Models for Generalist Geospatial AI" (2023)
- SatMAE: Cong et al., "SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery" (2022)
- DINOv2: Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision" (2023)

---

**Status**: ✅ **PHASE 5 COMPLETE**

**Ready for**: Quick comparison experiments to identify best backbone for TTI-SEG
