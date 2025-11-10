# TTI-Seg Project Structure

This document describes the complete directory structure and organization of the TTI-Seg project.

## Directory Tree

```
TTI_SEG/
├── README.md                          # Project overview and quick start
├── SETUP.md                           # Detailed setup instructions
├── PROJECT_STRUCTURE.md               # This file
├── environment.yml                    # Conda environment specification
├── requirements.txt                   # Pip requirements (alternative to conda)
├── setup.py                           # Package installation script
├── pyproject.toml                     # Modern Python project config (PEP 518)
├── .gitignore                         # Git ignore patterns
├── .pre-commit-config.yaml            # Pre-commit hooks configuration
├── Makefile                           # Common commands (setup, test, clean)
│
├── configs/                           # Hydra configuration files
│   ├── config.yaml                    # Main config entry point
│   ├── model/                         # Model architecture configs
│   │   ├── encoder/
│   │   │   ├── prithvi_eo.yaml       # Prithvi-EO backbone config
│   │   │   ├── prithvi_eo_v2.yaml    # Prithvi-EO v2 config
│   │   │   ├── satmae.yaml           # SatMAE backbone config
│   │   │   ├── dinov2.yaml           # DINOv2 backbone config
│   │   │   └── utae.yaml             # U-TAE baseline config
│   │   ├── temporal/
│   │   │   ├── transformer.yaml      # Temporal transformer
│   │   │   ├── lstm.yaml             # ConvLSTM temporal module
│   │   │   └── attention.yaml        # Temporal attention module
│   │   ├── seg_head/
│   │   │   ├── simple.yaml           # Simple upsampling head
│   │   │   ├── fpn.yaml              # FPN-style decoder
│   │   │   └── upernet.yaml          # UPerNet decoder
│   │   ├── hazard_head/
│   │   │   ├── binary.yaml           # Binary hazard classification
│   │   │   ├── multiclass.yaml       # Multi-class (severity levels)
│   │   │   └── time_to_event.yaml    # Time-to-event prediction
│   │   ├── propagation/
│   │   │   ├── spatial_prop.yaml     # Spatial propagation module
│   │   │   └── graph_prop.yaml       # Graph-based propagation
│   │   └── full_model.yaml           # Complete model specification
│   │
│   ├── data/                          # Dataset configurations
│   │   ├── pastis.yaml               # PASTIS dataset config
│   │   ├── track_l.yaml              # Synthetic Track-L config
│   │   ├── breizhcrops.yaml          # BreizhCrops config
│   │   ├── cropharvest.yaml          # CropHarvest config
│   │   ├── usdm.yaml                 # USDM weak labels config
│   │   ├── usda_yields.yaml          # USDA yield data config
│   │   └── multi_dataset.yaml        # Multi-dataset mixing config
│   │
│   ├── training/                      # Training configurations
│   │   ├── optimizer/
│   │   │   ├── adam.yaml
│   │   │   ├── adamw.yaml
│   │   │   └── sgd.yaml
│   │   ├── scheduler/
│   │   │   ├── cosine.yaml
│   │   │   ├── step.yaml
│   │   │   └── onecycle.yaml
│   │   ├── single_task_seg.yaml      # Single-task segmentation
│   │   ├── single_task_hazard.yaml   # Single-task hazard prediction
│   │   ├── multi_task.yaml           # Multi-task training
│   │   └── pretrain_finetune.yaml    # Pretrain then finetune strategy
│   │
│   ├── experiment/                    # Complete experiment configs
│   │   ├── baseline_pastis.yaml      # Baseline on PASTIS
│   │   ├── synthetic_pretrain.yaml   # Pretrain on Track-L
│   │   ├── weak_supervision.yaml     # Train with USDM/Yields
│   │   ├── full_pipeline.yaml        # Full multi-dataset training
│   │   └── ablation/                 # Ablation studies
│   │       ├── no_propagation.yaml
│   │       ├── frozen_backbone.yaml
│   │       └── single_timestamp.yaml
│   │
│   └── paths/                         # Path configurations for different machines
│       ├── default.yaml              # Default paths
│       ├── local.yaml                # Local development paths
│       └── cluster.yaml              # Cluster/server paths
│
├── tti_seg/                           # Main source code package
│   ├── __init__.py
│   │
│   ├── models/                        # Model components
│   │   ├── __init__.py
│   │   ├── encoders/                 # Temporal encoders
│   │   │   ├── __init__.py
│   │   │   ├── base_encoder.py       # Abstract base class
│   │   │   ├── prithvi_encoder.py    # Prithvi-EO integration
│   │   │   ├── satmae_encoder.py     # SatMAE integration
│   │   │   ├── dinov2_encoder.py     # DINOv2 + temporal fusion
│   │   │   ├── utae_encoder.py       # U-TAE baseline
│   │   │   └── temporal_modules.py   # Temporal fusion modules
│   │   │
│   │   ├── heads/                    # Task-specific heads
│   │   │   ├── __init__.py
│   │   │   ├── segmentation_head.py  # Segmentation decoder
│   │   │   ├── hazard_head.py        # Hazard prediction head
│   │   │   └── base_head.py          # Abstract base class
│   │   │
│   │   ├── propagation/              # Spatial propagation modules
│   │   │   ├── __init__.py
│   │   │   ├── spatial_prop.py       # Learned affinity propagation
│   │   │   ├── graph_prop.py         # Graph-based propagation
│   │   │   └── utils.py              # Propagation utilities
│   │   │
│   │   ├── adapters/                 # Multi-sensor adapters
│   │   │   ├── __init__.py
│   │   │   ├── spectral_adapter.py   # Spectral band adaptation
│   │   │   └── sar_adapter.py        # SAR data adapter
│   │   │
│   │   ├── tti_seg_model.py          # Main TTI-Seg model (combines all components)
│   │   └── model_factory.py          # Factory for creating models from configs
│   │
│   ├── data/                          # Data loading and processing
│   │   ├── __init__.py
│   │   ├── datasets/                 # Dataset implementations
│   │   │   ├── __init__.py
│   │   │   ├── base_dataset.py       # Abstract base dataset
│   │   │   ├── pastis.py             # PASTIS dataset wrapper
│   │   │   ├── track_l.py            # Synthetic Track-L dataset
│   │   │   ├── breizhcrops.py        # BreizhCrops dataset
│   │   │   ├── cropharvest.py        # CropHarvest dataset
│   │   │   ├── weak_labels.py        # USDM/Yield weak label dataset
│   │   │   └── multi_dataset.py      # Multi-dataset wrapper
│   │   │
│   │   ├── preprocessing/            # Data preprocessing utilities
│   │   │   ├── __init__.py
│   │   │   ├── cloud_mask.py         # Cloud masking (QA60, Fmask)
│   │   │   ├── indices.py            # Vegetation indices (NDVI, EVI, etc.)
│   │   │   ├── normalization.py      # Data normalization
│   │   │   ├── slic.py               # SLIC superpixel segmentation
│   │   │   └── temporal_ops.py       # Temporal operations (interpolation, etc.)
│   │   │
│   │   ├── generators/               # Synthetic data generators
│   │   │   ├── __init__.py
│   │   │   ├── track_l_generator.py  # Track-L synthetic data generator
│   │   │   └── anomaly_detection.py  # NDVI anomaly detection
│   │   │
│   │   ├── transforms/               # Data augmentations
│   │   │   ├── __init__.py
│   │   │   ├── spatial.py            # Spatial augmentations
│   │   │   ├── temporal.py           # Temporal augmentations
│   │   │   └── spectral.py           # Spectral augmentations
│   │   │
│   │   ├── data_module.py            # Lightning DataModule
│   │   └── schema.py                 # Data schema definitions (Zarr, Parquet)
│   │
│   ├── training/                      # Training-related code
│   │   ├── __init__.py
│   │   ├── lightning_module.py       # PyTorch Lightning module
│   │   ├── losses/                   # Loss functions
│   │   │   ├── __init__.py
│   │   │   ├── segmentation_loss.py  # Dice, CE, Focal loss
│   │   │   ├── hazard_loss.py        # Hazard-specific losses
│   │   │   ├── multi_task_loss.py    # Multi-task loss weighting
│   │   │   └── survival_loss.py      # Time-to-event losses
│   │   │
│   │   ├── metrics/                  # Evaluation metrics
│   │   │   ├── __init__.py
│   │   │   ├── segmentation.py       # IoU, Dice, F1
│   │   │   ├── hazard.py             # Hazard-specific metrics
│   │   │   └── uncertainty.py        # Uncertainty metrics
│   │   │
│   │   ├── callbacks/                # Lightning callbacks
│   │   │   ├── __init__.py
│   │   │   ├── visualization.py      # Visualize predictions
│   │   │   ├── model_checkpoint.py   # Custom checkpointing
│   │   │   └── early_stopping.py     # Custom early stopping
│   │   │
│   │   └── trainer.py                # Training orchestration
│   │
│   ├── evaluation/                    # Evaluation code
│   │   ├── __init__.py
│   │   ├── evaluator.py              # Model evaluation
│   │   ├── uncertainty.py            # Uncertainty quantification
│   │   └── visualization.py          # Result visualization
│   │
│   └── utils/                         # Utility functions
│       ├── __init__.py
│       ├── config.py                 # Config utilities
│       ├── logging_utils.py          # Logging setup
│       ├── checkpoint.py             # Checkpoint utilities
│       ├── download.py               # Download pretrained weights
│       └── geo_utils.py              # Geospatial utilities
│
├── scripts/                           # Standalone scripts
│   ├── setup/                        # Setup scripts
│   │   ├── install_dependencies.sh   # Install all dependencies
│   │   ├── download_datasets.py      # Download public datasets
│   │   ├── download_weights.py       # Download pretrained weights
│   │   └── setup_paths.py            # Set up directory structure
│   │
│   ├── preprocessing/                # Data preprocessing scripts
│   │   ├── prepare_pastis.py         # Prepare PASTIS dataset
│   │   ├── prepare_track_l.py        # Generate Track-L synthetic data
│   │   ├── prepare_breizhcrops.py    # Prepare BreizhCrops
│   │   ├── prepare_cropharvest.py    # Prepare CropHarvest
│   │   ├── prepare_usdm.py           # Prepare USDM data
│   │   └── prepare_usda_yields.py    # Prepare USDA yield data
│   │
│   ├── training/                     # Training scripts
│   │   ├── train.py                  # Main training script
│   │   ├── train_distributed.py      # Multi-GPU distributed training
│   │   └── resume_training.py        # Resume from checkpoint
│   │
│   ├── evaluation/                   # Evaluation scripts
│   │   ├── evaluate.py               # Evaluate model
│   │   ├── inference.py              # Run inference
│   │   └── generate_predictions.py   # Generate prediction maps
│   │
│   └── analysis/                     # Analysis and visualization
│       ├── visualize_data.py         # Visualize dataset samples
│       ├── visualize_results.py      # Visualize model predictions
│       ├── ablation_study.py         # Run ablation studies
│       └── compare_models.py         # Compare different models
│
├── tests/                             # Test suite
│   ├── __init__.py
│   ├── conftest.py                   # Pytest fixtures
│   ├── unit/                         # Unit tests
│   │   ├── test_models.py
│   │   ├── test_data.py
│   │   ├── test_losses.py
│   │   └── test_metrics.py
│   ├── integration/                  # Integration tests
│   │   ├── test_training.py
│   │   ├── test_data_loading.py
│   │   └── test_end_to_end.py
│   └── smoke/                        # Smoke tests
│       ├── test_overfit.py
│       └── test_one_epoch.py
│
├── notebooks/                         # Jupyter notebooks
│   ├── 01_data_exploration.ipynb     # Explore datasets
│   ├── 02_model_prototyping.ipynb    # Prototype model components
│   ├── 03_visualization.ipynb        # Visualize results
│   └── 04_analysis.ipynb             # Analyze experiments
│
├── docs/                              # Documentation
│   ├── index.md                      # Documentation home
│   ├── architecture.md               # Architecture overview
│   ├── data.md                       # Data documentation
│   ├── models.md                     # Model documentation
│   ├── training.md                   # Training guide
│   ├── evaluation.md                 # Evaluation guide
│   └── api/                          # API documentation
│       └── ...
│
├── experiments/                       # Experiment tracking
│   ├── logs/                         # Training logs
│   ├── checkpoints/                  # Model checkpoints
│   ├── predictions/                  # Model predictions
│   └── figures/                      # Generated figures
│
└── data/                              # Data directory (gitignored)
    ├── raw/                          # Raw downloaded data
    │   ├── pastis/
    │   ├── breizhcrops/
    │   ├── cropharvest/
    │   ├── usdm/
    │   └── usda_yields/
    ├── processed/                    # Processed data (Zarr/Parquet)
    │   ├── track_l/
    │   ├── track_m/
    │   └── metadata/
    ├── interim/                      # Intermediate data
    └── external/                     # External data (Sentinel-2, etc.)
```

## Key Design Principles

### 1. Modularity
- Each component (encoder, head, dataset) is independent and swappable
- Clear interfaces via abstract base classes
- Easy to add new components without modifying existing code

### 2. Configuration Management
- Hydra for hierarchical configuration
- Easy experiment composition: mix and match configs
- Version-controlled experiment configurations

### 3. Reproducibility
- All random seeds managed centrally
- Logging of all hyperparameters
- Checkpoint all experiments
- Git commit hash tracked in logs

### 4. Scalability
- Lightning for multi-GPU training
- Efficient data loading with TorchData/Zarr
- Supports distributed training out-of-the-box

### 5. Testability
- Comprehensive test suite (unit, integration, smoke)
- CI/CD integration
- Pre-commit hooks for code quality

### 6. Maintainability
- Clear documentation
- Type hints throughout
- Consistent code style (Black, isort)
- Modular structure

## Configuration System (Hydra)

The configuration system uses Hydra for composition. Example usage:

```bash
# Run baseline experiment
python scripts/training/train.py experiment=baseline_pastis

# Override specific components
python scripts/training/train.py \
    model/encoder=satmae \
    data=track_l \
    training=multi_task

# Multi-run with different backbones
python scripts/training/train.py -m \
    model/encoder=prithvi_eo,satmae,dinov2 \
    experiment=baseline_pastis
```

## Data Organization

### Zarr Schema
All image time series stored in Zarr format:
- Chunked for efficient access
- Supports lazy loading
- Compression enabled

### Parquet Schema
Metadata and labels stored in Parquet:
- Fast querying
- Efficient storage
- Easy to inspect with pandas

### Standard Sample Format
All datasets output standardized batches:
```python
{
    "image": Tensor[B, T, C, H, W],      # Image time series
    "mask": Tensor[B, H, W],             # Segmentation mask (if available)
    "hazard_label": Tensor[B],           # Hazard label (if available)
    "region_mask": Tensor[B, H, W],      # Region of interest mask
    "metadata": Dict,                     # Additional metadata
}
```

## Development Workflow

### Initial Setup
1. Clone repository
2. Run `make setup` to create environment
3. Run `make download-data` to get datasets
4. Run `make download-weights` to get pretrained models
5. Run `make test` to verify installation

### Development Cycle
1. Create feature branch
2. Implement changes
3. Run tests: `make test`
4. Run linting: `make lint`
5. Commit (pre-commit hooks run automatically)
6. Push and create PR

### Running Experiments
1. Create/modify config in `configs/experiment/`
2. Run: `python scripts/training/train.py experiment=your_experiment`
3. Monitor with W&B or TensorBoard
4. Evaluate: `python scripts/evaluation/evaluate.py checkpoint=path/to/ckpt`

## Testing Strategy

### Unit Tests (Fast, ~1-2 min)
- Test individual components
- Mock data and models
- Run on CPU

### Integration Tests (Medium, ~5-10 min)
- Test component interactions
- Use small real data samples
- Run on CPU/GPU

### Smoke Tests (Slow, ~30 min)
- Overfit on small batch
- One epoch training
- Full pipeline end-to-end
- Run on GPU

## Documentation

### Code Documentation
- Docstrings for all public functions/classes (Google style)
- Type hints throughout
- Inline comments for complex logic

### User Documentation
- README: Quick start guide
- SETUP: Detailed setup instructions
- docs/: Comprehensive documentation
- notebooks/: Interactive tutorials

## Experiment Tracking

### Weights & Biases Integration
- Automatic logging of metrics
- Model checkpointing
- Hyperparameter tracking
- Visualization dashboards

### TensorBoard Alternative
- Can use TensorBoard instead/alongside W&B
- Configured in training config

## GPU Utilization

### Multi-GPU Training
- Lightning DDP (Distributed Data Parallel)
- Automatic batch distribution
- Gradient accumulation support

### GPU Allocation Strategy
- Training: 4× RTX 6000 (DDP)
- Evaluation/Inference: 2× RTX 4090
- Development/Debugging: Single GPU

## Next Steps

See SETUP.md for detailed setup instructions.
