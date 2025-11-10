# TTI-Seg Phase 1: Project Setup & Planning - COMPLETE ✓

## Summary

Phase 1 of the TTI-Seg project is now complete! This document summarizes all deliverables, key decisions, and next steps.

**Date Completed**: November 7, 2025
**Phase Duration**: Day 1
**Status**: ✅ ALL DELIVERABLES COMPLETE

---

## 📋 Deliverables Completed

### ✅ 1. Architecture Analysis

**File**: `PROJECT_STRUCTURE.md` (Section: Step 1)

**Key Outputs**:
- Identified 5 core modules with clear dependencies
- Created dependency graph showing critical path
- Mapped 14 components with priority levels (P0-P3)
- Analyzed 3 pretrained model options (Prithvi-EO, SatMAE, DINOv2)

**Critical Decisions**:
1. **Primary Backbone**: Prithvi-EO (IBM-NASA, 1TB pretraining on HLS)
2. **Starting Dataset**: PASTIS (validates pipeline, then add Track-L synthetic)
3. **Critical Path**: Data infrastructure → PASTIS → Temporal encoder → Seg head → Multi-task
4. **Timeline**: 20 weeks to baseline, 32 weeks buffer for experiments/writing

---

### ✅ 2. Project Structure

**Files Created**:
- `PROJECT_STRUCTURE.md` - Complete directory tree with explanations
- Directory structure defined for all modules

**Key Features**:
- **Modular Design**: Swappable components (encoders, heads, datasets)
- **Clear Separation**: Models, data, training, configs, scripts, tests
- **Scalability**: Supports multi-GPU, distributed training, large datasets
- **Reproducibility**: Version-controlled configs, experiment tracking

**Directory Highlights**:
```
tti_seg/          # Main package (models, data, training)
configs/          # Hydra configs (composable experiments)
scripts/          # Preprocessing, training, evaluation
tests/            # Unit, integration, smoke tests
data/             # Raw, processed, external (gitignored)
experiments/      # Logs, checkpoints, predictions (gitignored)
```

---

### ✅ 3. Environment Setup

**Files Created**:
- `environment.yml` - Conda environment with all dependencies
- `requirements.txt` - Pip requirements (alternative installation)
- `pyproject.toml` - Modern Python packaging (PEP 518)
- `setup.py` - Backward-compatible setup

**Key Dependencies**:
- **PyTorch**: 2.1.0 with CUDA 12.1 support
- **Lightning**: 2.1.0 for multi-GPU training
- **TorchGeo**: 0.5.1 for geospatial datasets
- **MMSegmentation**: 1.2.1 for segmentation models
- **Hydra**: 1.3.2 for configuration management
- **Weights & Biases**: 0.15.8 for experiment tracking

**Pretrained Models**:
- Prithvi-EO from HuggingFace
- SatMAE from Zenodo
- DINOv2 from PyTorch Hub

---

### ✅ 4. Configuration System

**Files Created**:
- `configs/config.yaml` - Main config entry point
- `configs/model/encoder/prithvi_eo.yaml` - Prithvi-EO encoder config
- `configs/model/full_model.yaml` - Complete model specification
- `configs/data/pastis.yaml` - PASTIS dataset config
- `configs/training/multi_task.yaml` - Multi-task training config
- `configs/training/optimizer/adamw.yaml` - AdamW optimizer
- `configs/training/scheduler/cosine.yaml` - Cosine scheduler
- `configs/experiment/baseline_pastis.yaml` - First experiment config
- `configs/paths/default.yaml` - Default paths

**Key Features**:
- **Hierarchical Composition**: Mix and match configs
- **Easy Experiments**: Single command to run different setups
- **Reproducibility**: All hyperparameters version-controlled
- **Flexibility**: Override any parameter from command line

**Usage Examples**:
```bash
# Run baseline experiment
python scripts/training/train.py experiment=baseline_pastis

# Change encoder
python scripts/training/train.py model/encoder=satmae

# Override parameters
python scripts/training/train.py \
    data.dataloader.batch_size=32 \
    training.learning_rate=1e-3
```

---

### ✅ 5. Development Tools

**Files Created**:
- `.gitignore` - Excludes data, checkpoints, logs (311 lines)
- `.pre-commit-config.yaml` - Code quality hooks (Black, isort, flake8, mypy)
- `Makefile` - Common commands (setup, test, train, clean)

**Pre-commit Hooks**:
- **Black**: Code formatting (line length 100)
- **isort**: Import sorting
- **flake8**: Linting with custom rules
- **mypy**: Static type checking
- **autoflake**: Remove unused imports
- **bandit**: Security checks
- **codespell**: Spelling checks
- **nbQA**: Notebook formatting

**Makefile Commands**:
```bash
make quickstart      # Complete setup
make test            # Run all tests
make test-fast       # Run unit tests only
make lint            # Run linters
make format          # Format code
make train-baseline  # Train baseline model
make download-data   # Download datasets
make download-weights # Download pretrained models
make verify-install  # Verify installation
```

---

### ✅ 6. Documentation

**Files Created**:
- `README.md` - Project overview and quick start (500+ lines)
- `SETUP.md` - Detailed setup instructions (800+ lines)
- `PROJECT_STRUCTURE.md` - Architecture and structure (600+ lines)
- `PHASE1_SUMMARY.md` - This file

**Documentation Highlights**:
- **README.md**: Overview, quick start, architecture, datasets, usage examples
- **SETUP.md**: Installation methods, troubleshooting, verification steps
- **PROJECT_STRUCTURE.md**: Complete directory tree, design principles, workflows

---

## 🎯 Key Decisions & Rationale

### 1. Pretrained Model Selection

**Decision**: Start with **Prithvi-EO** as primary backbone

**Rationale**:
- Pretrained on 1TB of HLS (Harmonized Landsat-Sentinel) data - exactly your domain
- Multi-temporal by design (accepts 3 timesteps × 6 bands)
- Already demonstrated success on crop segmentation tasks
- IBM provides model cards, weights, and MMSeg integration examples
- Most aligned with TTI-Seg's requirements

**Backup Plan**: If Prithvi-EO's fixed 3-timestep input is too limiting, pivot to DINOv2 as spatial encoder + custom temporal fusion

### 2. Dataset Integration Order

**Decision**: PASTIS → Track-L → Weak Labels (USDM/Yields)

**Rationale**:
1. **PASTIS first**: Pre-packaged, TorchGeo support, validates entire pipeline, fast iteration
2. **Track-L second**: Custom preprocessing, builds on validated infrastructure, adds hazard patterns
3. **Weak labels third**: Complex integration, requires baseline model working first

**Progression**:
- Phase 1: PASTIS → baseline segmentation model
- Phase 2: Track-L synthetic → add hazard-specific patterns
- Phase 3: Weak labels (USDM/Yields) → real-world hazard supervision

### 3. Configuration Management

**Decision**: Use **Hydra** for hierarchical configuration

**Rationale**:
- Composable configs (mix and match components)
- Override parameters from command line
- Multi-run sweeps for hyperparameter tuning
- Version-controlled experiment configurations
- Integration with Lightning and W&B

**Alternative Considered**: argparse (too rigid, no composition)

### 4. Training Framework

**Decision**: **PyTorch Lightning** for training

**Rationale**:
- Multi-GPU training out-of-the-box (DDP)
- Reduces boilerplate code
- Standardized callbacks (checkpointing, early stopping)
- Easy logging integration (W&B, TensorBoard)
- Team can focus on model/data, not training loops

**Hardware Utilization**:
- Training: 4× RTX 6000 (DDP)
- Evaluation: 2× RTX 4090
- Development: Single GPU

### 5. Data Format

**Decision**: **Zarr** for imagery, **Parquet** for labels

**Rationale**:
- **Zarr**: Chunked, compressed, supports lazy loading, efficient for large time series
- **Parquet**: Fast querying, columnar format, easy to inspect with pandas
- Both integrate well with Dask for distributed processing

**Alternative Considered**: HDF5 (less flexible chunking, worse for cloud storage)

---

## 📊 Implementation Roadmap

### Critical Path (6-7 Weeks to Baseline)

| Phase | Tasks | Duration | Priority |
|-------|-------|----------|----------|
| **Phase 0** | ✅ Project setup & planning | ✅ 1 day | P0 |
| **Phase 1** | Data infrastructure (Zarr, preprocessing, PASTIS) | 2 weeks | P0 |
| **Phase 2** | Baseline model (encoder + seg head + training) | 2 weeks | P0 |
| **Phase 3** | Multi-task extension (hazard head) | 1 week | P0 |
| **Phase 4** | Track-L synthetic data | 1 week | P1 |
| **Phase 5** | Weak labels (USDM/Yields) | 1 week | P2 |
| **Phase 6** | Spatial propagation | 1 week | P2 |
| **Phase 7** | Advanced features & experiments | 3 weeks | P3 |
| **Phase 8** | Paper writing | 4 weeks | P0 |

**Total**: 20 weeks for implementation + 32 weeks buffer = **52 weeks to CVPR 2026**

### Detailed Phase Breakdown

#### ✅ Phase 0: Project Setup (COMPLETE)
- [x] Architecture analysis
- [x] Project structure design
- [x] Environment setup files
- [x] Configuration system
- [x] Development tools (.gitignore, pre-commit, Makefile)
- [x] Documentation (README, SETUP, PROJECT_STRUCTURE)

#### Phase 1: Core Data Pipeline (Weeks 2-3)
- [ ] Implement Zarr storage schema
- [ ] Create preprocessing utilities
  - [ ] Cloud masking (QA60, Fmask)
  - [ ] NDVI computation
  - [ ] Normalization
- [ ] Integrate PASTIS via TorchGeo
- [ ] Build unified DataModule interface
- [ ] Write data validation tests
- **Milestone**: Successfully load and visualize PASTIS batches

#### Phase 2: Baseline Model (Weeks 4-5)
- [ ] Implement temporal encoder with Prithvi-EO
- [ ] Build segmentation head (MMSeg-based)
- [ ] Create Lightning training module
- [ ] Implement segmentation metrics (IoU, F1)
- [ ] Training loop with logging (W&B)
- **Milestone**: Train baseline on PASTIS, achieve >70% mIoU

#### Phase 3: Multi-Task Extension (Week 6)
- [ ] Implement hazard prediction head
- [ ] Add multi-task loss weighting
- [ ] Extend Lightning module for dual objectives
- **Milestone**: Joint training on PASTIS (seg + dummy hazard labels)

#### Phase 4: Synthetic Track-L (Weeks 7-8)
- [ ] Build Track-L synthetic data generator
  - [ ] NDVI z-score computation
  - [ ] SLIC superpixel segmentation
  - [ ] Event labeling heuristic
- [ ] Integrate Track-L into DataModule
- [ ] Train on synthetic hazard data
- **Milestone**: Model learns to segment NDVI anomalies

#### Phase 5: Weak Label Integration (Weeks 9-10)
- [ ] Process USDM drought data
- [ ] Process USDA yield data
- [ ] Implement region masking for weak labels
- [ ] Add censoring/delay bins for hazard head
- **Milestone**: Multi-dataset training with real hazard labels

#### Phase 6: Spatial Propagation (Weeks 11-12)
- [ ] Implement learned affinity propagation
- [ ] Make it differentiable and end-to-end trainable
- [ ] Ablation study: with vs without propagation
- **Milestone**: Improved segmentation coherence

#### Phase 7: Advanced Features (Weeks 13-15)
- [ ] Add BreizhCrops and CropHarvest loaders
- [ ] Implement spectral adapters (optional)
- [ ] Add uncertainty quantification (MC dropout)
- [ ] Experiment with graph module (optional)
- **Milestone**: Full system with all datasets

#### Phase 8: Paper & Submission (Weeks 16-20)
- [ ] Hyperparameter tuning
- [ ] Train ensemble models
- [ ] Generate visualizations and ablations
- [ ] Write paper
- [ ] Prepare supplementary materials
- **Milestone**: Submit to CVPR 2026 (Nov 26, 2025)

---

## ✅ Answered Questions

### 1. What's the critical path for implementation?

**Answer**: Data infrastructure → PASTIS integration → Temporal encoder → Segmentation head → Lightning training → Hazard head → Track-L → Weak labels

**Timeline**: ~6-7 weeks to baseline multi-task model

### 2. Which pretrained model should we start with?

**Answer**: **Prithvi-EO** (with Prithvi-EO 2.0 if available)

**Rationale**: Pretrained on 1TB HLS data, multi-temporal by design, proven on crop tasks, exact domain match

**Backup**: DINOv2 as spatial encoder if Prithvi-EO constraints are too limiting

### 3. Should we implement synthetic Track-L data first or start with PASTIS?

**Answer**: **Start with PASTIS, then add Track-L**

**Rationale**:
- PASTIS validates entire pipeline (data → model → training)
- TorchGeo has built-in support (fast integration)
- Provides supervised baseline for segmentation
- Track-L requires custom preprocessing (build on validated infrastructure)

### 4. How should we structure configs to easily switch between experiments?

**Answer**: **Hierarchical Hydra configs with composition**

**Structure**:
```
configs/
├── model/encoder/         # Swap backbones
├── data/                  # Swap datasets
├── training/              # Swap training strategies
└── experiment/            # Complete experiment configs
```

**Usage**: `python train.py experiment=baseline_pastis model/encoder=satmae`

### 5. What testing strategy will catch integration issues early?

**Answer**: **Multi-level testing pyramid**

**Levels**:
1. **Unit tests**: Per-module (fast, CPU)
2. **Integration tests**: Component combinations (medium, CPU/GPU)
3. **Smoke tests**: Overfit single batch, one epoch (slow, GPU)
4. **Data validation**: Visualize samples, check distributions

**CI/CD**: Pre-commit hooks + GitHub Actions for unit/integration + nightly smoke tests

---

## 🚀 Next Steps (Week 2)

### Immediate Actions

1. **Verify Setup** (Day 1-2)
   ```bash
   # Create conda environment
   conda env create -f environment.yml
   conda activate tti-seg

   # Install package
   pip install -e ".[dev]"

   # Install hooks
   pre-commit install

   # Verify
   make verify-install
   make test-fast
   ```

2. **Download Data** (Day 2-3)
   ```bash
   # Download PASTIS
   python scripts/setup/download_datasets.py --datasets pastis

   # Download Prithvi-EO weights
   python scripts/setup/download_weights.py --models prithvi_eo
   ```

3. **Explore Data** (Day 3-4)
   - Run `notebooks/01_data_exploration.ipynb`
   - Visualize PASTIS samples
   - Understand label distributions
   - Test TorchGeo loading

4. **Implement Data Pipeline** (Week 2)
   - Create `tti_seg/data/schema.py` (Zarr/Parquet schemas)
   - Create `tti_seg/data/preprocessing/cloud_mask.py`
   - Create `tti_seg/data/preprocessing/indices.py` (NDVI)
   - Create `tti_seg/data/datasets/pastis.py`
   - Create `tti_seg/data/data_module.py`
   - Write tests for data loading

5. **Start Model Implementation** (End of Week 2)
   - Create `tti_seg/models/encoders/base_encoder.py`
   - Create `tti_seg/models/encoders/prithvi_encoder.py`
   - Test loading Prithvi-EO weights
   - Test forward pass with dummy data

---

## 📝 Files Created (Summary)

### Configuration & Setup (13 files)
- ✅ `environment.yml`
- ✅ `requirements.txt`
- ✅ `pyproject.toml`
- ✅ `setup.py`
- ✅ `.gitignore`
- ✅ `.pre-commit-config.yaml`
- ✅ `Makefile`
- ✅ `configs/config.yaml`
- ✅ `configs/model/encoder/prithvi_eo.yaml`
- ✅ `configs/model/full_model.yaml`
- ✅ `configs/data/pastis.yaml`
- ✅ `configs/training/multi_task.yaml`
- ✅ `configs/training/optimizer/adamw.yaml`
- ✅ `configs/training/scheduler/cosine.yaml`
- ✅ `configs/experiment/baseline_pastis.yaml`
- ✅ `configs/paths/default.yaml`

### Documentation (4 files)
- ✅ `README.md`
- ✅ `SETUP.md`
- ✅ `PROJECT_STRUCTURE.md`
- ✅ `PHASE1_SUMMARY.md` (this file)

**Total**: 17 files, ~6,000 lines of configuration and documentation

---

## 📈 Success Metrics

### Phase 1 (Setup) - COMPLETE ✓
- [x] All configuration files created
- [x] Environment setup documented
- [x] Architecture fully designed
- [x] Development tools configured
- [x] Documentation complete

### Phase 2 (Data Pipeline) - Target: End of Week 3
- [ ] PASTIS dataset loading works
- [ ] Data augmentation pipeline functional
- [ ] Zarr storage schema implemented
- [ ] DataModule returns standardized batches
- [ ] Data visualization notebook complete

### Phase 3 (Baseline Model) - Target: End of Week 5
- [ ] Prithvi-EO encoder integrated
- [ ] Segmentation head implemented
- [ ] Training loop works end-to-end
- [ ] Achieves >50% mIoU on PASTIS validation (sanity check)
- [ ] W&B logging functional

### Phase 4 (Full Baseline) - Target: End of Week 7
- [ ] Achieves >70% mIoU on PASTIS (competitive)
- [ ] Training stable across multiple runs
- [ ] Checkpointing and resuming works
- [ ] Multi-GPU training functional
- [ ] Code passes all tests

---

## 🎓 Lessons Learned

### What Went Well
1. **Comprehensive Planning**: Detailed architecture analysis saved future decisions
2. **Modular Design**: Clear separation of concerns makes future development easier
3. **Configuration System**: Hydra provides flexibility for experiments
4. **Documentation First**: Thorough docs will help onboard team members

### Potential Risks
1. **Data Pipeline Complexity**: Multiple heterogeneous datasets may cause integration issues
   - **Mitigation**: Start with simplest (PASTIS), add complexity incrementally
2. **Pretrained Model Integration**: Prithvi-EO may have unexpected constraints
   - **Mitigation**: Have backup plan (DINOv2), test early
3. **Multi-task Learning**: Balancing losses is non-trivial
   - **Mitigation**: Start single-task, add multi-task gradually, try uncertainty weighting

### Recommendations
1. **Test Early, Test Often**: Write tests as you implement, not after
2. **Version Control**: Commit frequently with clear messages
3. **Experiment Tracking**: Log every experiment to W&B from day 1
4. **Code Reviews**: Have team members review each other's PRs
5. **Weekly Sync**: Meet weekly to discuss progress and blockers

---

## 🤝 Team Allocation (3 Persons)

### Week 2-3: Data Pipeline
- **Person A**: Zarr schema, preprocessing utilities (cloud mask, NDVI)
- **Person B**: PASTIS integration, DataModule, augmentations
- **Person C**: Data validation tests, visualization notebook

### Week 4-5: Baseline Model
- **Person A**: Temporal encoder (Prithvi-EO integration)
- **Person B**: Segmentation head, losses, metrics
- **Person C**: Lightning module, training loop, logging

### Week 6+: Parallel Work
- **Person A**: Model components (hazard head, propagation)
- **Person B**: Data pipeline expansion (Track-L, weak labels)
- **Person C**: Experiments, ablations, paper writing support

---

## 📚 References

### Implementation Plan
- See `TTI-Seg(hz) Implementation Plan.pdf` for detailed technical specifications

### Key Papers/Resources
1. **Prithvi-EO**: [HuggingFace Model Card](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-1.0-100M)
2. **SatMAE**: [Project Page](https://sustainlab-group.github.io/SatMAE/)
3. **DINOv2**: [GitHub](https://github.com/facebookresearch/dinov2)
4. **PASTIS**: [Paper](https://arxiv.org/abs/2107.07933)
5. **U-TAE**: [GitHub](https://github.com/VSainteuf/utae-paps)
6. **TSViT**: [Paper](https://arxiv.org/abs/2301.04944)

### Tools & Libraries
- PyTorch Lightning: https://lightning.ai/
- TorchGeo: https://torchgeo.readthedocs.io/
- Hydra: https://hydra.cc/
- Weights & Biases: https://wandb.ai/

---

## ✅ Phase 1 Sign-Off

**Status**: ✅ COMPLETE
**Date**: November 7, 2025
**Next Phase**: Phase 1 - Core Data Pipeline (Weeks 2-3)
**Go/No-Go**: 🟢 GO FOR PHASE 1 IMPLEMENTATION

---

**Prepared by**: Claude Code (AI Assistant)
**Reviewed by**: [Team Lead Name]
**Approved by**: [Principal Investigator Name]

---

**Ready to begin implementation! 🚀**
