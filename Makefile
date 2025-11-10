.PHONY: help setup setup-conda setup-pip install install-dev test test-fast test-slow lint format clean clean-all download-data download-weights docs
 .PHONY: sync sync-dry-run

.DEFAULT_GOAL := help

PYTHON := python
PIP := pip
CONDA := conda
PYTEST := pytest
BLACK := black
ISORT := isort
FLAKE8 := flake8
MYPY := mypy

# Directory paths
SRC_DIR := tti_seg
TEST_DIR := tests
DOCS_DIR := docs
DATA_DIR := data
EXPERIMENTS_DIR := experiments

help:  ## Show this help message
	@echo "TTI-Seg Makefile Commands:"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
	@echo ""

# ============================================================================
# Environment Setup
# ============================================================================

setup: setup-conda  ## Set up development environment (default: conda)

setup-conda:  ## Set up conda environment
	@echo "Creating conda environment..."
	$(CONDA) env create -f environment.yml
	@echo ""
	@echo "Environment created! Activate with:"
	@echo "  conda activate tti-seg"
	@echo ""
	@echo "Then install pre-commit hooks with:"
	@echo "  make install-hooks"

setup-pip:  ## Set up pip environment
	@echo "Creating virtual environment..."
	$(PYTHON) -m venv venv
	@echo "Activating and installing dependencies..."
	. venv/bin/activate && $(PIP) install --upgrade pip setuptools wheel
	. venv/bin/activate && $(PIP) install -r requirements.txt
	@echo ""
	@echo "Environment created! Activate with:"
	@echo "  source venv/bin/activate"
	@echo ""
	@echo "Then install pre-commit hooks with:"
	@echo "  make install-hooks"

install:  ## Install package in editable mode
	$(PIP) install -e .

install-dev:  ## Install package with development dependencies
	$(PIP) install -e ".[dev,docs]"

install-all:  ## Install package with all optional dependencies
	$(PIP) install -e ".[all]"

install-hooks:  ## Install pre-commit hooks
	pre-commit install
	@echo "Pre-commit hooks installed!"

# ============================================================================
# Testing
# ============================================================================

test:  ## Run all tests
	$(PYTEST) $(TEST_DIR) -v --cov=$(SRC_DIR) --cov-report=html --cov-report=term

test-fast:  ## Run fast tests only (exclude slow and GPU tests)
	$(PYTEST) $(TEST_DIR) -v -m "not slow and not gpu" --cov=$(SRC_DIR) --cov-report=term

test-slow:  ## Run slow tests
	$(PYTEST) $(TEST_DIR) -v -m "slow" --cov=$(SRC_DIR)

test-gpu:  ## Run GPU tests
	$(PYTEST) $(TEST_DIR) -v -m "gpu" --cov=$(SRC_DIR)

test-unit:  ## Run unit tests
	$(PYTEST) $(TEST_DIR)/unit -v --cov=$(SRC_DIR)

test-integration:  ## Run integration tests
	$(PYTEST) $(TEST_DIR)/integration -v --cov=$(SRC_DIR)

test-smoke:  ## Run smoke tests
	$(PYTEST) $(TEST_DIR)/smoke -v

test-parallel:  ## Run tests in parallel
	$(PYTEST) $(TEST_DIR) -n auto -v --cov=$(SRC_DIR)

coverage:  ## Generate coverage report
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=html
	@echo "Coverage report generated in htmlcov/index.html"

# ============================================================================
# Code Quality
# ============================================================================

lint:  ## Run all linters
	@echo "Running flake8..."
	$(FLAKE8) $(SRC_DIR) $(TEST_DIR) --max-line-length=100
	@echo "Running mypy..."
	$(MYPY) $(SRC_DIR) --ignore-missing-imports
	@echo "Linting complete!"

format:  ## Format code with black and isort
	@echo "Running black..."
	$(BLACK) $(SRC_DIR) $(TEST_DIR) scripts --line-length=100
	@echo "Running isort..."
	$(ISORT) $(SRC_DIR) $(TEST_DIR) scripts --profile=black
	@echo "Formatting complete!"

check-format:  ## Check if code is formatted correctly
	$(BLACK) $(SRC_DIR) $(TEST_DIR) --check --line-length=100
	$(ISORT) $(SRC_DIR) $(TEST_DIR) --check --profile=black

pre-commit:  ## Run pre-commit hooks on all files
	pre-commit run --all-files

# ============================================================================
# Data and Model Setup
# ============================================================================

setup-dirs:  ## Create necessary directories
	@echo "Creating directory structure..."
	@mkdir -p $(DATA_DIR)/{raw,processed,interim,external}
	@mkdir -p $(DATA_DIR)/raw/{pastis,breizhcrops,cropharvest,usdm,usda_yields}
	@mkdir -p $(DATA_DIR)/processed/{track_l,track_m,metadata}
	@mkdir -p $(EXPERIMENTS_DIR)/{logs,checkpoints,predictions,figures}
	@mkdir -p pretrained
	@echo "Directories created!"

download-data:  ## Download public datasets
	@echo "Downloading datasets..."
	$(PYTHON) scripts/setup/download_datasets.py
	@echo "Download complete!"

download-weights:  ## Download pretrained model weights
	@echo "Downloading pretrained weights..."
	$(PYTHON) scripts/setup/download_weights.py
	@echo "Download complete!"

preprocess-pastis:  ## Preprocess PASTIS dataset
	$(PYTHON) scripts/preprocessing/prepare_pastis.py

preprocess-track-l:  ## Generate Track-L synthetic data
	$(PYTHON) scripts/preprocessing/prepare_track_l.py

preprocess-all:  ## Preprocess all datasets
	@echo "Preprocessing all datasets..."
	$(PYTHON) scripts/preprocessing/prepare_pastis.py
	$(PYTHON) scripts/preprocessing/prepare_track_l.py
	$(PYTHON) scripts/preprocessing/prepare_breizhcrops.py
	$(PYTHON) scripts/preprocessing/prepare_cropharvest.py
	@echo "Preprocessing complete!"

# ============================================================================
# Training and Evaluation
# ============================================================================

train-baseline:  ## Train baseline model on PASTIS
	$(PYTHON) scripts/training/train.py experiment=baseline_pastis

train-synthetic:  ## Train on synthetic Track-L data
	$(PYTHON) scripts/training/train.py experiment=synthetic_pretrain

train-full:  ## Train full multi-task model
	$(PYTHON) scripts/training/train.py experiment=full_pipeline

evaluate:  ## Evaluate trained model
	$(PYTHON) scripts/evaluation/evaluate.py

# ============================================================================
# Documentation
# ============================================================================

docs:  ## Build documentation
	@echo "Building documentation..."
	cd $(DOCS_DIR) && make html
	@echo "Documentation built! Open docs/_build/html/index.html"

docs-clean:  ## Clean documentation build
	cd $(DOCS_DIR) && make clean

docs-serve:  ## Serve documentation locally
	cd $(DOCS_DIR)/_build/html && $(PYTHON) -m http.server 8000

# ============================================================================
# Cleaning
# ============================================================================

clean:  ## Clean temporary files and caches
	@echo "Cleaning temporary files..."
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type f -name ".coverage" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type d -name ".ipynb_checkpoints" -exec rm -rf {} +
	rm -rf build dist
	@echo "Cleaning complete!"

clean-data:  ## Clean processed data (keeps raw data)
	@echo "Cleaning processed data..."
	rm -rf $(DATA_DIR)/processed/*
	rm -rf $(DATA_DIR)/interim/*
	@echo "Processed data cleaned!"

clean-experiments:  ## Clean experiment outputs
	@echo "Cleaning experiments..."
	rm -rf $(EXPERIMENTS_DIR)/*
	rm -rf outputs/
	rm -rf multirun/
	rm -rf wandb/
	@echo "Experiments cleaned!"

clean-all: clean clean-data clean-experiments  ## Clean everything

# ============================================================================
# Utilities
# ============================================================================

notebook:  ## Start Jupyter Lab
	jupyter lab

shell:  ## Start IPython shell with package imported
	$(PYTHON) -c "import tti_seg; import IPython; IPython.embed()"

check-gpu:  ## Check GPU availability
	$(PYTHON) -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU count: {torch.cuda.device_count()}'); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"

env-info:  ## Show environment information

sync:  ## Sync repo to server (set REMOTE or pass as arg to script)
	@bash scripts/ops/sync_to_server.sh $(REMOTE)

sync-dry-run:  ## Dry run rsync to server (no changes)
	@bash scripts/ops/sync_to_server.sh $(REMOTE) --dry-run
	@echo "Python version:"
	@$(PYTHON) --version
	@echo ""
	@echo "Pip packages:"
	@$(PIP) list | grep -E "(torch|lightning|torchgeo|hydra)"
	@echo ""
	@echo "CUDA available:"
	@$(PYTHON) -c "import torch; print(torch.cuda.is_available())"

verify-install:  ## Verify installation
	@echo "Verifying installation..."
	@$(PYTHON) -c "import tti_seg; print('✓ tti_seg package imported successfully')"
	@$(PYTHON) -c "import torch; print(f'✓ PyTorch {torch.__version__}')"
	@$(PYTHON) -c "import lightning; print(f'✓ Lightning {lightning.__version__}')"
	@$(PYTHON) -c "import torchgeo; print(f'✓ TorchGeo {torchgeo.__version__}')"
	@$(PYTHON) -c "import hydra; print(f'✓ Hydra {hydra.__version__}')"
	@$(PYTHON) -c "import torch; print(f'✓ CUDA available: {torch.cuda.is_available()}')"
	@echo ""
	@echo "Installation verified!"

# ============================================================================
# Quick Start
# ============================================================================

quickstart: setup install-dev install-hooks setup-dirs  ## Complete setup for new installation
	@echo ""
	@echo "=========================================="
	@echo "TTI-Seg setup complete!"
	@echo "=========================================="
	@echo ""
	@echo "Next steps:"
	@echo "1. Activate environment: conda activate tti-seg"
	@echo "2. Download data: make download-data"
	@echo "3. Download weights: make download-weights"
	@echo "4. Run tests: make test-fast"
	@echo "5. Start training: make train-baseline"
	@echo ""
