Getting Started
===============

Installation
------------

Prerequisites
~~~~~~~~~~~~~

* Python 3.9+
* CUDA 11.8+ (for GPU support)
* 16GB+ GPU memory (recommended)

Basic Installation
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   git clone https://github.com/your-org/TTI-SEG.git
   cd TTI-SEG
   pip install -r requirements.txt

Development Installation
~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   pip install -e ".[dev]"
   pip install -r requirements-dev.txt

Quick Start
-----------

1. Download Data
~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Download PASTIS dataset
   python scripts/download_data.py --dataset pastis

2. Run Backbone Comparison
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Compare all three backbones (5 epochs each)
   python scripts/compare_backbones.py --all

3. Train Full Model
~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Train with best backbone
   python scripts/train.py --config-name experiment/baseline

4. Evaluate
~~~~~~~~~~~

.. code-block:: bash

   # Test on held-out set
   python scripts/test.py --checkpoint outputs/best_model.ckpt

Configuration
-------------

Hydra Configuration System
~~~~~~~~~~~~~~~~~~~~~~~~~~~

TTI-SEG uses Hydra for configuration management. Configs are organized as:

.. code-block:: text

   configs/
   ├── config.yaml              # Base config
   ├── backbone/                # Backbone architectures
   │   ├── prithvi.yaml
   │   ├── satmae.yaml
   │   └── dinov2.yaml
   ├── model/encoder/           # Encoder configs
   ├── experiment/              # Full experiments
   └── data/                    # Dataset configs

Override Configuration
~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   # Override learning rate
   python scripts/train.py learning_rate=1e-4

   # Override multiple params
   python scripts/train.py \
       learning_rate=1e-4 \
       data.batch_size=8 \
       trainer.max_epochs=50

Training Guide
--------------

See :doc:`tutorials/training` for detailed training instructions.

Next Steps
----------

* :doc:`tutorials/index` - Detailed tutorials
* :doc:`api/index` - API reference
* :doc:`experiments/index` - Experiment guides
