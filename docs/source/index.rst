TTI-SEG Documentation
=====================

Welcome to TTI-SEG: Temporal Transformer Integration for Satellite Earth Observation Segmentation

.. toctree::
   :maxdepth: 2
   :caption: Contents:

   getting_started
   api/index
   tutorials/index
   experiments/index
   contributing

Overview
--------

TTI-SEG is a state-of-the-art deep learning framework for multi-temporal satellite image segmentation, featuring:

* **Pretrained Vision Transformers**: Prithvi-EO, SatMAE, DINOv2
* **Temporal Fusion**: Transformer, LSTM, and pooling strategies
* **Multi-Task Learning**: Joint segmentation and hazard detection
* **Advanced Features**: SAR fusion, GNN propagation, uncertainty quantification

Quick Start
-----------

.. code-block:: bash

   # Install dependencies
   pip install -r requirements.txt

   # Run backbone comparison
   python scripts/compare_backbones.py --all

   # Train full model
   python scripts/train.py --config-name experiment/baseline

Features
--------

Pretrained Backbones
~~~~~~~~~~~~~~~~~~~~

* **Prithvi-EO**: NASA/IBM's foundation model (100M params, satellite-pretrained)
* **SatMAE**: Masked autoencoder for Sentinel-2 (300M params, perfect band match)
* **DINOv2**: Meta's self-supervised ViT (300M params, strong general features)

Temporal Modeling
~~~~~~~~~~~~~~~~~

* **Transformer Fusion**: Self-attention across time steps
* **LSTM Fusion**: Recurrent processing of temporal sequences
* **Pooling Fusion**: Simple aggregation strategies

Advanced Components
~~~~~~~~~~~~~~~~~~~

* **Multi-Sensor Fusion**: SAR + Optical data integration
* **Parcel-Level GNN**: Graph neural networks for field-aware predictions
* **Uncertainty Quantification**: Monte Carlo dropout and deep ensembles

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
