"""
Setup script for TTI-Seg package.
For modern installation, use pyproject.toml.
This file is provided for backward compatibility.
"""

from setuptools import setup, find_packages

# Read long description from README
try:
    with open("README.md", "r", encoding="utf-8") as fh:
        long_description = fh.read()
except FileNotFoundError:
    long_description = "Time-to-Impact Segmentation for Agricultural Hazard Detection"

setup(
    name="tti-seg",
    version="0.1.0",
    author="TTI-Seg Team",
    author_email="your-email@example.com",
    description="Time-to-Impact Segmentation for Agricultural Hazard Detection",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/tti-seg",
    packages=find_packages(exclude=["tests", "notebooks", "scripts", "docs"]),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "torchvision>=0.16.0",
        "lightning>=2.1.0",
        "torchmetrics>=1.2.0",
        "torchgeo>=0.5.1",
        "numpy>=1.24.3,<2.0.0",
        "pandas>=2.0.3",
        "xarray>=2023.6.0",
        "zarr>=2.14.2",
        "rasterio>=1.3.8",
        "geopandas>=0.14.0",
        "hydra-core>=1.3.2",
        "omegaconf>=2.3.0",
        "wandb>=0.15.8",
        "opencv-python>=4.8.0",
        "scikit-image>=0.21.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.2",
        "tqdm>=4.65.0",
        "einops>=0.6.1",
        "albumentations>=1.3.1",
        "transformers>=4.33.0",
        "timm>=0.9.7",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.7.0",
            "isort>=5.12.0",
            "flake8>=6.0.0",
            "mypy>=1.4.1",
            "pre-commit>=3.3.3",
            "jupyter>=1.0.0",
        ],
        "docs": [
            "sphinx>=7.1.1",
            "sphinx-rtd-theme>=1.3.0",
        ],
        "graph": [
            "torch-geometric>=2.4.0",
            "torch-scatter>=2.1.2",
            "torch-sparse>=0.6.18",
        ],
    },
    entry_points={
        "console_scripts": [
            "tti-seg-train=tti_seg.cli:train",
            "tti-seg-eval=tti_seg.cli:evaluate",
            "tti-seg-predict=tti_seg.cli:predict",
        ],
    },
    include_package_data=True,
    package_data={
        "tti_seg": ["py.typed"],
    },
)
