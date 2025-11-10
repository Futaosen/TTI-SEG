#!/bin/bash
# Download all pre-trained models from model zoo

set -e

MODEL_ZOO_DIR="model_zoo/checkpoints"
mkdir -p "$MODEL_ZOO_DIR"

# Base URL (update with your actual storage)
BASE_URL="https://your-storage.com/tti-seg/model_zoo"

# Model checksums for verification
declare -A CHECKSUMS
CHECKSUMS["best_model.ckpt"]="abc123..."
CHECKSUMS["prithvi_best.ckpt"]="def456..."
CHECKSUMS["satmae_best.ckpt"]="ghi789..."
CHECKSUMS["dinov2_best.ckpt"]="jkl012..."

download_model() {
    local filename=$1
    local url="${BASE_URL}/${filename}"
    local output="${MODEL_ZOO_DIR}/${filename}"

    echo "Downloading ${filename}..."

    if [ -f "$output" ]; then
        echo "  Already exists, skipping"
        return 0
    fi

    wget -q --show-progress "$url" -O "$output"

    # Verify checksum (if available)
    if [ -n "${CHECKSUMS[$filename]}" ]; then
        echo "  Verifying checksum..."
        echo "${CHECKSUMS[$filename]}  $output" | sha256sum -c -
    fi

    echo "  ✓ Downloaded $filename"
}

main() {
    echo "TTI-SEG Model Zoo Download"
    echo "=========================="
    echo ""

    # Download models
    download_model "best_model.ckpt"
    download_model "prithvi_best.ckpt"
    download_model "satmae_best.ckpt"
    download_model "dinov2_best.ckpt"

    echo ""
    echo "All models downloaded successfully!"
    echo "Location: $MODEL_ZOO_DIR"
}

main
