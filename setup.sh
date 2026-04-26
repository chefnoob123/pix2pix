#!/bin/bash
# ═══════════════════════════════════════════════════════════
#  setup.sh – One-shot project setup script
#  Run this before docker compose to prepare directories
#  and optionally download the dataset via Kaggle CLI.
# ═══════════════════════════════════════════════════════════

set -e

echo "╔═══════════════════════════════════════════╗"
echo "║  Pix2Pix cGAN – Setup Script              ║"
echo "╚═══════════════════════════════════════════╝"

# Create output directories
mkdir -p data/maps/train data/maps/val data/maps/test
mkdir -p outputs/checkpoints outputs/samples

echo "[✓] Directories created."

# Check for Kaggle CLI
if command -v kaggle &> /dev/null; then
    echo "[?] Kaggle CLI found. Download dataset? (y/n)"
    read -r DOWNLOAD
    if [ "$DOWNLOAD" = "y" ]; then
        echo "[→] Downloading pix2pix-maps dataset..."
        kaggle datasets download -d alincijov/pix2pix-maps -p ./data/
        echo "[→] Extracting..."
        unzip -q ./data/pix2pix-maps.zip -d ./data/maps/
        rm ./data/pix2pix-maps.zip
        echo "[✓] Dataset downloaded and extracted."
    fi
else
    echo "[!] Kaggle CLI not found."
    echo "    To download the dataset manually:"
    echo "    1. Visit: https://www.kaggle.com/datasets/alincijov/pix2pix-maps"
    echo "    2. Download and extract to: ./data/maps/"
    echo "    Expected structure:"
    echo "       ./data/maps/train/*.jpg"
    echo "       ./data/maps/val/*.jpg"
fi

echo ""
echo "╔═══════════════════════════════════════════╗"
echo "║  Next steps:                              ║"
echo "║                                           ║"
echo "║  1. Train:                                ║"
echo "║     docker compose run --rm trainer       ║"
echo "║                                           ║"
echo "║  2. Launch demo:                          ║"
echo "║     docker compose up web                 ║"
echo "║     → http://localhost:5000               ║"
echo "║                                           ║"
echo "║  3. Evaluate:                             ║"
echo "║     docker compose run --rm evaluate      ║"
echo "╚═══════════════════════════════════════════╝"
