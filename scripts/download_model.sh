#!/usr/bin/env bash
# ==============================================================================
# download_model.sh
# Fetches the official Darknet YOLOv3 config + pretrained COCO weights into
# models/. Run this once before using the pipeline — weights are not
# committed to the repo (237 MB).
# ==============================================================================
set -euo pipefail

MODELS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models"
mkdir -p "$MODELS_DIR"

CFG_URL="https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"
WEIGHTS_URL="https://pjreddie.com/media/files/yolov3.weights"
NAMES_URL="https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"

echo "Downloading YOLOv3 config..."
curl -fSL "$CFG_URL" -o "$MODELS_DIR/yolov3.cfg"

echo "Downloading COCO class names (reference copy; project uses config/coco.names)..."
curl -fSL "$NAMES_URL" -o "$MODELS_DIR/coco.names.upstream"

echo "Downloading YOLOv3 pretrained weights (~237 MB, this may take a while)..."
curl -fSL "$WEIGHTS_URL" -o "$MODELS_DIR/yolov3.weights"

echo "Done. Model files are in $MODELS_DIR"
echo "  - yolov3.cfg"
echo "  - yolov3.weights"
