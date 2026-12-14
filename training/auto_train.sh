#!/usr/bin/env bash
# PawLife — one-command training pipeline (macOS / Linux)
# ========================================================
# Downloads free datasets, trains MobileNetV2, exports to ONNX,
# and deploys the model so the app uses it immediately on restart.
#
# Requirements: Python 3.9+ on PATH, ~4 GB free disk space, ~30 min training time.
#
# Optional (for condition-class images):
#   export KAGGLE_USERNAME=your_username
#   export KAGGLE_KEY=your_api_key
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$SCRIPT_DIR/.."
TRAIN_VENV="$SCRIPT_DIR/train_venv"

echo ""
echo "========================================================="
echo " PawLife model training pipeline"
echo "========================================================="
echo ""

# --- Step 1: create training virtual environment ---
echo "[1/7] Creating training virtual environment..."
if [ ! -f "$TRAIN_VENV/bin/activate" ]; then
    python3 -m venv "$TRAIN_VENV"
fi
# shellcheck disable=SC1091
source "$TRAIN_VENV/bin/activate"

# --- Step 2: install dependencies ---
echo "[2/7] Installing TensorFlow, scikit-learn, tf2onnx, onnxruntime..."
pip install --quiet tensorflow scikit-learn tf2onnx onnxruntime onnx pillow

# --- Step 3: download datasets ---
echo "[3/7] Downloading datasets..."
python "$SCRIPT_DIR/download_dataset.py"

# --- Step 4: build manifest ---
echo "[4/7] Building manifest CSV..."
python "$SCRIPT_DIR/build_manifest.py" "$SCRIPT_DIR/data/raw_images" \
    --out "$SCRIPT_DIR/data/manifest.csv"

# --- Step 5: split dataset ---
echo "[5/7] Splitting into train / val / test..."
python "$SCRIPT_DIR/prepare_dataset.py" "$SCRIPT_DIR/data/manifest.csv" \
    --min-per-class 100

# --- Step 6: train ---
echo "[6/7] Training MobileNetV2 (this may take 20-60 minutes on CPU)..."
python "$SCRIPT_DIR/train.py" "$SCRIPT_DIR/data/split.csv" --epochs 20

# --- Step 7: export to ONNX and deploy ---
echo "[7/7] Exporting to ONNX and deploying..."
python "$SCRIPT_DIR/export_onnx.py" \
    --model "$ROOT/inference_service/model/model.keras" \
    --meta  "$ROOT/inference_service/model/metadata.json" \
    --out   "$ROOT/models"

echo ""
echo "========================================================="
echo " Done! Restart app.py to load the trained model."
echo " The amber warning banner will disappear once a trained"
echo " model is detected."
echo "========================================================="
echo ""
