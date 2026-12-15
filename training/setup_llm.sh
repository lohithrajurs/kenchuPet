#!/usr/bin/env bash
# =============================================================
#  PawLife - Set up and download the local pet-care LLM
#  (google/flan-t5-small, 300 MB, runs fully on CPU)
# =============================================================
#  Usage (from the pawlife/ directory):
#    bash training/setup_llm.sh
#
#  After it finishes, optionally fine-tune:
#    python training/finetune_local_llm.py
#
#  Then restart:
#    python app.py
# =============================================================
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PYTHON="python3"
if [ -f "$ROOT/venv/bin/python" ]; then
    PYTHON="$ROOT/venv/bin/python"
    echo "Using venv Python: $PYTHON"
fi

echo
echo "============================================"
echo " PawLife Local LLM Setup"
echo "============================================"
echo

echo "[1/4] Installing CPU-only PyTorch..."
$PYTHON -m pip install torch --index-url https://download.pytorch.org/whl/cpu -q
echo "      Done."

echo
echo "[2/4] Installing Transformers, SentencePiece, Accelerate..."
$PYTHON -m pip install transformers sentencepiece accelerate -q
echo "      Done."

echo
echo "[3/4] Downloading google/flan-t5-small (~300 MB)..."
$PYTHON - <<'PYEOF'
import os, sys
from pathlib import Path
from transformers import T5ForConditionalGeneration, T5Tokenizer

script_dir = Path(os.path.abspath(__file__)).parent if '__file__' in dir() else Path.cwd()
out = Path(os.environ.get("ROOT", ".")) / "models" / "pet_llm"
out.mkdir(parents=True, exist_ok=True)

print("Downloading tokenizer...")
tok = T5Tokenizer.from_pretrained("google/flan-t5-small")
tok.save_pretrained(str(out))

print("Downloading model weights...")
model = T5ForConditionalGeneration.from_pretrained("google/flan-t5-small")
model.save_pretrained(str(out))

print(f"Saved to: {out.resolve()}")
PYEOF

echo
echo "[4/4] Generating training dataset..."
cd "$ROOT"
$PYTHON training/generate_pet_qa.py || echo "WARNING: Dataset generation had an issue - base model is still usable."

echo
echo "============================================"
echo " Setup complete!"
echo "============================================"
echo
echo " Base model: models/pet_llm/"
echo
echo " Optional fine-tuning (60-90 min on CPU):"
echo "   python training/finetune_local_llm.py"
echo " Then restart: python app.py"
echo
