# Training the PawLife image health-screening model

> **Goal:** replace the random-weight smoke-test model in `models/pet_health.onnx`
> with a real MobileNetV2 classifier trained on labelled dog/cat images.
> The app reads the ONNX file at startup — no restart needed after a hot-swap.
> Once a trained model is deployed, the amber **"Demo model active"** warning
> banner in the UI disappears automatically.

---

## Quick Start (one command)

The easiest way to train and deploy a real model:

**Windows:**
```
training\auto_train.bat
```

**macOS / Linux:**
```bash
bash training/auto_train.sh
```

This one-command script:
1. Creates a training virtual environment
2. Installs TensorFlow, scikit-learn, tf2onnx, onnxruntime
3. Downloads the **Oxford-IIIT Pet Dataset** (free, ~800 MB, no login) for `normal_appearance` images
4. Optionally downloads Kaggle Dog Skin Disease dataset (needs Kaggle API key) for condition classes
5. Builds the manifest CSV
6. Splits into train / val / test
7. Trains MobileNetV2 (Phase 1: frozen base + Phase 2: fine-tuning)
8. Exports to ONNX
9. Deploys to `models/`

After running: restart `app.py`. The app detects the new model version and removes the demo warning.

---

## For condition-class images (optional but recommended)

The Oxford-IIIT Pet Dataset only provides `normal_appearance` images.
To train for `skin_irritation`, `wound_lesion`, `eye_abnormality`, `ear_abnormality`:

1. Create a **Kaggle account** at https://www.kaggle.com
2. Go to Account → Settings → API → Create New Token → download `kaggle.json`
3. Place `kaggle.json` at `~/.kaggle/kaggle.json` (Linux/Mac) or `C:\Users\<You>\.kaggle\kaggle.json` (Windows)
4. Set environment variables:
   ```
   set KAGGLE_USERNAME=your_username    # Windows
   set KAGGLE_KEY=your_api_key
   ```
5. Re-run the Quick Start script — it will auto-download the dog skin disease dataset

Alternatively, place your own images under:
```
training/data/raw_images/
    normal_appearance/      ← healthy pet photos
    skin_irritation/        ← rashes, allergies, mange
    wound_lesion/           ← cuts, lumps, sores
    eye_abnormality/        ← eye close-ups with discharge, redness
    ear_abnormality/        ← ear close-ups with discharge, odour signs
```
Then run `auto_train.bat` / `auto_train.sh`.

---

## Classes

Defined in `ai/image_classes.json`.  Current five classes:

| ID | Label |
|----|-------|
| `normal_appearance` | Normal-looking area |
| `skin_irritation` | Visible skin irritation or rash-like appearance |
| `wound_lesion` | Visible wound or lesion-like appearance |
| `eye_abnormality` | Possible eye-area abnormality |
| `ear_abnormality` | Possible ear-area abnormality |

Add or remove classes before training, then update `ai/image_classes.json` to match.

---

## Step-by-step (manual)

### Step 1 – Download datasets

```bash
python training/download_dataset.py
```

Automatically downloads Oxford-IIIT Pet Dataset.
Set `KAGGLE_USERNAME` + `KAGGLE_KEY` for condition-class images (see above).

### Step 2 – Build the manifest

```bash
python training/build_manifest.py training/data/raw_images \
    --species dog --out training/data/manifest.csv
```

Auto-generates a manifest CSV from your folder tree where each sub-folder is a class name.

### Step 3 – Split the dataset

```bash
python training/prepare_dataset.py training/data/manifest.csv --min-per-class 100
# Output: training/data/split.csv
```

Check the printed class x split table. No class should have zero images in `val` or `test`.

### Step 4 – Train

```bash
python training/train.py training/data/split.csv --epochs 20 --finetune-epochs 10
```

Training runs in two phases:
- **Phase 1 (frozen base):** Fast, trains only the classification head
- **Phase 2 (fine-tuning):** Unfreezes the top 30 MobileNetV2 layers, trains at a low LR

Outputs go to `inference_service/model/`:
- `model.keras` – best-val-loss checkpoint (via ModelCheckpoint)
- `metadata.json`
- `evaluation.txt` – per-class precision / recall / F1

Review `evaluation.txt`. Focus on **per-class recall** — a false negative (missed lesion) is more dangerous than a false positive.

### Step 5 – Export to ONNX

```bash
pip install tf2onnx onnxruntime onnx

python training/export_onnx.py \
    --model inference_service/model/model.keras \
    --meta  inference_service/model/metadata.json
# Outputs: models/pet_health.onnx
#          models/metadata.json
```

### Step 6 – Deploy

Restart (or hot-reload) `app.py` — `services/local_model.py` lazy-loads the model on first request.
The amber **"Demo model active"** banner in the UI disappears automatically.

Run the tests to confirm everything still passes:

```bash
python -m pytest tests -q
```

---

## Tuning tips

- Use **class weights** in `train.py` (`class_weight` parameter) — already included, computed automatically from the training split.
- Watch validation accuracy, not training accuracy. Early stopping and ModelCheckpoint are already in `train.py`.
- If a class has poor recall (< 0.70), collect more images for that class or merge it with an adjacent class.
- Do not lower `IMAGE_MIN_SCORE` below 0.5; the abstention threshold exists to avoid overconfident wrong answers.
- After replacing the model, the `model_version` in `metadata.json` will read `mobilenetv2-pawlife-v1`, which the app detects to remove the demo warning.

---

## Safety reminder

This tool produces a **screening result only**, not a veterinary diagnosis. Every result page includes the disclaimer and a link to book a vet consultation. The emergency-sign checkbox override and safety rules in `ai/safety.py` run before any model output is shown.
