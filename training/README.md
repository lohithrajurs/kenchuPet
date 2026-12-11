# Training the PawLife image health-screening model

> **Goal:** replace the random-weight smoke-test model in `models/pet_health.onnx`
> with a real MobileNetV2 classifier trained on labelled dog/cat images.
> The app reads the ONNX file at startup — no restart needed after a hot-swap.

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

## Step 1 – Download public datasets

You need **at least 100 reviewed images per class** (more is better).
Good starting points (check each licence before use):

| Dataset | Source | Suggested classes |
|---------|--------|------------------|
| Dog Skin Disease | Kaggle: `nafisur5/dog-skin-disease-dataset` | `skin_irritation`, `wound_lesion`, `normal_appearance` |
| DermNet / ISIC (pet subset) | [dermnetnz.org](https://dermnetnz.org) + community mirrors | `skin_irritation`, `wound_lesion` |
| Oxford-IIIT Pet Dataset | [robots.ox.ac.uk/~vgg/data/pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) | `normal_appearance` (use whole-body shots) |
| PetFinder / Flickr CC | Search Flickr with CC licence | eye/ear close-ups |

Download each dataset, verify the licence allows training, and place images under a folder of your choice.

---

## Step 2 – Build the manifest

Create or edit `training/data/manifest.csv` with one row per image.

Required columns: `image_path, species, label, source, license, review_status`

Optional column: `animal_id` (put the same value for multiple photos of the same animal to prevent data leakage between splits).

```
image_path,species,label,source,license,review_status,animal_id
data/dog_skin/img001.jpg,dog,skin_irritation,Kaggle nafisur5,CC-BY-4.0,reviewed,dog_42
data/dog_skin/img002.jpg,dog,normal_appearance,Oxford-IIIT Pet,CC-BY-4.0,reviewed,dog_43
...
```

`review_status` must be `reviewed` for the image to be included.

Use the helper to auto-build a manifest from a directory tree where each sub-folder is the class name:

```bash
python training/build_manifest.py training/data/raw_images --species dog --out training/data/manifest.csv
```

(`build_manifest.py` is not included; create it or fill the CSV manually.)

---

## Step 3 – Split the dataset

```bash
# In a separate venv with TensorFlow + scikit-learn
pip install tensorflow scikit-learn pillow

python training/prepare_dataset.py training/data/manifest.csv --min-per-class 100
# Output: training/data/split.csv
```

Check the printed class x split table. No class should have zero images in `val` or `test`.

---

## Step 4 – Train

```bash
python training/train.py training/data/split.csv --epochs 20
# Outputs: inference_service/model/model.keras
#          inference_service/model/metadata.json
#          inference_service/model/evaluation.txt
```

Review `evaluation.txt`. Focus on **per-class recall** — a false negative (missed lesion) is more dangerous than a false positive. Tune `IMAGE_MIN_SCORE` on the validation set, not the test set.

---

## Step 5 – Export to ONNX (for in-process offline inference)

```bash
pip install tf2onnx onnxruntime onnx

python training/export_onnx.py \
    --model inference_service/model/model.keras \
    --meta  inference_service/model/metadata.json
# Outputs: models/pet_health.onnx
#          models/metadata.json
```

The script runs a sanity check and prints class probabilities on a dummy input.

---

## Step 6 – Replace the smoke-test model

Copy the two output files into `pawlife/models/` (next to `app.py`):

```
pawlife/
  models/
    pet_health.onnx   ← your trained model
    metadata.json     ← class names, image size, version string
```

Restart (or hot-reload) `app.py` — `services/local_model.py` lazy-loads the model on first request.

Run the tests to confirm everything still passes:

```bash
python -m pytest tests -q
```

---

## Tuning tips

- Use **class weights** in `train.py` (`class_weight` parameter) if classes are imbalanced.
- Watch validation accuracy, not training accuracy. Early stopping is already in `train.py`.
- If a class has poor recall, collect more data or merge it with an adjacent class.
- Do not lower `IMAGE_MIN_SCORE` below 0.5; the abstention threshold exists to avoid overconfident wrong answers.
- After replacing the model, update `model_version` in `metadata.json` so history records which model produced each result.

---

## Safety reminder

This tool produces a **screening result only**, not a veterinary diagnosis. Every result page includes the disclaimer and a link to book a vet consultation. The emergency-sign checkbox override and safety rules in `ai/safety.py` run before any model output is shown.
