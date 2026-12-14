"""Phase 5: transfer-learning classifier (MobileNetV2) + evaluation report.

Training happens in two phases:
  Phase 1 — frozen base (feature extraction): fast, 10–20 epochs, learns the new head.
  Phase 2 — fine-tuning: unfreeze the top 30 MobileNetV2 layers, train at a low LR.

Run in a SEPARATE environment:
    pip install tensorflow scikit-learn pillow

Usage:
    python training/train.py training/data/split.csv --epochs 20 --finetune-epochs 10

Outputs go to inference_service/model/
    model.keras        – best-val-loss checkpoint
    metadata.json
    evaluation.txt     – per-class precision / recall / F1 on the held-out test set
"""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

SIZE = 224
BATCH = 32


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_rows(split_csv):
    with open(split_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows


def _make_dataset(rows, root, classes, shuffle):
    paths = [str(root / r["image_path"]) for r in rows]
    labels = np.array([classes.index(r["label"]) for r in rows], dtype="int32")
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(len(paths), reshuffle_each_iteration=True)
    return ds, labels


def _decode(path, label):
    img = tf.io.decode_image(
        tf.io.read_file(path), channels=3, expand_animations=False
    )
    img = tf.cast(img, tf.float32)
    img = tf.image.resize(img, (SIZE, SIZE))
    return img, label


def _augment(img, label):
    """Mild augmentation that preserves lesion appearance."""
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.85, 1.15)
    img = tf.image.random_saturation(img, 0.85, 1.15)
    # Random rotation up to ~8 degrees via crop-and-resize.
    img = _random_rotate(img, max_angle=0.14)
    # Random zoom: crop a random region between 90-100% of the image.
    img = _random_zoom(img, zoom_range=0.10)
    return img, label


def _random_rotate(img, max_angle=0.14):
    """Rotate by a random angle in [-max_angle, max_angle] radians."""
    import tensorflow as tf
    angle = tf.random.uniform([], -max_angle, max_angle)
    img = tf.cast(img, tf.float32)
    cos_a = tf.math.cos(angle)
    sin_a = tf.math.sin(angle)
    h, w = SIZE, SIZE
    cx, cy = w / 2.0, h / 2.0
    transform = [cos_a, -sin_a, cx - cx * cos_a + cy * sin_a,
                 sin_a,  cos_a, cy - cx * sin_a - cy * cos_a,
                 0.0, 0.0]
    transform = tf.cast([transform], tf.float32)
    img = tf.raw_ops.ImageProjectiveTransformV3(
        images=img[None],
        transforms=transform,
        output_shape=[h, w],
        interpolation="BILINEAR",
        fill_mode="REFLECT"
    )[0]
    return img


def _random_zoom(img, zoom_range=0.10):
    scale = tf.random.uniform([], 1.0 - zoom_range, 1.0)
    new_h = tf.cast(SIZE * scale, tf.int32)
    new_w = tf.cast(SIZE * scale, tf.int32)
    img = tf.image.random_crop(img, [new_h, new_w, 3])
    img = tf.image.resize(img, [SIZE, SIZE])
    return img


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

def _build_model(num_classes):
    """MobileNetV2 feature extractor + classification head.

    Raw 0-255 RGB pixels in; preprocessing (scale to [-1,1]) is baked in so
    the ONNX export does not need a separate step.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False  # Phase 1: frozen

    inp = tf.keras.Input((SIZE, SIZE, 3), name="image_input")
    # Preprocessing inside the model so the ONNX graph is self-contained.
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inp)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out), base


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_csv", help="Path to training/data/split.csv")
    ap.add_argument("--epochs", type=int, default=20,
                    help="Epochs for Phase 1 (frozen base). Default 20.")
    ap.add_argument("--finetune-epochs", type=int, default=10,
                    help="Epochs for Phase 2 (fine-tuning). Default 10. Set 0 to skip.")
    ap.add_argument("--out", default="inference_service/model",
                    help="Output directory for model artifacts.")
    a = ap.parse_args()

    root = Path(a.split_csv).parent
    rows = _load_rows(a.split_csv)
    classes = sorted({r["label"] for r in rows})
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")

    splits = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    for s, s_rows in splits.items():
        print(f"  {s}: {len(s_rows)} images")

    # --- datasets ---
    train_ds, y_train = _make_dataset(splits["train"], root, classes, shuffle=True)
    val_ds,   y_val   = _make_dataset(splits["val"],   root, classes, shuffle=False)
    test_ds,  y_test  = _make_dataset(splits["test"],  root, classes, shuffle=False)

    train_ds = (train_ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
                        .map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
                        .batch(BATCH).prefetch(tf.data.AUTOTUNE))
    val_ds  = (val_ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
                     .batch(BATCH).prefetch(tf.data.AUTOTUNE))
    test_ds = (test_ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
                      .batch(BATCH).prefetch(tf.data.AUTOTUNE))

    # --- class weights (handle imbalanced data) ---
    cw_array = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {i: float(w) for i, w in enumerate(cw_array)}
    print(f"Class weights: { {classes[i]: round(w, 3) for i, w in class_weight.items()} }")

    # --- model ---
    model, base = _build_model(num_classes)
    os.makedirs(a.out, exist_ok=True)
    best_ckpt = os.path.join(a.out, "model.keras")

    # ---- Phase 1: train head with frozen base --------------------------------
    print(f"\n--- Phase 1: frozen base ({a.epochs} epochs) ---")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks_p1 = [
        tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True,
                                         monitor="val_loss"),
        tf.keras.callbacks.ModelCheckpoint(best_ckpt, save_best_only=True,
                                           monitor="val_loss"),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                             patience=2, min_lr=1e-6),
    ]
    model.fit(
        train_ds, validation_data=val_ds,
        epochs=a.epochs, callbacks=callbacks_p1,
        class_weight=class_weight,
    )

    # ---- Phase 2: fine-tune top 30 MobileNetV2 layers ------------------------
    if a.finetune_epochs > 0:
        print(f"\n--- Phase 2: fine-tuning top 30 layers ({a.finetune_epochs} epochs) ---")
        base.trainable = True
        # Freeze all but the top 30 layers of MobileNetV2.
        for layer in base.layers[:-30]:
            layer.trainable = False
        trainable_count = sum(1 for l in base.layers if l.trainable)
        print(f"  Trainable MobileNetV2 layers: {trainable_count} / {len(base.layers)}")

        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-5),  # much lower LR for fine-tuning
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        callbacks_p2 = [
            tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True,
                                             monitor="val_loss"),
            tf.keras.callbacks.ModelCheckpoint(best_ckpt, save_best_only=True,
                                               monitor="val_loss"),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                 patience=2, min_lr=1e-7),
        ]
        model.fit(
            train_ds, validation_data=val_ds,
            epochs=a.finetune_epochs, callbacks=callbacks_p2,
            class_weight=class_weight,
        )

    # ---- Reload best checkpoint and evaluate on test set ---------------------
    print("\n--- Evaluating best model on test set ---")
    model = tf.keras.models.load_model(best_ckpt)
    probs = model.predict(test_ds)
    pred = probs.argmax(axis=1)

    report = classification_report(y_test, pred, target_names=classes, zero_division=0)
    report += "\n\nConfusion matrix (rows = true, cols = predicted):\n"
    report += str(confusion_matrix(y_test, pred))
    report += (
        "\n\n--- Per-class RECALL focus ---\n"
        "A false negative (missed lesion) is more dangerous than a false positive.\n"
        "Prioritise recall for skin_irritation, wound_lesion, eye_abnormality, ear_abnormality.\n"
        "If recall for any condition class is below 0.70, collect more images for that class."
    )
    print(report)

    # ---- Save metadata -------------------------------------------------------
    meta = {
        "class_names": classes,
        "image_size": SIZE,
        "preprocessing": "MobileNetV2 preprocess_input inside model; input = raw 0-255 RGB float32",
        "model_version": f"mobilenetv2-pawlife-v1",
        "training_script": "training/train.py",
        "dataset_manifest": str(a.split_csv),
        "epochs_phase1": a.epochs,
        "epochs_phase2": a.finetune_epochs,
        "num_classes": num_classes,
        "note": "Trained MobileNetV2 classifier. Use training/export_onnx.py to convert to ONNX.",
    }
    meta_path = os.path.join(a.out, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)

    eval_path = os.path.join(a.out, "evaluation.txt")
    with open(eval_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nSaved: {best_ckpt}")
    print(f"Saved: {meta_path}")
    print(f"Saved: {eval_path}")
    print(
        "\nNext step:\n"
        "  python training/export_onnx.py\n"
        "Then restart app.py."
    )


if __name__ == "__main__":
    main()
