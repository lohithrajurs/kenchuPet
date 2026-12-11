"""Phase 5: transfer-learning classifier (MobileNetV2) + evaluation report.
Run in a SEPARATE environment:  pip install tensorflow scikit-learn pillow
Usage: python training/train.py training/data/split.csv --epochs 10
Outputs go to inference_service/model/ (model.keras, metadata.json, evaluation.txt).
Note: written for the plan but not run here - no dataset was available. Check the training curves yourself."""
import argparse, csv, json, os
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

SIZE = 224


def load(rows, root, classes):
    paths = [str(root / r["image_path"]) for r in rows]
    y = np.array([classes.index(r["label"]) for r in rows])
    return tf.data.Dataset.from_tensor_slices((paths, y)), y


def decode(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, (SIZE, SIZE)), label


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("split_csv"); ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--out", default="inference_service/model"); a = ap.parse_args()
    root = Path(a.split_csv).parent
    rows = list(csv.DictReader(open(a.split_csv, encoding="utf-8")))
    classes = sorted({r["label"] for r in rows})
    ds = {s: load([r for r in rows if r["split"] == s], root, classes) for s in ("train", "val", "test")}
    prep = lambda d, train: (d.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
                             .shuffle(1000) if train else d.map(decode)).batch(32).prefetch(tf.data.AUTOTUNE)
    train, val, test = prep(ds["train"][0], True), prep(ds["val"][0], False), prep(ds["test"][0], False)

    # Train-only augmentation, mild enough not to change what a lesion looks like.
    aug = tf.keras.Sequential([tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.05),
                               tf.keras.layers.RandomBrightness(0.1)])
    base = tf.keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = tf.keras.Input((SIZE, SIZE, 3))                     # raw 0-255 pixels in, preprocessing lives IN the model
    x = tf.keras.applications.mobilenet_v2.preprocess_input(aug(inp))
    x = tf.keras.layers.GlobalAveragePooling2D()(base(x, training=False))
    out = tf.keras.layers.Dense(len(classes), activation="softmax")(tf.keras.layers.Dropout(0.3)(x))
    model = tf.keras.Model(inp, out)
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    hist = model.fit(train, validation_data=val, epochs=a.epochs, callbacks=[
        tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])

    # Evaluate on the untouched test set only once, after training choices are final.
    probs = model.predict(test); pred = probs.argmax(1); y = ds["test"][1]
    report = classification_report(y, pred, target_names=classes, zero_division=0)
    report += "\nConfusion matrix (rows = true, cols = predicted):\n" + str(confusion_matrix(y, pred))
    report += "\n\nWatch per-class RECALL for warning classes: a false negative is the dangerous error."
    os.makedirs(a.out, exist_ok=True)
    model.save(os.path.join(a.out, "model.keras"))
    json.dump({"class_names": classes, "image_size": SIZE, "preprocessing": "MobileNetV2 preprocess_input inside model; input = raw 0-255 RGB",
               "model_version": "mobilenetv2-" + os.path.basename(a.split_csv), "epochs_run": len(hist.history["loss"]),
               "dataset_manifest": a.split_csv}, open(os.path.join(a.out, "metadata.json"), "w"), indent=1)
    open(os.path.join(a.out, "evaluation.txt"), "w").write(report)
    print(report)


if __name__ == "__main__":
    main()
