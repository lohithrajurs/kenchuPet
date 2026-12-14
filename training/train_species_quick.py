"""Quick 2-class (dog / cat) species classifier.

Uses the Oxford-IIIT Pet Dataset images we already downloaded.
Cat breeds have a capital first letter in the filename; dog breeds are lowercase.

Output: models/species.onnx + models/species_meta.json
Training: ~3 frozen-head epochs, should finish in 5-10 min on CPU.
"""
import argparse, json, os, pathlib, random
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

HERE = pathlib.Path(__file__).parent
DATA_DIR = HERE / "data" / "raw_images" / "normal_appearance"
OUT_DIR = HERE.parent / "models"

# Oxford-IIIT Pet cat breeds (all start with capital letter)
CAT_BREEDS = {
    "Abyssinian", "Bengal", "Birman", "Bombay", "British_Shorthair",
    "Egyptian_Mau", "Maine_Coon", "Persian", "Ragdoll", "Russian_Blue",
    "Siamese", "Sphynx",
}

SIZE   = 224
BATCH  = 32
EPOCHS = 4


def _species_from_name(stem: str) -> str | None:
    """Return 'cat' or 'dog' by looking at the breed prefix in the filename."""
    breed = "_".join(stem.split("_")[:-1])  # e.g. "Abyssinian_1" -> "Abyssinian"
    if not breed:
        return None
    if breed in CAT_BREEDS or breed[0].isupper():
        return "cat"
    return "dog"


def _load_data(data_dir: pathlib.Path):
    rows = []
    for f in sorted(data_dir.glob("*.jpg")):
        sp = _species_from_name(f.stem)
        if sp is None:
            continue
        rows.append((str(f), 0 if sp == "cat" else 1))  # 0=cat, 1=dog
    random.seed(42)
    random.shuffle(rows)
    n_val = max(1, int(len(rows) * 0.15))
    return rows[n_val:], rows[:n_val]


@tf.function
def _decode(path, label):
    raw = tf.io.read_file(path)
    img = tf.image.decode_jpeg(raw, channels=3)
    img = tf.image.resize(img, [SIZE, SIZE])
    return img, label


@tf.function
def _augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.2)
    img = tf.image.random_saturation(img, 0.7, 1.3)
    return img, label


def _make_ds(rows, shuffle):
    paths  = [r[0] for r in rows]
    labels = [r[1] for r in rows]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(_decode, num_parallel_calls=tf.data.AUTOTUNE)
    if shuffle:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.shuffle(1000)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--out",  default=str(OUT_DIR))
    a = ap.parse_args()

    data_dir = pathlib.Path(a.data)
    out_dir  = pathlib.Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not data_dir.exists():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}\n"
            "Run training/download_dataset.py first."
        )

    print("Labelling images by breed prefix …")
    train_rows, val_rows = _load_data(data_dir)
    cats_train = sum(1 for _, l in train_rows if l == 0)
    dogs_train = sum(1 for _, l in train_rows if l == 1)
    print(f"  train: {cats_train} cats, {dogs_train} dogs | val: {len(val_rows)}")

    train_ds = _make_ds(train_rows, shuffle=True)
    val_ds   = _make_ds(val_rows,   shuffle=False)

    # Class weights (dogs are ~2x more common in this dataset)
    y = np.array([r[1] for r in train_rows])
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    class_weight = {0: float(cw[0]), 1: float(cw[1])}
    print(f"  class weights: cat={class_weight[0]:.2f}, dog={class_weight[1]:.2f}")

    # Build model — preprocessing baked in, same pattern as health classifier
    base = tf.keras.applications.MobileNetV2(
        input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inp = tf.keras.Input((SIZE, SIZE, 3), name="image_input")
    x   = tf.keras.applications.mobilenet_v2.preprocess_input(inp)
    x   = base(x, training=False)
    x   = tf.keras.layers.GlobalAveragePooling2D()(x)
    x   = tf.keras.layers.Dropout(0.25)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="species_logit")(x)
    model = tf.keras.Model(inp, out)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    cb = [
        tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=1, min_lr=1e-5),
    ]

    print(f"\nTraining ({EPOCHS} epochs, frozen base) …")
    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
              class_weight=class_weight, callbacks=cb)

    # Export ONNX (preprocessing baked in — runtime passes raw 0-255)
    import tf2onnx, onnx
    input_sig = [tf.TensorSpec([None, SIZE, SIZE, 3], dtype=tf.float32, name="image_input")]
    onnx_model, _ = tf2onnx.convert.from_keras(model, input_signature=input_sig, opset=17)
    onnx_path = out_dir / "species.onnx"
    onnx.save(onnx_model, str(onnx_path))
    print(f"\nSaved: {onnx_path}")

    # Sanity check
    import onnxruntime as rt
    sess = rt.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    dummy = np.random.randint(0, 256, (2, SIZE, SIZE, 3)).astype("float32")
    out_arr = sess.run(None, {"image_input": dummy})[0]
    print(f"Sanity (2 dummy images, sigmoid output): {out_arr.flatten().round(3)}")
    print("  < 0.5 = cat prediction, >= 0.5 = dog prediction")

    meta = {"classes": ["cat", "dog"], "threshold": 0.5,
            "image_size": SIZE, "note": "0=cat, 1=dog sigmoid output"}
    meta_path = out_dir / "species_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved: {meta_path}")
    print("\nDone — restart app.py to enable species validation.")


if __name__ == "__main__":
    main()
