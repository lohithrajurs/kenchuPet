"""Phase 5b: export a trained Keras model (model.keras) to ONNX for in-process CPU inference.

Usage (run after training/train.py):
  pip install tf2onnx tensorflow onnxruntime
  python training/export_onnx.py --model inference_service/model/model.keras \
         --meta inference_service/model/metadata.json

The ONNX graph bakes in MobileNetV2 preprocessing (scale to [-1, 1]) so the runtime
(services/local_model.py) only needs to pass raw 0-255 uint8 -> float32 pixels.

Output: models/pet_health.onnx  and  models/metadata.json (copy of metadata with onnx flag).
"""
import argparse, json, os, shutil
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "..", "models")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "..", "inference_service", "model", "model.keras"))
    ap.add_argument("--meta", default=os.path.join(HERE, "..", "inference_service", "model", "metadata.json"))
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()

    if not os.path.isfile(a.model):
        raise FileNotFoundError(f"Model not found: {a.model}\nRun training/train.py first.")
    if not os.path.isfile(a.meta):
        raise FileNotFoundError(f"Metadata not found: {a.meta}")

    import tensorflow as tf
    import tf2onnx
    import onnx

    print("Loading Keras model...")
    keras_model = tf.keras.models.load_model(a.model)
    meta = json.load(open(a.meta, encoding="utf-8"))
    size = meta["image_size"]

    # The Keras model already bakes in MobileNetV2 preprocess_input (scales 0-255 → [-1,1])
    # via the layer added in train.py.  Do NOT add another Rescaling wrapper here — that
    # would double-preprocess the input and cause all predictions to be wrong.
    export_model = keras_model

    input_signature = [tf.TensorSpec(shape=[None, size, size, 3], dtype=tf.float32, name="image_input")]
    onnx_model, _ = tf2onnx.convert.from_keras(export_model, input_signature=input_signature, opset=17)

    os.makedirs(a.out, exist_ok=True)
    onnx_path = os.path.join(a.out, "pet_health.onnx")
    onnx.save(onnx_model, onnx_path)
    print(f"Saved: {onnx_path}")

    # Quick round-trip sanity check.
    import onnxruntime as rt
    sess = rt.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    # Use 0-255 range to match the expected input of the ONNX graph (preprocessing is baked in).
    dummy = np.random.randint(0, 256, (1, size, size, 3)).astype("float32")
    result = sess.run(None, {"image_input": dummy})[0]
    classes = meta["class_names"]
    print(f"Sanity check – dummy probs: {dict(zip(classes, result[0].round(3)))}")
    assert result.shape == (1, len(classes)), "unexpected output shape"
    print("Round-trip check passed.")

    # Write metadata with onnx flag for services/local_model.py.
    meta["onnx_exported"] = True
    meta_out = os.path.join(a.out, "metadata.json")
    json.dump(meta, open(meta_out, "w", encoding="utf-8"), indent=1)
    print(f"Saved: {meta_out}")
    print(f"\nDone. Place {onnx_path} and {meta_out} in models/ relative to pawlife/app.py.")
    print("Run  python app.py  – the app will automatically load the ONNX model.")


if __name__ == "__main__":
    main()
