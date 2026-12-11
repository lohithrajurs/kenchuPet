"""Phase 6: separate image-inference service. Run in its own environment:
  pip install flask pillow numpy tensorflow
  INFERENCE_KEY=secret flask --app inference_service.app run --port 8001
PawLife's IMAGE_INFERENCE_URL should be  https://<host>/predict  (use HTTPS in production).
Contract: POST multipart image + species  ->  {"status","scores":{class:prob},"model_version"}
Not run here (needs your trained model/ folder and TensorFlow)."""
import hmac, io, json, os
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image, ImageOps

HERE = os.path.dirname(__file__)
KEY = os.environ.get("INFERENCE_KEY", "")
MAX_BYTES = 8 * 1024 * 1024
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 1024
Image.MAX_IMAGE_PIXELS = 25_000_000
_model = _meta = None


def model():
    global _model, _meta
    if _model is None:
        import tensorflow as tf
        d = os.path.join(HERE, "model")
        _model = tf.keras.models.load_model(os.path.join(d, "model.keras"))
        _meta = json.load(open(os.path.join(d, "metadata.json")))
    return _model, _meta


@app.post("/predict")
def predict():
    if not KEY or not hmac.compare_digest(request.headers.get("Authorization", ""), f"Bearer {KEY}"):
        return jsonify(error="unauthorised"), 401
    f = request.files.get("image")
    if not f or request.form.get("species") not in ("dog", "cat"):
        return jsonify(error="image and species (dog|cat) required"), 400
    data = f.read(MAX_BYTES + 1)
    try:
        if len(data) > MAX_BYTES:
            raise ValueError("too large")
        Image.open(io.BytesIO(data)).verify()                       # actually decode, not just trust the header
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    except Exception:
        return jsonify(error="unreadable image"), 400
    m, meta = model()
    size = meta["image_size"]
    x = np.asarray(img.resize((size, size)), dtype="float32")[None]
    probs = m.predict(x, verbose=0)[0]
    return jsonify(status="completed", model_version=meta["model_version"],
                   scores={c: float(p) for c, p in zip(meta["class_names"], probs)})   # images are never stored or logged
