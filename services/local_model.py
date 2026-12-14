"""Lazy-loading ONNX inference service (CPU, in-process, no network).

Expected layout:
  models/
    pet_health.onnx      – trained MobileNetV2 classifier (see training/export_onnx.py)
    metadata.json        – {"class_names":[...], "image_size":224, "model_version":"..."}
    species.onnx         – optional dog/cat binary classifier (see training/train_species_quick.py)
    species_meta.json    – {"classes":["cat","dog"], "threshold":0.5, "image_size":224}

If those files are missing the module reports MODEL_AVAILABLE=False and the caller falls back
to the remote inference service (IMAGE_INFERENCE_URL) or quality-check-only mode.

Input contract:
  - PIL Image (RGB, any size) is resized and normalised inside predict().
  - Returns {"scores": {class: probability}, "model_version": str}

Preprocessing mirrors MobileNetV2 preprocess_input (scales [-1, 1]) so it matches the
training/export_onnx.py script which bakes that step into the ONNX graph.
"""
import io, json, logging, os
import numpy as np
from PIL import Image

log = logging.getLogger("pawlife.local_model")

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR = os.path.join(_HERE, "..", "models")
_ONNX_PATH = os.path.join(_MODEL_DIR, "pet_health.onnx")
_META_PATH = os.path.join(_MODEL_DIR, "metadata.json")
_SP_ONNX   = os.path.join(_MODEL_DIR, "species.onnx")
_SP_META   = os.path.join(_MODEL_DIR, "species_meta.json")

# Populated on first call to predict() / detect_species()
_session    = None
_meta       = None
_sp_session = None
_sp_meta    = None


def model_available():
    """Return True only when the ONNX model and metadata files exist on disk."""
    return os.path.isfile(_ONNX_PATH) and os.path.isfile(_META_PATH)


def is_demo_model():
    """Return True if the loaded model is the random-weight smoke-test, not a trained model.

    Checks the model_version field in metadata.json.  Any version starting with
    'smoke-test' is treated as the placeholder model that was shipped with the app
    before real training data was collected.
    """
    if not model_available():
        return False
    try:
        with open(_META_PATH, encoding="utf-8") as f:
            meta = json.load(f)
        return meta.get("model_version", "").startswith("smoke-test")
    except Exception:
        return False


def _load():
    global _session, _meta
    if _session is not None:
        return
    import onnxruntime as rt
    log.info("Loading ONNX model from %s", _ONNX_PATH)
    opts = rt.SessionOptions()
    opts.log_severity_level = 3  # suppress verbose ORT output
    # Limit to 2 intra-op threads; image screening is not throughput-critical.
    opts.intra_op_num_threads = 2
    _session = rt.InferenceSession(_ONNX_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
    with open(_META_PATH, encoding="utf-8") as f:
        _meta = json.load(f)
    log.info("Model loaded: %s, classes: %s", _meta.get("model_version"), _meta.get("class_names"))


def species_model_available() -> bool:
    """Return True when the optional dog/cat species classifier exists on disk."""
    return os.path.isfile(_SP_ONNX) and os.path.isfile(_SP_META)


def _load_species():
    global _sp_session, _sp_meta
    if _sp_session is not None:
        return
    import onnxruntime as rt
    opts = rt.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = 2
    _sp_session = rt.InferenceSession(_SP_ONNX, sess_options=opts, providers=["CPUExecutionProvider"])
    with open(_SP_META, encoding="utf-8") as f:
        _sp_meta = json.load(f)
    log.info("Species model loaded")


def detect_species(pil_image: Image.Image) -> dict | None:
    """Predict whether the image shows a dog or cat.

    Returns {"species": "dog"|"cat", "confidence": float} or None if the
    species model is not installed.  Confidence below 0.60 is considered
    uncertain and both keys are still returned.
    """
    if not species_model_available():
        return None
    try:
        _load_species()
        size = _sp_meta.get("image_size", 224)
        img = pil_image.resize((size, size), Image.BILINEAR)
        x = np.array(img, dtype="float32")[np.newaxis]        # raw 0-255
        name = _sp_session.get_inputs()[0].name
        sigmoid = float(_sp_session.run(None, {name: x})[0][0][0])  # 0=cat 1=dog
        species  = "dog" if sigmoid >= _sp_meta.get("threshold", 0.5) else "cat"
        conf = sigmoid if species == "dog" else 1.0 - sigmoid
        return {"species": species, "confidence": round(conf, 3)}
    except Exception as exc:
        log.warning("Species detection failed: %s", exc)
        return None


def predict(pil_image: Image.Image) -> dict:
    """
    Args:
        pil_image: PIL Image (RGB).  Caller is responsible for pre-validating the file.
    Returns:
        {"scores": {class_name: float}, "model_version": str}
    """
    _load()
    size = _meta["image_size"]
    img = pil_image.resize((size, size), Image.BILINEAR)
    # Pass raw 0-255 float32: the ONNX graph bakes in MobileNetV2 preprocessing
    # (Rescaling scale=1/127.5, offset=-1) via export_onnx.py, so do NOT scale here.
    x = np.array(img, dtype="float32")          # (H, W, 3), range [0, 255]
    x = x[np.newaxis]                           # (1, H, W, 3)
    input_name = _session.get_inputs()[0].name
    probs = _session.run(None, {input_name: x})[0][0]  # (num_classes,)
    classes = _meta["class_names"]
    scores = {c: float(p) for c, p in zip(classes, probs)}
    return {"scores": scores, "model_version": str(_meta.get("model_version", "local"))}
