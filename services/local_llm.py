"""Local Flan-T5 LLM inference for pet-care chat.

Uses google/flan-t5-small (77 M parameters, ~300 MB) for open-ended pet-care
question answering. The model is prompted with RAG context from the knowledge
base so answers are grounded, yet it can still handle questions not covered by
the KB.

Two modes
---------
RAG mode   – KB context provided → model answers from that context (high accuracy)
Open mode  – No KB context        → model answers from general knowledge (wider coverage)

Dependencies (install once via training/setup_llm.bat or setup_llm.sh):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers sentencepiece

If installing to the Windows Store Python fails due to MAX_PATH, the setup
script creates a lightweight venv at C:\\plvenv\\ and installs there.
This module automatically adds C:\\plvenv\\Lib\\site-packages to sys.path
so the Flask app does not need to be restarted in that venv.

Model location
--------------
Loads from models/pet_llm_finetuned/ if it exists (fine-tuned), otherwise
falls back to models/pet_llm/ (base flan-t5-small).
Run training/finetune_local_llm.py to create the fine-tuned version.
"""
import os
import sys
import logging
import threading

log = logging.getLogger("pawlife.local_llm")

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_FT_DIR = os.path.join(_HERE, "models", "pet_llm_finetuned")
_BASE_DIR = os.path.join(_HERE, "models", "pet_llm")

# ---- Short-path venv site-packages injection (Windows MAX_PATH workaround) --
# training/setup_llm.bat creates C:\plvenv when the system Python path is too
# long for PyTorch. We add its site-packages so transformers/torch are importable
# from the main Flask process without needing to run inside that venv.
_SHORTPATH_SITE = r"C:\plvenv\Lib\site-packages"
if os.path.isdir(_SHORTPATH_SITE) and _SHORTPATH_SITE not in sys.path:
    sys.path.insert(0, _SHORTPATH_SITE)
    log.debug("Added short-path venv to sys.path: %s", _SHORTPATH_SITE)

# Module-level singletons, loaded on first use.
_model = None
_tokenizer = None
_lock = threading.Lock()
_load_attempted = False


def _model_dir():
    """Return the best available model directory (fine-tuned > base > None)."""
    if os.path.isdir(_FT_DIR) and os.path.isfile(os.path.join(_FT_DIR, "config.json")):
        return _FT_DIR
    if os.path.isdir(_BASE_DIR) and os.path.isfile(os.path.join(_BASE_DIR, "config.json")):
        return _BASE_DIR
    return None


def available():
    """True if a model directory exists (even if not yet loaded into memory)."""
    return _model_dir() is not None


def _load():
    """Load the model into memory. Thread-safe. Returns True on success."""
    global _model, _tokenizer, _load_attempted
    with _lock:
        if _model is not None:
            return True
        if _load_attempted:
            return False
        _load_attempted = True

        mdir = _model_dir()
        if not mdir:
            log.info("No local LLM model found. Run training/setup_llm.bat to download.")
            return False

        try:
            from transformers import T5ForConditionalGeneration, T5Tokenizer  # type: ignore
            log.info("Loading local LLM from %s", mdir)
            _tokenizer = T5Tokenizer.from_pretrained(mdir, legacy=False)
            _model = T5ForConditionalGeneration.from_pretrained(mdir)
            _model.eval()
            variant = "fine-tuned" if mdir == _FT_DIR else "base"
            log.info("Local LLM loaded (%s, %s)", os.path.basename(mdir), variant)
            return True
        except ImportError:
            log.warning("transformers / torch not installed. Run training/setup_llm.bat first.")
            return False
        except Exception as exc:
            log.warning("Could not load local LLM: %s", exc)
            return False


def _build_prompt(question: str, context: str | None, pet: dict | None) -> str:
    """Build the T5 input string."""
    lines = []
    if pet:
        ptype = pet.get("pet_type", "pet").lower()
        pname = pet.get("name", "")
        pet_desc = f"The pet is a {ptype} named {pname}." if pname else f"The pet is a {ptype}."
        lines.append(pet_desc)
    if context:
        # Trim context to avoid token overflow (keep ~600 chars of the most useful text)
        ctx = context[:600].strip()
        lines.append(f"Use this information to help answer: {ctx}")
    lines.append(f"Question: {question}")
    lines.append("Answer:")
    return " ".join(lines)


def generate(
    question: str,
    context: str | None = None,
    pet: dict | None = None,
    max_new_tokens: int = 200,
) -> str | None:
    """Generate a pet-care answer.

    Returns the answer text, or None if the model is unavailable or generation
    fails (callers should fall back to the FAQ engine).

    Parameters
    ----------
    question       : the user's question (already cleaned)
    context        : optional KB answer text to use as RAG context
    pet            : optional dict with keys 'name', 'pet_type'
    max_new_tokens : cap on output length
    """
    if not _load():
        return None
    try:
        import torch  # type: ignore
        prompt = _build_prompt(question, context, pet)
        inputs = _tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )
        with torch.no_grad():
            output_ids = _model.generate(
                inputs.input_ids,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        reply = _tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        # Sanity: reject very short or empty outputs
        if len(reply) < 15:
            return None
        return reply
    except Exception as exc:
        log.warning("LLM generate error: %s", exc)
        return None


def status() -> dict:
    """Return a status dict suitable for health-check / admin pages."""
    mdir = _model_dir()
    return {
        "available": mdir is not None,
        "loaded": _model is not None,
        "model_dir": mdir,
        "variant": ("fine-tuned" if mdir == _FT_DIR else "base") if mdir else None,
    }
