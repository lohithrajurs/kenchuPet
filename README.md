# PawLife

Pet blood-donor requests, online vet consultation booking and a pet shop, in one Flask app (SQLite database, no extra services). Profiles support common companion and farm species, plus custom species names.

## Install and run
1. Install Python 3.9 or newer.
2. In this folder:
   ```
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   pip install -r requirements.txt
   python app.py
   ```
3. Open http://127.0.0.1:5000

The database (pawlife.db) and sample products are created on first run.

## How to try it
1. Create an account and add a pet. Use the veterinarian-recorded blood type; cats and dogs have suggested type labels, while other species use a vet-entered label.
2. Mark a pet as cleared by a veterinarian before it can appear as a potential donor.
3. Post a species-specific blood request, then log in as a second user with a matching cleared pet and click "Offer to donate".
4. As the requester, click "Confirm donation": the donor earns 50 paw points and the pet's last donation date updates.
5. Book a consultation, add products to the cart, and redeem paw points at checkout (up to 20% off).

Blood-request matches only compare the same species and exact recorded blood-type label; they are preliminary leads, not proof of compatibility. Blood groups and donor screening vary by species. A veterinarian must assess donor fitness and perform the appropriate blood typing and compatibility tests before any transfusion. For species without a suggested type list, use the label provided by the treating veterinarian.

## AI features

Both features work **fully offline** — no API key or internet connection required.

### AI assistant (`/ai/assistant`)
- 88-entry reviewed FAQ covering dogs and cats: feeding, symptoms, vaccines, grooming, parasite control, dental care, toxic foods, behaviour, senior care, PawLife navigation, and more.
- BM25 retrieval with synonym expansion and typo tolerance — no model download needed.
- Intent handling for greetings, navigation, PawLife features (book a consultation, paw points, photo check, shop, donation).
- Symptom triage: automatically flags queries that have been going on for days as "see a vet soon".
- Per-pet context: select a pet in the chat to get personalised answers (e.g. "For Max (dog): …").
- Safety rules always run first: emergency wording returns a "go to a vet now" response; medication/dose requests are blocked; model output is filtered before display.
- Optional hosted LLM: set `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL` in `.env`. The offline engine is the automatic fallback if the LLM is unreachable.

### Photo health check (`/ai/image-screening`)
- Validates photo quality (brightness, blur) before passing it to the model.
- **Local ONNX model** (`models/pet_health.onnx`): in-process CPU inference, no second service, no network. A random-weight smoke-test model is included so the full pipeline is immediately testable.
- Falls back to a remote inference service (`IMAGE_INFERENCE_URL`) if the local model file is absent.
- Abstention threshold (default 0.60): uncertain results are reported honestly rather than guessed at.
- Emergency-sign checkboxes trigger a fixed "go to a vet now" response regardless of the model score.
- History stored per user; users can delete their own records.

**To use a real trained model:** see `training/README.md`. Summary:
1. Download a labelled dog/cat image dataset (e.g. Kaggle Dog Skin Disease, Oxford-IIIT Pet).
2. Build a manifest CSV, run `prepare_dataset.py`, then `train.py`.
3. Export: `python training/export_onnx.py` → `models/pet_health.onnx`.
4. Restart the app — the new model is loaded automatically.

### Dashboard integration
The dashboard shows an "AI tools for your pet" card with direct links for each saved pet ("Ask AI" / "Check photo"). Pet and species are pre-selected automatically.

### Run tests
```
python -m pytest tests -q
```
60 tests covering safety rules, BM25 retrieval, offline chat, ONNX inference, image quality gates, auth/CSRF, rate limiting, ownership isolation, and UI integration.

## Files
- `app.py`: routes, database, eligibility and matching rules
- `templates/`: pages (Jinja2) — `static/style.css`: styles, `static/css/ai.css`: AI page styles
- `ai_routes.py`: AI pages, APIs, per-user history — `config.py`: settings from environment
- `ai/`: safety rules, BM25 knowledge retrieval, prompts, knowledge base (88 entries)
- `services/chat_service.py`: offline chat engine — `services/image_service.py`: image pipeline
- `services/local_model.py`: lazy-loading ONNX inference — `services/storage_service.py`: optional image retention
- `models/`: ONNX model + metadata (smoke-test included; replace with trained model)
- `training/`: dataset prep, MobileNetV2 training, ONNX export, README
- `inference_service/`: optional separate TensorFlow microservice (not needed when using local ONNX)
- `tests/test_ai.py`: 60 tests

## Safety design
- Emergency wording and medication/dose requests are handled by deterministic rules before any model is called.
- Model output is filtered (regex) before being shown — dosing instructions in model replies are blocked.
- Every AI API requires login plus a CSRF token.
- Users can only read or delete their own history.
- Image EXIF/GPS metadata is stripped on upload; images are discarded after the result unless `STORE_IMAGES=1`.
- Results always include a disclaimer and a link to book a vet consultation.

## Before going live
- Have a vet review `ai/knowledge_base.json` and fill in `source`, `reviewed_on` and `reviewer` fields.
- Replace the smoke-test ONNX model with a trained one (see `training/README.md`) and tune `IMAGE_MIN_SCORE` on the validation set.
- Checkout is a demo with no real payment. Add: a payment gateway (Razorpay or Stripe), real video calls (WebRTC or a video API), email or push notifications for matched donors, vet and clinic verification, an admin panel, and PostgreSQL.
- Check local rules on telemedicine and selling prescription medicines.
- Set `SECRET_KEY` as an environment variable and add Flask-WTF CSRF protection for all non-AI forms.
