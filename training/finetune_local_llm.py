"""Fine-tune google/flan-t5-small on the PawLife pet-care Q&A dataset.

Usage
-----
1. Run training/setup_llm.bat first (downloads model + installs torch + transformers).
2. Run with the short-path venv Python (Windows):
     C:\plvenv\Scripts\python training\finetune_local_llm.py
   OR on Mac/Linux:
     python training/finetune_local_llm.py

The fine-tuned model is saved to models/pet_llm_finetuned/.
Restart app.py after training completes to load the improved model.

Training time (CPU, flan-t5-small, ~700 examples, 3 epochs)
-------------------------------------------------------------
  Windows i5/i7 laptop  :  60-90 minutes
  Windows i9 / Ryzen 9  :  25-40 minutes
  MacBook M2             :  15-25 minutes

The script auto-generates the dataset if pet_qa_dataset.json does not exist.
"""
import json, math, os, random, sys, time

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)

_DATASET  = os.path.join(_HERE, "pet_qa_dataset.json")
_BASE_DIR = os.path.join(_ROOT, "models", "pet_llm")
_FT_DIR   = os.path.join(_ROOT, "models", "pet_llm_finetuned")

# ----- Hyperparameters (safe defaults for CPU training) --------------------
EPOCHS      = 3
BATCH_SIZE  = 4
LR          = 5e-4
MAX_IN_LEN  = 256
MAX_OUT_LEN = 196
WARMUP      = 0.1       # fraction of total steps used for linear warm-up
CLIP        = 1.0       # gradient clipping norm
EVAL_SPLIT  = 0.10      # fraction of data held out for validation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_dataset():
    if not os.path.isfile(_DATASET):
        print("Dataset not found — generating it now ...")
        import generate_pet_qa  # noqa: auto-generate
        generate_pet_qa.generate()
    with open(_DATASET, encoding="utf-8") as f:
        data = json.load(f)
    # Remove examples with very short targets (noise)
    data = [d for d in data if len(d.get("target", "")) >= 30]
    random.seed(42)
    random.shuffle(data)
    split = max(1, int(len(data) * (1 - EVAL_SPLIT)))
    return data[:split], data[split:]


def _make_loader(data, tokenizer, shuffle=True):
    """Minimal DataLoader that returns batches of tokenised tensors."""
    import torch
    if shuffle:
        random.shuffle(data)
    for start in range(0, len(data), BATCH_SIZE):
        batch = data[start:start + BATCH_SIZE]
        inputs = tokenizer(
            [d["input"] for d in batch],
            return_tensors="pt", padding=True, truncation=True,
            max_length=MAX_IN_LEN,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                [d["target"] for d in batch],
                return_tensors="pt", padding=True, truncation=True,
                max_length=MAX_OUT_LEN,
            )
        # Replace padding token id with -100 so it is ignored in loss
        lids = labels.input_ids.clone()
        lids[lids == tokenizer.pad_token_id] = -100
        yield inputs.input_ids, inputs.attention_mask, lids


def _cosine_lr(step, total_steps, warmup_steps, base_lr):
    if step < warmup_steps:
        return base_lr * (step / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return base_lr * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def train():
    try:
        import torch
        from transformers import T5ForConditionalGeneration, T5Tokenizer
    except ImportError as e:
        print(f"\nERROR: {e}")
        print("Please run training/setup_llm.bat first to install the required packages.")
        sys.exit(1)

    if not os.path.isdir(_BASE_DIR):
        print(f"\nERROR: Base model not found at {_BASE_DIR}")
        print("Please run training/setup_llm.bat first to download the model.")
        sys.exit(1)

    print("=" * 60)
    print("PawLife pet-care LLM fine-tuning")
    print(f"  Base model : {_BASE_DIR}")
    print(f"  Output     : {_FT_DIR}")
    print(f"  Epochs     : {EPOCHS}")
    print("=" * 60)

    # --- Dataset ---
    print("\n[1/5] Loading dataset ...")
    train_data, val_data = _load_dataset()
    print(f"      Train: {len(train_data)}  |  Val: {len(val_data)}")

    # --- Tokenizer ---
    print("[2/5] Loading tokenizer ...")
    tokenizer = T5Tokenizer.from_pretrained(_BASE_DIR, legacy=False)

    # --- Model ---
    print("[3/5] Loading model ...")
    model = T5ForConditionalGeneration.from_pretrained(_BASE_DIR)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"      Parameters: {total_params:.1f} M")

    # --- Optimizer + LR schedule ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_data) / BATCH_SIZE)
    total_steps  = steps_per_epoch * EPOCHS
    warmup_steps = int(total_steps * WARMUP)

    # --- Training loop ---
    print(f"\n[4/5] Training ({EPOCHS} epochs, {total_steps} total steps) ...")
    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        ep_loss = 0.0
        ep_steps = 0
        t0 = time.time()

        for input_ids, attention_mask, labels in _make_loader(train_data, tokenizer, shuffle=True):
            # Adjust LR
            lr_now = _cosine_lr(global_step, total_steps, warmup_steps, LR)
            for g in optimizer.param_groups:
                g["lr"] = lr_now

            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            optimizer.step()

            ep_loss  += loss.item()
            ep_steps += 1
            global_step += 1

            if ep_steps % 20 == 0:
                elapsed = time.time() - t0
                steps_left = (steps_per_epoch - ep_steps) + (EPOCHS - epoch) * steps_per_epoch
                eta_s = (elapsed / ep_steps) * steps_left
                print(f"  epoch {epoch}/{EPOCHS}  step {ep_steps}/{steps_per_epoch}  "
                      f"loss={ep_loss/ep_steps:.4f}  lr={lr_now:.6f}  "
                      f"eta~{eta_s/60:.0f}m")

        avg_train = ep_loss / ep_steps

        # --- Validation ---
        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for input_ids, attention_mask, labels in _make_loader(val_data, tokenizer, shuffle=False):
                out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                val_loss  += out.loss.item()
                val_steps += 1
        avg_val = val_loss / max(val_steps, 1)
        elapsed = time.time() - t0
        print(f"\n  === Epoch {epoch} done in {elapsed/60:.1f}m  "
              f"train_loss={avg_train:.4f}  val_loss={avg_val:.4f} ===\n")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            os.makedirs(_FT_DIR, exist_ok=True)
            model.save_pretrained(_FT_DIR)
            tokenizer.save_pretrained(_FT_DIR)
            print(f"  ** Best model saved (val_loss={best_val_loss:.4f}) **\n")

    print(f"[5/5] Fine-tuning complete. Best val loss: {best_val_loss:.4f}")
    print(f"      Fine-tuned model: {_FT_DIR}")
    print("\n  Restart app.py to load the improved model.")

    # --- Quick generation test ---
    print("\n--- Quick test ---")
    model.eval()
    test_q = "My dog is limping after playing in the park."
    inputs = tokenizer(f"question: {test_q}", return_tensors="pt", max_length=256, truncation=True)
    with torch.no_grad():
        out_ids = model.generate(inputs.input_ids, max_new_tokens=100, num_beams=4)
    answer = tokenizer.decode(out_ids[0], skip_special_tokens=True)
    print(f"Q: {test_q}")
    print(f"A: {answer}")
    print("-" * 50)


if __name__ == "__main__":
    train()
