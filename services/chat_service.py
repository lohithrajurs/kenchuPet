"""Pet-care chat.

Modes (in order of priority):
  1. Safety rules  — always run first regardless of mode.
  2. Local LLM     — if models/pet_llm[_finetuned]/ exists (run training/setup_llm.bat once).
                     KB context is retrieved and fed to Flan-T5 for grounded, natural answers.
                     For questions outside the KB, the model answers from general knowledge.
  3. Hosted LLM    — optional, set LLM_API_KEY + LLM_MODEL in .env.
  4. Offline FAQ   — pure BM25/LSA retrieval fallback, always works without dependencies.
"""
import re, logging
import config
from ai import safety, knowledge, prompts

log = logging.getLogger("pawlife.chat")
_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ChatInputError(ValueError):
    pass


def clean_message(raw):
    if not isinstance(raw, str):
        raise ChatInputError("Type a question first.")
    msg = _CTRL.sub("", raw).strip()
    if not msg:
        raise ChatInputError("Type a question first.")
    if len(msg) > config.CHAT_MAX_CHARS:
        raise ChatInputError(f"Keep your message under {config.CHAT_MAX_CHARS} characters.")
    return msg


def llm_configured():
    return bool(config.LLM_API_KEY and config.LLM_MODEL)


def local_llm_available():
    """True if a local Flan-T5 model is installed (not necessarily loaded)."""
    try:
        from services import local_llm
        return local_llm.available()
    except Exception:
        return False


# ---- hosted LLM (optional) ------------------------------------------------

def _call_anthropic(system, messages):
    import requests
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": config.LLM_API_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": config.LLM_MODEL, "max_tokens": 500, "system": system, "messages": messages},
        timeout=config.LLM_TIMEOUT)
    r.raise_for_status()
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")


def _call_openai_compatible(system, messages):
    import requests
    r = requests.post(
        config.LLM_BASE_URL.rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
        json={"model": config.LLM_MODEL, "max_tokens": 500,
              "messages": [{"role": "system", "content": system}] + messages},
        timeout=config.LLM_TIMEOUT)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def _call_llm(system, messages):
    fn = _call_anthropic if config.LLM_PROVIDER == "anthropic" else _call_openai_compatible
    return fn(system, messages)


def _normalise_turns(history, message):
    turns = [{"role": h["role"], "content": h["content"]} for h in history[-config.CHAT_HISTORY_TURNS:]]
    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    merged = []
    for t in turns + [{"role": "user", "content": message}]:
        if merged and merged[-1]["role"] == t["role"]:
            merged[-1]["content"] += "\n" + t["content"]
        else:
            merged.append(dict(t))
    return merged


# ---- local offline engine -------------------------------------------------

_GREET = re.compile(
    r"^(hi|hello|hey|howdy|good\s*(morning|afternoon|evening|day)|greetings|sup|yo)[\s!.,?]*$", re.I)
_THANKS = re.compile(
    r"^(thanks?|thank\s*you|cheers|ok|okay|great|awesome|cool|perfect|got\s*it)[\s!.,?]*$", re.I)
_HELP = re.compile(
    r"\b(what can you (do|help)|how (do|does|can) (i use|this work)|what (is|are) you|capabilities|features)\b", re.I)
_NAV = {
    "consult": re.compile(r"\b(consult|appointment|book|vet visit|see a vet|online vet)\b", re.I),
    "shop": re.compile(r"\b(shop|buy|purchase|product|cart|order)\b", re.I),
    "donate": re.compile(r"\b(blood|donat|donor)\b", re.I),
    "photo": re.compile(r"\b(photo|image|picture|screeni|upload|check skin|check photo)\b", re.I),
    "points": re.compile(r"\b(paw ?points?|points|discount|reward)\b", re.I),
}
# Symptom duration pattern
_DURATION = re.compile(r"\b(\d+)\s*(day|hour|hr|week|month)s?\b", re.I)
# Urgency keywords
_URGENT_WORDS = re.compile(
    r"\b(still|keep|keeps?|keeps? on|getting worse|worse|worsening|no improvement|hasn'?t stopped|won'?t stop)\b", re.I)


def _pet_name(pet):
    return pet["name"] if pet else "your pet"


def _species_word(pet, message):
    sp = knowledge.detect_species(message, pet["pet_type"] if pet else None)
    return sp or "your pet"


def _greet_reply(pet):
    name = _pet_name(pet)
    if pet:
        return (f"Hi! I'm PawLife's offline pet-care assistant. I can answer general care questions about "
                f"{name} ({pet['pet_type'].lower()}): feeding, symptoms, vaccines, grooming and more.\n\n"
                f"What would you like to know?")
    return ("Hi! I'm PawLife's offline pet-care assistant. I can help with general dog and cat care: "
            "feeding, symptoms, vaccines, grooming, and how to use PawLife features.\n\nWhat would you like to know?")


def _help_reply(pet):
    name = _pet_name(pet)
    lines = [
        f"I'm an offline assistant that answers general pet-care questions about {name}.",
        "I can help with:",
        "• Feeding, nutrition, and diet",
        "• Common symptoms and when to see a vet",
        "• Vaccines, parasite control, and preventive care",
        "• Grooming, dental care, and enrichment",
        "• Behaviour and training basics",
        "• PawLife features: consultations, blood donation, shop, paw points, and photo check",
        "\nI work without an internet connection and I do not give medication doses or diagnoses. "
        "In an emergency, go to a vet now.",
    ]
    return "\n".join(lines)


def _nav_reply(key, pet):
    if key == "consult":
        return ("You can book a consultation with a vet through PawLife. Open **Consult** in the menu, "
                "choose a veterinarian and a time that works for you, and confirm. "
                "For anything urgent, go to a clinic directly.")
    if key == "shop":
        return ("The PawLife shop has pet food and supplies. Open **Shop** in the menu, add items to your cart, "
                "and redeem paw points at checkout for up to 20% off.")
    if key == "donate":
        return ("To register a blood donor, add your pet's profile with a vet-recorded blood type "
                "and mark it cleared by a veterinarian. Then visit the **Donate** page to post or answer requests.")
    if key == "photo":
        return ("The **Photo Check** feature lets you upload a clear, well-lit photo of a skin area or eye. "
                "The app gives a cautious visual screening result and next steps. It is not a diagnosis — "
                "book a consultation if you are worried.")
    if key == "points":
        return ("You earn paw points when a blood donation you offered is confirmed. "
                "Redeem them at checkout in the shop for up to 20% off your order.")
    return None


def _triage(notes, message, pet):
    """Determine urgency and compose a reply from FAQ notes."""
    name = _pet_name(pet)
    # Build answer: use top 2 notes, avoid repeating very similar content
    answers = []
    seen_text = []
    for note in notes[:2]:
        a = note["answer"].strip()
        # Skip if >60% of this answer is already covered
        if any(len(set(a.split()) & set(prev.split())) / max(len(a.split()), 1) > 0.6
               for prev in seen_text):
            continue
        answers.append(a)
        seen_text.append(a)

    text = "\n\n".join(answers) if answers else notes[0]["answer"]

    # Urgency assessment
    urgent = bool(_URGENT_WORDS.search(message))
    dur = _DURATION.search(message)
    duration_days = None
    if dur:
        val, unit = int(dur.group(1)), dur.group(2).lower()
        duration_days = val if "day" in unit else (val * 7 if "week" in unit else 1 if "hour" in unit else val * 30)

    urgency = "routine"
    prefix = ""
    if urgent or (duration_days and duration_days >= 2):
        urgency = "soon"
        prefix = "Since this has been going on for a while, it is worth seeing a vet soon. "

    if pet:
        display = f"{name} ({pet['pet_type'].lower()})"
        reply = f"For {display}:\n\n{prefix}{text}"
    else:
        reply = f"{prefix}{text}"

    return reply, urgency


def _offline_answer(message, history, pet):
    """Pure local answer. Returns (reply, urgency, source)."""
    base_disclaimer = safety.DISCLAIMER

    # --- intent: greeting ---
    if _GREET.match(message.strip()):
        return _greet_reply(pet), "routine", "intent", [], ""

    # --- intent: thanks / acknowledgement ---
    if _THANKS.match(message.strip()):
        return "You're welcome! Let me know if you have any other questions about your pet.", "routine", "intent", [], ""

    # --- intent: capabilities ---
    if _HELP.search(message):
        return _help_reply(pet), "routine", "intent", [], ""

    # --- intent: navigation ---
    for key, pat in _NAV.items():
        if pat.search(message):
            reply = _nav_reply(key, pet)
            if reply:
                return reply, "routine", "intent", [], ""

    # --- context: continue from last turn if very short ---
    effective_query = message
    if history and len(message.split()) <= 4 and not knowledge.detect_species(message, None):
        last_user = next((h["content"] for h in reversed(history) if h["role"] == "user"), "")
        if last_user:
            effective_query = last_user + " " + message

    species = knowledge.detect_species(effective_query, pet["pet_type"] if pet else None)
    notes = knowledge.search(effective_query, species)

    if notes:
        reply, urgency = _triage(notes, effective_query, pet)
        return reply, urgency, "faq", notes, notes[0].get("topic", "")

    # --- no match ---
    return safety.NO_ANSWER_REPLY, "routine", "no_match", [], ""


# ---- public API -----------------------------------------------------------

def answer(message, history=None, pet=None):
    """Return {reply, urgency, disclaimer, source, follow_up}. Never raises for provider problems."""
    history = history or []
    base = {"disclaimer": safety.DISCLAIMER, "follow_up": []}

    # Safety rules always run first, regardless of mode.
    if safety.is_emergency(message):
        return {**base, "reply": safety.EMERGENCY_REPLY, "urgency": "emergency", "source": "safety_rule"}
    if safety.is_medication_request(message):
        return {**base, "reply": safety.MEDICATION_REPLY, "urgency": "routine", "source": "safety_rule"}

    # ---- Local LLM path (Flan-T5, runs on CPU, no API key needed) --------
    # Activated automatically when models/pet_llm[_finetuned]/ exists.
    # Run  training/setup_llm.bat  once to download the ~300 MB model.
    try:
        from services import local_llm as _llm  # noqa: lazy import
        if _llm.available():
            species = knowledge.detect_species(message, pet["pet_type"] if pet else None)
            notes = knowledge.search(message, species)

            # Build context for RAG: concatenate the top KB answers
            context = None
            if notes:
                context = "\n\n".join(n["answer"] for n in notes[:2])

            # For intent replies (greetings, nav) skip the LLM.
            # We detect this by running the offline intent check first.
            reply_intent, urgency_intent, source_intent, _, _ = _offline_answer(message, history, pet)
            if source_intent == "intent":
                topic = ""
                sp = knowledge.detect_species(message, pet["pet_type"] if pet else None)
                fu = knowledge.related_questions(notes, sp, n=3) if notes else []
                return {**base, "reply": reply_intent, "urgency": urgency_intent,
                        "source": "intent", "follow_up": fu, "topic": topic}

            # Use LLM for the actual answer
            llm_reply = _llm.generate(message, context=context, pet=pet)

            if llm_reply and not safety.output_is_unsafe(llm_reply):
                urgency = "routine"
                # Reuse urgency detection from the KB triage if we have notes
                if notes:
                    _, urgency = _triage(notes, message, pet)
                topic = notes[0].get("topic", "") if notes else ""
                sp = knowledge.detect_species(message, pet["pet_type"] if pet else None)
                follow_up = knowledge.related_questions(notes, sp, n=3) if notes else []
                llm_source = "local_llm_finetuned" if _llm._model_dir() == _llm._FT_DIR else "local_llm"
                return {**base, "reply": llm_reply[:2500], "urgency": urgency,
                        "source": llm_source, "follow_up": follow_up, "topic": topic}
            # LLM returned nothing useful — fall through to FAQ
    except Exception as exc:
        log.debug("Local LLM path skipped: %s", exc)

    # ---- Hosted LLM path (optional, needs LLM_API_KEY in .env) -----------
    if llm_configured():
        species = knowledge.detect_species(message, pet["pet_type"] if pet else None)
        notes = knowledge.search(message, species)
        try:
            import requests as _req
            text = _call_llm(prompts.SYSTEM_PROMPT + "\n\n" + prompts.build_context(pet, notes),
                             _normalise_turns(history, message)).strip()
            if not text:
                raise ValueError("empty reply")
            if safety.output_is_unsafe(text):
                return {**base, "reply": safety.MEDICATION_REPLY, "urgency": "routine", "source": "output_filter"}
            follow_up = knowledge.related_questions(notes,
                                                    pet["pet_type"].lower() if pet else None, n=3)
            topic = notes[0].get("topic", "") if notes else ""
            return {**base, "reply": text[:2500], "urgency": "routine",
                    "source": "model", "follow_up": follow_up, "topic": topic}
        except Exception as exc:
            log.warning("Hosted LLM call failed: %s", type(exc).__name__)
            # fall through to offline FAQ engine

    # ---- Offline FAQ fallback (always works, no extra dependencies) -------
    reply, urgency, source, notes, topic = _offline_answer(message, history, pet)
    follow_up: list[str] = []
    if source == "faq" and notes:
        sp = knowledge.detect_species(message, pet["pet_type"] if pet else None)
        follow_up = knowledge.related_questions(notes, sp, n=3)
    return {**base, "reply": reply, "urgency": urgency, "source": source,
            "follow_up": follow_up, "topic": topic}
