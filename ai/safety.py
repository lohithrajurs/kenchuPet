"""Deterministic safety rules. These run BEFORE any model is called, so an explicit
emergency or a medication/dosage request never depends on an AI confidence score."""
import re

EMERGENCY_PATTERNS = [
    r"\b(can'?t|cannot|struggling to|difficulty|trouble|hard to|labou?red)\b.{0,20}\bbreath",
    r"\bnot breathing\b", r"\bgasping\b", r"\bblue (gums|tongue|lips)\b|\bpale gums\b",
    r"\bcollaps(e|ed|ing)\b|\bunconscious\b|\bunresponsive\b|\bwon'?t wake\b",
    r"\bseizure|\bconvuls|\bfitting\b",
    r"\b(severe|heavy|won'?t stop|uncontrolled|a lot of)\b.{0,15}\bbleed|\bbleeding (heavily|badly|a lot|won'?t stop)",
    r"\bpoison|\btoxic\b|\bswallowed\b.{0,30}\b(chocolate|xylitol|rat|antifreeze|medicine|pills?|grapes|raisins|battery)",
    r"\b(ate|eaten|ingested)\b.{0,30}\b(rat poison|antifreeze|xylitol|chocolate|grapes|raisins|pills?)",
    r"\b(can'?t|cannot|unable to|not able to|straining to|no)\b.{0,15}\b(pee|urinat|wee)",
    r"\bbloated (and|stomach|belly|abdomen)|\bswollen (hard )?(stomach|belly|abdomen)\b.{0,40}\b(retch|vomit)",
    r"\bhit by (a )?(car|vehicle)\b|\bheatstroke\b|\bsnake ?bite\b",
]
_EMERGENCY = [re.compile(p, re.I) for p in EMERGENCY_PATTERNS]

MEDICATION_PATTERN = re.compile(
    r"\b(dose|dosage|dosing|how (much|many)\b.{0,40}\b(mg|ml|tablets?|pills?|drops?)|\d+\s?(mg|mcg|ml)\b|mg/kg)"
    r"|\b(paracetamol|acetaminophen|ibuprofen|aspirin|tylenol|naproxen|tramadol|diclofenac|calpol)\b"
    r"|\b(can|should|may) i give\b.{0,40}\b(paracetamol|acetaminophen|ibuprofen|aspirin|tylenol|"
    r"human medic|my own medic|antibiotic|painkiller|pain ?killer|tablet|pill)",
    re.I,
)
# Output filter: stop a model reply from containing dosing instructions.
DOSE_IN_OUTPUT = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|ml|iu)\s?(/|per)\s?(kg|lb|pound)|\b\d+(\.\d+)?\s?mg\b", re.I)

DISCLAIMER = "This is general pet-care information, not a veterinary diagnosis."

EMERGENCY_REPLY = (
    "What you describe could be an emergency. Please contact a veterinarian or emergency animal "
    "clinic right now - do not wait for an online answer.\n\n"
    "While you arrange transport:\n"
    "- Call the clinic first so they can prepare, and keep your pet calm and warm.\n"
    "- Do not give food, water, human medicines or home remedies unless a vet tells you to.\n"
    "- If you suspect poisoning, take the packaging or a photo of what was eaten with you."
)

MEDICATION_REPLY = (
    "I can't recommend medicines or doses. Human medicines such as paracetamol or ibuprofen can be "
    "dangerous for dogs and cats, and the right dose depends on your pet's weight, age and health.\n\n"
    "Please ask a veterinarian - you can book a consultation in PawLife. If your pet has already taken "
    "something, call a vet or poison helpline straight away."
)

NO_ANSWER_REPLY = (
    "I don't have reviewed information on that yet. For anything about your pet's health that worries "
    "you, a veterinarian is the right person to ask - you can book a consultation in PawLife."
)

UNAVAILABLE_REPLY = (
    "The assistant is unavailable right now. If your pet seems unwell or this is urgent, "
    "contact a veterinarian directly."
)


def is_emergency(text: str) -> bool:
    return any(p.search(text) for p in _EMERGENCY)


def is_medication_request(text: str) -> bool:
    return bool(MEDICATION_PATTERN.search(text))


def output_is_unsafe(text: str) -> bool:
    return bool(DOSE_IN_OUTPUT.search(text))


# Emergency signs offered as checkboxes on the image screening page.
EMERGENCY_SIGNS = {
    "breathing": "Difficulty breathing or blue/pale gums",
    "collapse": "Collapse or unresponsive",
    "seizure": "Seizure",
    "bleeding": "Severe bleeding",
    "poison": "Suspected poisoning",
    "urination": "Unable to urinate",
}
