"""Offline retrieval over the reviewed FAQ: BM25 + phrase hits + synonyms + typo tolerance (pure Python)."""
import difflib, json, math, os, re
from collections import Counter

_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")
_STOP = set("a an the my is are was of to for and or in on it its i me do does what how should can with your has have not no be this that about "
            "there been being very really just please help need want get got any some when why which who will would could our out into over from".split())
with open(_PATH, encoding="utf-8") as f:
    ITEMS = json.load(f)

# Everyday words mapped onto the vocabulary used in the knowledge base.
SYNONYMS = {
    "puppy": "dog", "pup": "dog", "puppies": "dog", "dogs": "dog", "doggy": "dog", "kitten": "cat", "kittens": "cat",
    "kitty": "cat", "cats": "cat", "throwing": "vomiting", "vomit": "vomiting", "vomited": "vomiting", "puking": "vomiting",
    "puke": "vomiting", "sick": "vomiting", "runny": "diarrhoea", "diarrhea": "diarrhoea", "loose": "diarrhoea",
    "poop": "stool", "poo": "stool", "faeces": "stool", "feces": "stool", "pee": "urine", "peeing": "urinating",
    "wee": "urine", "itchy": "itching", "scratch": "itching", "scratching": "itching", "itch": "itching",
    "eat": "eating", "eats": "eating", "ate": "eating", "eaten": "eating", "food": "feeding", "feed": "feeding",
    "fed": "feeding", "meal": "feeding", "meals": "feeding", "shots": "vaccination", "shot": "vaccination",
    "vaccine": "vaccination", "vaccines": "vaccination", "vaccinations": "vaccination", "jab": "vaccination",
    "jabs": "vaccination", "teeth": "dental", "tooth": "dental", "brushing": "dental", "vet": "veterinarian",
    "doctor": "veterinarian", "limp": "limping", "tired": "lethargic", "lazy": "lethargic", "sleepy": "lethargic",
    "weak": "lethargic", "fleas": "flea", "ticks": "tick", "worms": "worm", "ears": "ear", "eyes": "eye", "paws": "paw",
    "nails": "nail", "claws": "nail", "bark": "barking", "barks": "barking", "obese": "overweight", "fat": "overweight",
    "thirsty": "drinking", "drinks": "drinking", "hair": "fur", "coat": "fur", "shedding": "fur",
}


def _norm(word):
    w = SYNONYMS.get(word, word)
    if len(w) > 4 and w.endswith("ing") and w not in SYNONYMS.values():
        w = w[:-3]
    elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w


def _tokens(text):
    return [_norm(t) for t in re.findall(r"[a-z']+", text.lower()) if t not in _STOP and len(t) > 2]


def detect_species(text, pet_type=None):
    t = (pet_type or "").lower()
    if t in ("dog", "cat"):
        return t
    words = set(re.findall(r"[a-z']+", text.lower()))
    if words & {"dog", "puppy", "pup", "dogs", "puppies", "doggy"}:
        return "dog"
    if words & {"cat", "kitten", "cats", "kittens", "kitty"}:
        return "cat"
    return None


# ---- BM25 index ---------------------------------------------------------------
_DOCS = []
for it in ITEMS:
    text = " ".join([it["topic"], it["topic"], it["question"], " ".join(it["keywords"]), " ".join(it["keywords"]), it["answer"]])
    _DOCS.append(Counter(_tokens(text)))
_N = len(_DOCS)
_AVG = sum(sum(d.values()) for d in _DOCS) / max(_N, 1)
_DF = Counter(t for d in _DOCS for t in d)
_VOCAB = list(_DF)
_K1, _B = 1.4, 0.75


def _idf(term):
    n = _DF.get(term, 0)
    return math.log(1 + (_N - n + 0.5) / (n + 0.5))


def _expand(terms):
    """Fix typos by snapping unknown words to the closest known vocabulary word."""
    out = []
    for t in terms:
        if t in _DF or len(t) < 5:
            out.append(t)
            continue
        m = difflib.get_close_matches(t, _VOCAB, n=1, cutoff=0.82)
        out.append(m[0] if m else t)
    return out


def score_items(query, species=None):
    q_terms = _expand(_tokens(query))
    q_low = query.lower()
    results = []
    for it, doc in zip(ITEMS, _DOCS):
        if species and it["species"] not in (species, "both"):
            continue
        dl = sum(doc.values())
        s = 0.0
        for t in set(q_terms):
            tf = doc.get(t, 0)
            if tf:
                s += _idf(t) * tf * (_K1 + 1) / (tf + _K1 * (1 - _B + _B * dl / _AVG))
        s += sum(4.0 for k in it["keywords"] if k in q_low)
        if species and it["species"] == species:
            s += 0.5
        results.append((s, it))
    results.sort(key=lambda x: -x[0])
    return results


def search(query, species=None, limit=3, min_score=6.0):
    """Return up to `limit` items whose score clears min_score and is close to the best match."""
    ranked = score_items(query, species)
    if not ranked or ranked[0][0] < min_score:
        return []
    top = ranked[0][0]
    return [it for s, it in ranked[:limit] if s >= min_score and s >= top * 0.6]


def suggestions(species=None, limit=4):
    out = [it["question"] for it in ITEMS if not species or it["species"] in (species, "both")]
    return out[:limit]
