"""Offline retrieval: semantic LSA search (primary) + BM25 fallback.

The semantic index uses TF-IDF + truncated SVD over the full knowledge base,
giving far better retrieval than keyword matching alone — especially for
paraphrased queries ('my cat won't go to the toilet' → FLUTD entry).
"""
import difflib, json, math, os, re
from collections import Counter

_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")
_STOP = set("a an the my is are was of to for and or in on it its i me do does what how should can with your has have not no be this that about "
            "there been being very really just please help need want get got any some when why which who will would could our out into over from "
            "tell show look find give take make keep today now ago since still let put try use say know think feel go come also "
            "won lost win game play played football cricket soccer basketball match won film movie book story poem song weather news ".split())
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
        m = difflib.get_close_matches(t, _VOCAB, n=1, cutoff=0.75)
        out.append(m[0] if m else t)
    return out


# Species words carry no keyword-content signal — exclude them from the
# tokenised bonus so we don't inflate ALL dog/cat entries equally.
_SPECIES_TOKS = {"cat", "dog", "kitten", "puppy", "pup", "kitti", "pet", "both"}


def score_items(query, species=None):
    q_terms = _expand(_tokens(query))
    # Content tokens: exclude species words so "new cat" keyword doesn't fire
    # for every cat entry when the query just happens to mention "cat".
    q_content_toks = {t for t in q_terms if t not in _SPECIES_TOKS}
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
        # Raw substring bonus (exact keyword form in query text)
        s += sum(4.0 for k in it["keywords"] if k in q_low)
        # Tokenised bonus — catches synonym variants like "feed"→"feeding", "food"→"feeding".
        # Uses content tokens only (species words excluded) so "new cat" doesn't fire for
        # every cat-entry when the query contains "cat".
        # Only fires when the raw substring check did NOT already match (no double-counting).
        if q_content_toks:
            s += sum(2.5 for k in it["keywords"]
                     if k not in q_low and any(t in q_content_toks for t in _tokens(k)))
        if species and it["species"] == species:
            s += 0.5
        results.append((s, it))
    results.sort(key=lambda x: -x[0])
    return results


def search(query, species=None, limit=3, min_score=6.0):
    """Return up to `limit` items.

    Strategy:
    1. Run BM25 to gate relevance — if nothing passes min_score, the query
       is off-topic (joke, unrelated question) and we return nothing.
    2. When BM25 confirms relevance, use the LSA semantic index to re-rank
       the results so the most *semantically* relevant item comes first.
    This gives us the safety of BM25 thresholding with the accuracy of
    semantic retrieval.

    The threshold scales down for short queries (2-3 tokens) since common
    words like "dog/cat" suppress BM25 scores even on a good match.
    """
    # Adaptive threshold: short queries can't generate high BM25 scores.
    # For 1-token queries we do NOT lower the threshold (too risky).
    q_tokens = _tokens(query)
    effective_min = min_score
    if len(q_tokens) == 2:
        effective_min = min(min_score, 5.0)
    elif len(q_tokens) in (3, 4):
        effective_min = min(min_score, 5.5)

    # --- BM25 relevance gate ---
    ranked = score_items(query, species)
    if not ranked or ranked[0][0] < effective_min:
        return []
    # For 2-token queries: at least one result in top-5 must contain BOTH tokens.
    # This prevents a single common verb (e.g. "tell") from faking a match.
    # Use EXPANDED tokens (typo-corrected) so "limpng" matches "limping" in docs.
    if len(q_tokens) == 2:
        expanded_q = set(_expand(q_tokens))
        need = 2
        any_dual = False
        for _, it in ranked[:5]:
            doc = _DOCS[ITEMS.index(it)]
            if sum(1 for t in expanded_q if t in doc) >= need:
                any_dual = True
                break
        if not any_dual:
            return []

    # --- LSA re-ranking (best of both) ---
    try:
        from ai.semantic_index import get_index
        idx = get_index()
        sem_results = idx.search(query, species, top_k=limit, min_score=0.10)
        if sem_results:
            return [it for _, it in sem_results]
    except Exception:
        pass  # fall through to pure BM25

    # --- pure BM25 ordering ---
    top = ranked[0][0]
    return [it for s, it in ranked[:limit] if s >= min_score and s >= top * 0.6]


def related_questions(found_items, species=None, n=3) -> list[str]:
    """Return n questions from the KB that are related to already-found items but not identical."""
    if not found_items:
        return []
    found_ids = {it["id"] for it in found_items}
    found_topics = {it["topic"] for it in found_items}
    try:
        from ai.semantic_index import get_index
        idx = get_index()
        # Use a wider top_k (30) so we can filter out already-found items and still get candidates
        pivot = found_items[0]["question"]
        pivot_res = idx.search(pivot, species, top_k=30, min_score=0.05)
        candidates = [it for _, it in pivot_res
                      if it["id"] not in found_ids and it["topic"] not in found_topics]
        if candidates:
            return [it["question"] for it in candidates[:n]]
    except Exception:
        pass
    # BM25 fallback: items sharing keywords with any found item
    found_kws = {kw for fi in found_items for kw in fi.get("keywords", [])}
    out = []
    seen_topics = set(found_topics)
    for it in ITEMS:
        if it["id"] in found_ids or it["topic"] in seen_topics:
            continue
        if species and it["species"] not in (species, "both"):
            continue
        if found_kws & set(it.get("keywords", [])):
            out.append(it["question"])
            seen_topics.add(it["topic"])
        if len(out) >= n:
            break
    # Last resort: return high-quality general questions for the species
    if not out:
        general = [it["question"] for it in ITEMS
                   if it["id"] not in found_ids
                   and (not species or it["species"] in (species, "both"))
                   and it.get("priority", 0) >= 1]
        out = general[:n]
    return out[:n]


def suggestions(species=None, limit=6):
    """Return diverse example questions for the suggestion chips."""
    try:
        from ai.semantic_index import get_index
        return get_index().top_questions(species, n=limit)
    except Exception:
        pass
    out = [it["question"] for it in ITEMS if not species or it["species"] in (species, "both")]
    return out[:limit]
