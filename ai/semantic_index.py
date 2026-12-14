"""Latent Semantic Analysis (LSA) retrieval for the PawLife knowledge base.

Replaces pure keyword-BM25 matching with a trained semantic search model:
  TF-IDF matrix (88+ entries x vocab) → truncated SVD → cosine similarity

This is built from the knowledge base at import time (no external downloads,
works fully offline). "Training" takes ~0.1 s on first import; subsequent
imports reload a precomputed numpy cache.

Usage
-----
  from ai.semantic_index import SemanticIndex
  index = SemanticIndex.load()
  results = index.search("my dog keeps vomiting after meals", species="dog")
  # returns list of (score, kb_item) sorted by relevance
"""
import json, math, os, re
import numpy as np
from collections import Counter

_HERE  = os.path.dirname(os.path.abspath(__file__))
_KB    = os.path.join(_HERE, "knowledge_base.json")
_CACHE = os.path.join(_HERE, "_lsa_cache.npz")

_STOP = frozenset(
    "a an the my is are was of to for and or in on it its i me do does what"
    " how should can with your has have not no be this that about there been"
    " being very really just please help need want get got any some when why"
    " which who will would could our out into over from at if as by do".split()
)

# Same synonym map as knowledge.py so queries are normalised consistently.
_SYN = {
    "puppy":"dog","pup":"dog","puppies":"dog","dogs":"dog","doggy":"dog",
    "kitten":"cat","kittens":"cat","kitty":"cat","cats":"cat",
    "throwing":"vomiting","vomit":"vomiting","vomited":"vomiting","puking":"vomiting",
    "puke":"vomiting","sick":"vomiting","runny":"diarrhoea","diarrhea":"diarrhoea",
    "loose":"diarrhoea","poop":"stool","poo":"stool","faeces":"stool","feces":"stool",
    "pee":"urine","peeing":"urinating","wee":"urine","itchy":"itching",
    "scratch":"itching","scratching":"itching","itch":"itching",
    "eat":"eating","eats":"eating","ate":"eating","eaten":"eating",
    "food":"feeding","feed":"feeding","fed":"feeding","meal":"feeding","meals":"feeding",
    "shots":"vaccination","shot":"vaccination","vaccine":"vaccination",
    "vaccines":"vaccination","vaccinations":"vaccination","jab":"vaccination",
    "jabs":"vaccination","teeth":"dental","tooth":"dental","brushing":"dental",
    "vet":"veterinarian","doctor":"veterinarian","limp":"limping",
    "tired":"lethargic","lazy":"lethargic","sleepy":"lethargic","weak":"lethargic",
    "fleas":"flea","ticks":"tick","worms":"worm","ears":"ear","eyes":"eye","paws":"paw",
    "nails":"nail","claws":"nail","bark":"barking","barks":"barking",
    "obese":"overweight","fat":"overweight","thirsty":"drinking","drinks":"drinking",
    "hair":"fur","coat":"fur","shedding":"fur","licking":"lick","licks":"lick",
    "limps":"limping","lame":"limping","blood":"bleed","bleeding":"bleed",
    "coughing":"cough","coughs":"cough","sneeze":"sneezing","sneezes":"sneezing",
    "swollen":"swelling","swell":"swelling","lumpy":"lump","bumpy":"lump",
    "smelly":"smell","stink":"smell","smells":"smell","poisons":"poison",
    "toxic":"toxin","chewing":"chew","chews":"chew","biting":"bite","bites":"bite",
    "seizing":"seizure","shaking":"shake","trembling":"tremble","fits":"seizure",
    "fit":"seizure","convulsion":"seizure","convulsing":"seizure",
    "breathing":"breath","breathe":"breath","panting":"pant",
    "urinate":"urination","urinating":"urination","peeing":"urination",
    "drool":"drooling","drools":"drooling",
}


def _tok(text: str) -> list[str]:
    tokens = re.findall(r"[a-z']+", text.lower())
    return [_SYN.get(t, t) for t in tokens if t not in _STOP and len(t) > 2]


def _doc_text(it: dict) -> str:
    kws = " ".join(it.get("keywords", []))
    return f"{it['topic']} {it['topic']} {it['question']} {kws} {kws} {it['answer']}"


class SemanticIndex:
    """LSA-based semantic retrieval over the PawLife knowledge base."""

    # ---- construction -------------------------------------------------------

    def __init__(self, items: list[dict], n_components: int = 60):
        self.items = items
        self._build(n_components)

    def _build(self, k: int):
        docs = [_tok(_doc_text(it)) for it in self.items]
        N = len(docs)

        # --- vocabulary (min document frequency = 1) ---
        df = Counter(w for doc in docs for w in set(doc))
        vocab_list = [w for w, _ in sorted(df.items())]
        self.vocab = {w: i for i, w in enumerate(vocab_list)}
        V = len(vocab_list)

        # --- log-TF matrix ---
        M = np.zeros((N, V), dtype=np.float32)
        for i, doc in enumerate(docs):
            for w, cnt in Counter(doc).items():
                if w in self.vocab:
                    M[i, self.vocab[w]] = 1.0 + math.log(cnt)

        # --- IDF ---
        df_arr = (M > 0).sum(axis=0).astype(np.float32)
        self._idf = np.log((N + 1.0) / (df_arr + 1.0)) + 1.0
        M = M * self._idf[np.newaxis, :]

        # --- L2-normalise rows ---
        row_norm = np.linalg.norm(M, axis=1, keepdims=True)
        row_norm = np.where(row_norm == 0, 1.0, row_norm)
        M = M / row_norm

        # --- truncated SVD ---
        k = min(k, N - 1, V - 1)
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        # Document embeddings: U_k scaled by S_k → shape (N, k)
        self._D   = U[:, :k] * S[:k]
        # Right singular vectors for query projection → shape (V, k)
        self._Vk  = Vt[:k, :].T
        self._k   = k
        # Pre-normalise document embeddings for fast cosine
        d_norm = np.linalg.norm(self._D, axis=1, keepdims=True)
        d_norm = np.where(d_norm == 0, 1.0, d_norm)
        self._D_normed = self._D / d_norm

    # ---- serialisation -------------------------------------------------------

    def save(self, path: str = _CACHE):
        ids = [it["id"] for it in self.items]
        np.savez_compressed(path, D=self._D, D_normed=self._D_normed,
                            Vk=self._Vk, idf=self._idf,
                            vocab_keys=list(self.vocab.keys()),
                            vocab_vals=list(self.vocab.values()),
                            item_ids=ids, k=np.array([self._k]))

    @classmethod
    def _from_cache(cls, path: str, items: list[dict]) -> "SemanticIndex":
        data = np.load(path, allow_pickle=False)
        obj = object.__new__(cls)
        obj.items    = items
        obj._D       = data["D"]
        obj._D_normed = data["D_normed"]
        obj._Vk      = data["Vk"]
        obj._idf     = data["idf"]
        obj._k       = int(data["k"][0])
        obj.vocab    = dict(zip(data["vocab_keys"].tolist(),
                                data["vocab_vals"].tolist()))
        return obj

    @classmethod
    def load(cls, kb_path: str = _KB, cache_path: str = _CACHE,
             n_components: int = 60) -> "SemanticIndex":
        """Load from cache if KB hasn't changed, otherwise rebuild."""
        with open(kb_path, encoding="utf-8") as f:
            items = json.load(f)
        kb_mtime = os.path.getmtime(kb_path)
        if (os.path.isfile(cache_path) and
                os.path.getmtime(cache_path) >= kb_mtime and
                len(items) > 0):
            try:
                return cls._from_cache(cache_path, items)
            except Exception:
                pass  # cache corrupt — rebuild below
        idx = cls(items, n_components)
        try:
            idx.save(cache_path)
        except Exception:
            pass  # cache write failed — still usable in memory
        return idx

    # ---- query ---------------------------------------------------------------

    def _embed_query(self, text: str) -> np.ndarray:
        import difflib
        tokens = _tok(text)
        # Typo correction: snap unknown tokens to closest vocab word (like BM25 does)
        corrected = []
        vocab_keys = list(self.vocab.keys())
        for t in tokens:
            if t in self.vocab:
                corrected.append(t)
            elif len(t) >= 5:
                m = difflib.get_close_matches(t, vocab_keys, n=1, cutoff=0.82)
                corrected.append(m[0] if m else t)
            else:
                corrected.append(t)
        tf = Counter(corrected)
        q = np.zeros(len(self.vocab), dtype=np.float32)
        for w, cnt in tf.items():
            if w in self.vocab:
                q[self.vocab[w]] = (1.0 + math.log(cnt)) * self._idf[self.vocab[w]]
        norm = np.linalg.norm(q)
        if norm > 0:
            q /= norm
        return q @ self._Vk   # project into semantic space → (k,)

    def search(self, query: str, species: str | None = None,
               top_k: int = 3, min_score: float = 0.08) -> list[tuple[float, dict]]:
        """Return [(score, item), …] sorted descending. species filters to 'dog'|'cat'|None."""
        q_emb = self._embed_query(query)
        q_norm = q_emb / (np.linalg.norm(q_emb) + 1e-8)
        # cosine similarity against all doc embeddings
        raw_scores = self._D_normed @ q_norm   # (N,)

        results = []
        for i, (score, item) in enumerate(zip(raw_scores, self.items)):
            if species and item["species"] not in (species, "both"):
                continue
            s = float(score)
            if species and item["species"] == species:
                s += 0.05   # small species boost
            results.append((s, item))

        results.sort(key=lambda x: -x[0])
        # Keep results within 65% of best score and above min_score
        if not results or results[0][0] < min_score:
            return []
        top = results[0][0]
        return [(s, it) for s, it in results[:top_k]
                if s >= min_score and s >= top * 0.60]

    def top_questions(self, species: str | None = None, n: int = 6) -> list[str]:
        """Return n diverse example questions for the suggestion chips."""
        seen_topics: set[str] = set()
        out = []
        for it in self.items:
            if species and it["species"] not in (species, "both"):
                continue
            if it["topic"] not in seen_topics:
                seen_topics.add(it["topic"])
                out.append(it["question"])
            if len(out) >= n:
                break
        return out


# --- Module-level singleton (lazy, built on first use) ---------------------
_INDEX: SemanticIndex | None = None


def get_index() -> SemanticIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = SemanticIndex.load()
    return _INDEX
