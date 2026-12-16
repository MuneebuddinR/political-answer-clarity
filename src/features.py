"""Feature extraction for the non-fine-tuned models.

1) Sparse lexical: TF-IDF of the question and of the answer (separate vocabularies)
   plus a few handcrafted discourse cues.
2) Dense semantic: frozen MiniLM sentence embeddings. The whole answer is split into
   ~90-word chunks (MiniLM's 128-token window) so nothing is truncated; we keep both the mean chunk embedding and
   the chunk most similar to the question, then build pair features [q, a, |q-a|, q*a]."""
import os, re
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from . import config as C

# --- handcrafted cues ------------------------------------------------------
NON_REPLY_CUES = r"\b(i don'?t know|not going to (comment|talk|get into)|can'?t (comment|say)|we'll see|" \
                 r"i'?m not aware|what do you mean|let me finish|i haven'?t seen)\b"
HEDGE_CUES = r"\b(look|well|i think|you know|frankly|the thing is|in other words|we'?re working)\b"
YES_NO = r"^\W*(yes|no|yeah|nope|absolutely|sure|correct|of course)\b"


def handcrafted(df):
    a = df.a.str.lower(); q = df.q.str.lower()
    qtok = q.apply(lambda s: set(re.findall(r"[a-z]{4,}", s)))
    atok = a.apply(lambda s: set(re.findall(r"[a-z]{4,}", s)))
    overlap = [len(x & y) / max(1, len(x)) for x, y in zip(qtok, atok)]
    feats = np.c_[
        np.log1p(a.str.split().str.len()),
        np.log1p(q.str.split().str.len()),
        a.str.count(NON_REPLY_CUES), a.str.count(HEDGE_CUES) / (1 + a.str.split().str.len() / 100),
        a.str.contains(YES_NO).astype(float), np.array(overlap),
        q.str.contains(r"^\s*(is|are|do|does|did|will|would|can|should|have|has)\b").astype(float),
    ]
    return feats


class TfidfFeaturizer:
    def __init__(self):
        self.vq = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)
        self.va = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)

    def fit_transform(self, df):
        return sp.hstack([self.vq.fit_transform(df.q), self.va.fit_transform(df.a),
                          sp.csr_matrix(handcrafted(df))]).tocsr()

    def transform(self, df):
        return sp.hstack([self.vq.transform(df.q), self.va.transform(df.a),
                          sp.csr_matrix(handcrafted(df))]).tocsr()


# --- dense embeddings ---------------------------------------------------------
def chunk(text, n=C.CHUNK_WORDS):
    w = text.split()
    return [" ".join(w[i:i + n]) for i in range(0, max(1, len(w)), n)] or [""]


def embed_pairs(df, cache_name):
    """Returns pair features for every row; cached to disk because CPU encoding is slow."""
    path = C.OUT_DIR / f"emb_{cache_name}.npz"
    if path.exists():
        z = np.load(path); return z["X"]
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    model = SentenceTransformer(C.EMBED_MODEL, device="cpu")
    enc = lambda xs: model.encode(xs, batch_size=32, normalize_embeddings=True, show_progress_bar=False)

    qv = enc(list(df.q))
    uniq = list(dict.fromkeys(df.a))                       # many rows share an answer
    chunks, owner = [], []
    for i, a in enumerate(uniq):
        for c in chunk(a): chunks.append(c); owner.append(i)
    cv = enc(chunks); owner = np.array(owner)
    aid = {a: i for i, a in enumerate(uniq)}

    rows = []
    for k, (q, a) in enumerate(zip(qv, df.a)):
        cs = cv[owner == aid[a]]
        sims = cs @ q
        mean_a = cs.mean(0); mean_a /= np.linalg.norm(mean_a) + 1e-9
        best = cs[sims.argmax()]
        rows.append(np.r_[q, mean_a, best, np.abs(q - best), q * best,
                          sims.max(), sims.mean(), sims[0], len(cs)])
    X = np.vstack(rows).astype(np.float32)
    np.savez_compressed(path, X=X)
    return X
