"""Chapter 28 - Query rewriting (multi-query, HyDE) and reranking.

Stage 1 (recall): a bi-encoder embeds query and chunk SEPARATELY -> fast, rough.
Stage 2 (precision): a reranker looks at (query, chunk) TOGETHER -> slow, sharp.

This file runs offline:
  * multi-query and HyDE with the mock LLM (canned rewrites),
  * a "cross-encoder-style" reranker: a logistic-regression scorer over
    features computed from the PAIR (overlap, bigrams, numbers, cosine),
    trained on the golden QA set + negatives,
  * ColBERT-style late interaction (MaxSim over per-word vectors).

On a real machine swap in a trained cross-encoder:
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("BAAI/bge-reranker-v2-m3")          # 0.6B, Apache-2.0
    scores = ce.predict([(query, chunk) for chunk in candidates])
or a hosted one (Cohere Rerank, Voyage rerank).

Run:  python3 -m chapters.ch28_rerank
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from common.corpus import DOCS, QA
from common.embeddings import HashEmbedder
from common.llm import MockLLM, get_llm

EMB = HashEmbedder(384)
STOP = set("a an the of to for is in on and or what does do how which it by be with as at from".split())


def words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


# ---------- query rewriting ---------------------------------------------------
REWRITES = {  # what a real LLM would produce; the mock replays it
    "storm deductible on my house": "hurricane deductible percentage\n"
                                    "deductible for wind damage to a dwelling\n"
                                    "coverage A deductible in coastal states",
}
HYDE = {
    "storm deductible on my house": "In coastal states a special hurricane deductible applies. "
                                    "It is a percent of the dwelling limit, for example 2 percent.",
}


def multi_query(q: str, llm) -> list[str]:
    out = llm.complete(f"Rewrite this search query 3 different ways, one per line: {q}")
    return [q] + [l.strip() for l in out.splitlines() if l.strip()][:3]


def hyde_vector(q: str, llm) -> np.ndarray:
    fake = llm.complete(f"Write a short passage that answers: {q}")   # may contain made-up details
    return EMB.encode(fake)                       # only REAL docs near it get returned


# ---------- first stage: bi-encoder -------------------------------------------
class BiEncoder:
    def __init__(self, docs):
        self.docs = docs
        self.vecs = EMB.encode([d["text"] for d in docs])

    def search(self, qvec: np.ndarray, k: int = 6) -> list[tuple[int, float]]:
        s = self.vecs @ qvec
        return [(int(i), float(s[i])) for i in np.argsort(-s)[:k]]


def rrf(lists: list[list[tuple[int, float]]], k: int = 60) -> list[int]:
    acc: dict[int, float] = {}
    for lst in lists:
        for r, (i, _) in enumerate(lst, 1):
            acc[i] = acc.get(i, 0) + 1 / (k + r)
    return sorted(acc, key=lambda i: -acc[i])


# ---------- second stage: pair scorer (cross-encoder stand-in) ----------------
def pair_features(q: str, d: str) -> list[float]:
    qw, dw = words(q), words(d)
    qs, ds = set(qw), set(dw)
    qb, db = set(zip(qw, qw[1:])), set(zip(dw, dw[1:]))
    qn, dn = set(re.findall(r"\d[\d,]*", q)), set(re.findall(r"\d[\d,]*", d))
    return [len(qs & ds) / (len(qs) + 1e-9),            # share of query words found
            len(qb & db) / (len(qb) + 1e-9),            # shared word pairs (order matters)
            len(qn & dn) / (len(qn) + 1e-9) if qn else 0.0,
            float(EMB.encode(q) @ EMB.encode(d)),       # the bi-encoder signal is one feature
            min(len(dw), 60) / 60]


def train_reranker() -> LogisticRegression:
    by_id = {d["id"]: d["text"] for d in DOCS}
    X, y = [], []
    for ex in QA:
        for d in DOCS:   # 1 positive, 11 negatives per question
            X.append(pair_features(ex["q"], d["text"]))
            y.append(int(d["id"] == ex["doc"]))
    X += [pair_features("what is a hurricane deductible", by_id["pol-002"]),
          pair_features("what is fnol", by_id["clm-001"])]
    y += [1, 1]
    return LogisticRegression(max_iter=1000, class_weight="balanced").fit(np.array(X), np.array(y))


def colbert_maxsim(q: str, d: str) -> float:
    """Late interaction: one vector per word; each query word takes its best
    match in the doc (MaxSim) and the scores are summed."""
    qv, dv = EMB.encode(words(q)), EMB.encode(words(d))
    return float((qv @ dv.T).max(axis=1).sum()) if len(words(d)) else 0.0


def main():
    llm = get_llm()
    if isinstance(llm, MockLLM):     # offline: replay what a real model would write
        llm = MockLLM(rules={**{f"one per line: {k}": v for k, v in REWRITES.items()},
                             **{f"answers: {k}": v for k, v in HYDE.items()}})
    be = BiEncoder(DOCS)
    q = "storm deductible on my house"
    print(f"User query: {q!r}\n")

    base = be.search(EMB.encode(q))
    print("1) Plain bi-encoder:", [DOCS[i]["id"] for i, _ in base[:4]])

    qs = multi_query(q, llm)
    print("2) Multi-query rewrites:", *[f"   - {x}" for x in qs[1:]], sep="\n")
    fused = rrf([be.search(EMB.encode(x)) for x in qs])
    print("   fused with RRF:", [DOCS[i]["id"] for i in fused[:4]])

    hy = be.search(hyde_vector(q, llm))
    print("3) HyDE (embed a fake answer):", [DOCS[i]["id"] for i, _ in hy[:4]])

    cands = fused[:6]
    model = train_reranker()
    scores = model.predict_proba(np.array([pair_features(q, DOCS[i]["text"]) for i in cands]))[:, 1]
    print("\n4) Rerank the top-6 candidates (pair scorer):")
    print(f"   {'before':<10}{'after':<10}{'p(relevant)':>12}{'ColBERT MaxSim':>16}")
    after = [cands[j] for j in np.argsort(-scores)]
    for r in range(len(cands)):
        i = after[r]
        print(f"   {DOCS[cands[r]]['id']:<10}{DOCS[i]['id']:<10}"
              f"{scores[cands.index(i)]:>12.3f}{colbert_maxsim(q, DOCS[i]['text']):>16.2f}")
    print("\nTop answer source:", DOCS[after[0]]["title"], "->", DOCS[after[0]]["text"][:90], "...")


if __name__ == "__main__":
    main()
