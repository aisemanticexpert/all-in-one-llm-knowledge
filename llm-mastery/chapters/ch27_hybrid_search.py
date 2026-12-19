"""Chapter 27 - Chunking, vector index and hybrid search (BM25 + dense + RRF).

What you will see when you run it:
  1. a recursive chunker cutting documents on paragraph > line > sentence > word,
  2. an exact (brute-force) vector index built with numpy,
  3. BM25 keyword search (rank_bm25),
  4. Reciprocal Rank Fusion of both lists (k = 60),
  5. the metadata post-filter pitfall: filter AFTER top-k and rows disappear.

Run:  python3 -m chapters.ch27_hybrid_search

At scale replace the exact index with an ANN index, e.g.
    import faiss; index = faiss.IndexHNSWFlat(dim, 16)   # M = 16 neighbours
or pgvector:  CREATE INDEX ON chunks USING hnsw (emb vector_cosine_ops);
"""
from __future__ import annotations

import re

import numpy as np
from rank_bm25 import BM25Okapi

from common.corpus import DOCS
from common.embeddings import get_embedder

SEPARATORS = ["\n\n", "\n", ". ", " "]


def recursive_chunk(text: str, max_chars: int = 180, overlap: int = 30, seps=SEPARATORS) -> list[str]:
    """Split on the biggest separator that keeps pieces under max_chars.
    Pieces are then packed together; each new chunk starts with the tail
    (overlap chars) of the previous one so a fact cut in half is not lost."""
    if len(text) <= max_chars:
        return [text.strip()]
    sep = next((s for s in seps if s in text), "")
    parts = text.split(sep) if sep else [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
    pieces: list[str] = []
    for p in parts:   # a part that is still too long is split with the next separator
        if len(p) > max_chars and sep:
            pieces += recursive_chunk(p, max_chars, 0, seps[seps.index(sep) + 1:])
        elif p.strip():
            pieces.append(p.strip())
    chunks, cur = [], ""
    for p in pieces:
        cand = (cur + sep + p).strip() if cur else p
        if len(cand) <= max_chars:
            cur = cand
        else:
            chunks.append(cur)
            cur = (cur[-overlap:] + sep + p).strip() if overlap else p
    if cur:
        chunks.append(cur)
    return chunks


def tokenize(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", s.lower())


class HybridIndex:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.emb = get_embedder(384)
        self.vecs = self.emb.encode([c["text"] for c in chunks])      # (n, 384), unit length
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

    def dense(self, q: str, k: int = 5) -> list[int]:
        scores = self.vecs @ self.emb.encode(q)                        # cosine = dot of unit vectors
        return list(np.argsort(-scores)[:k])

    def keyword(self, q: str, k: int = 5) -> list[int]:
        scores = self.bm25.get_scores(tokenize(q))
        return list(np.argsort(-scores)[:k])

    def hybrid(self, q: str, k: int = 5, rrf_k: int = 60, pool: int = 20) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for ranking in (self.dense(q, pool), self.keyword(q, pool)):
            for rank, i in enumerate(ranking, start=1):              # RRF: sum 1/(k + rank)
                fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]


def build_chunks(max_chars: int = 160) -> list[dict]:
    out = []
    for d in DOCS:
        for j, c in enumerate(recursive_chunk(d["text"], max_chars=max_chars)):
            out.append({"id": f"{d['id']}#{j}", "doc": d["id"], "category": d["id"].split("-")[0], "text": c})
    return out


def main():
    chunks = build_chunks()
    print(f"{len(DOCS)} documents -> {len(chunks)} chunks (max 160 chars, 30 overlap)")
    for c in chunks[:3]:
        print(f"  {c['id']:<10} {c['text'][:70]}...")
    idx = HybridIndex(chunks)

    queries = ["HO-3 flood exclusion",                      # exact codes: BM25 shines
               "how much do I pay first when a storm hits the coast",  # paraphrase
               "money set aside for a known claim"]
    for q in queries:
        print(f"\nQuery: {q!r}")
        d, k = idx.dense(q, 3), idx.keyword(q, 3)
        h = idx.hybrid(q, 3)
        print(f"  {'rank':<5}{'dense (cosine)':<18}{'BM25':<18}{'hybrid RRF':<18}")
        for r in range(3):
            print(f"  {r + 1:<5}{chunks[d[r]]['id']:<18}{chunks[k[r]]['id']:<18}"
                  f"{chunks[h[r][0]]['id']} ({h[r][1]:.4f})")

    # Metadata filter pitfall: post-filtering a small top-k loses rows
    q, want = "deductible per occurrence", "clm"
    top = idx.dense(q, 4)
    post = [i for i in top if chunks[i]["category"] == want]
    pre_ids = [i for i, c in enumerate(chunks) if c["category"] == want]
    sub = idx.vecs[pre_ids] @ idx.emb.encode(q)
    pre = [pre_ids[i] for i in np.argsort(-sub)[:4]]
    print(f"\nFilter category={want!r} on query {q!r}:")
    print(f"  post-filter (top-4 then filter): {len(post)} rows  {[chunks[i]['id'] for i in post]}")
    print(f"  pre-filter  (filter then top-4): {len(pre)} rows  {[chunks[i]['id'] for i in pre]}")
    mem = 10_000_000 * 1024 * 4 / 1e9
    print(f"\nMemory check: 10M chunks x 1024 dims x 4 bytes = {mem:.0f} GB of float32 vectors")


if __name__ == "__main__":
    main()
