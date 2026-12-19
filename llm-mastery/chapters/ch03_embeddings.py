"""Chapter 3 - Embeddings: what a 384 / 1024 / 3072-dimension vector really is.

Covers
  * token embeddings inside an LLM = a lookup table (vocab x d_model)
  * text embeddings for search = one vector per sentence, compared by cosine
  * Matryoshka idea: keep the first k dims, renormalise, compare again
  * how much storage 1M vectors cost at different sizes and precisions

Offline it uses common.embeddings.HashEmbedder. On your machine try a trained
model and the ranking gets far better:
    EMBED_MODEL=BAAI/bge-small-en-v1.5 python -m chapters.ch03_embeddings     (384 dims)
    EMBED_MODEL=Qwen/Qwen3-Embedding-0.6B python -m chapters.ch03_embeddings  (1024 dims, MRL)
Run:  python -m chapters.ch03_embeddings
"""
from __future__ import annotations

import numpy as np
import torch

from common.corpus import DOCS
from common.embeddings import HashEmbedder, cosine, get_embedder


def token_embedding_lookup() -> None:
    print("== 1. Token embeddings inside the model ==")
    vocab, d_model = 10, 4
    table = torch.nn.Embedding(vocab, d_model)       # 10 rows, 4 numbers each
    ids = torch.tensor([3, 7, 3])
    vecs = table(ids)                                  # row 3, row 7, row 3 again
    print(f"  table shape {tuple(table.weight.shape)}; ids {ids.tolist()} -> vectors {tuple(vecs.shape)}")
    print("  same id -> same row:", torch.equal(vecs[0], vecs[2]))
    print("  (Llama 3 405B: 128,256 x 16,384 = ~2.1B parameters just for this table)")


def search(emb, query: str, k: int = 3):
    docs = [d["title"] + ". " + d["text"] for d in DOCS]
    D = emb.encode(docs)
    q = emb.encode(query)
    scores = D @ q                                   # unit vectors: dot product == cosine
    order = np.argsort(-scores)[:k]
    return [(DOCS[i]["id"], round(float(scores[i]), 3)) for i in order]


def matryoshka_demo() -> None:
    print("\n== 3. Truncate + renormalise (the Matryoshka recipe) ==")
    emb = HashEmbedder(1024)
    a, b = emb.encode(["hurricane deductible is 2 percent", "the hurricane deductible equals 2% of Coverage A"])
    for k in (1024, 512, 256, 64):
        ak, bk = a[:k], b[:k]
        ak, bk = ak / np.linalg.norm(ak), bk / np.linalg.norm(bk)   # MUST renormalise after cutting
        print(f"  first {k:4d} dims -> cosine {cosine(ak, bk):.3f}")
    print("  An MRL-trained model packs the important signal into the first dims, so")
    print("  the score barely moves. This hash embedder is NOT MRL-trained, so it drifts more.")


def storage_table(n_vectors: int = 1_000_000) -> None:
    print(f"\n== 4. Storage for {n_vectors:,} vectors ==")
    for dims, dtype, bytes_per in [(3072, "float32", 4), (1024, "float32", 4), (1024, "int8", 1),
                                   (256, "int8", 1), (1024, "binary", 1 / 8)]:
        gb = n_vectors * dims * bytes_per / 1e9
        print(f"  {dims:5d} dims {dtype:8s} -> {gb:7.3f} GB")


def main() -> None:
    token_embedding_lookup()
    print("\n== 2. Text embeddings + cosine similarity ==")
    emb = get_embedder()
    print(f"  embedder: {type(emb).__name__}, {emb.dim} dims")
    for q in ["what is the hurricane deductible?", "how does retrieval augmented generation work?"]:
        print(f"  {q!r} -> top docs {search(emb, q)}")
    v = emb.encode("flood damage")
    nz = np.flatnonzero(v)
    print(f"  one vector = {v.shape[0]} floats; {len(nz)} non-zero, e.g. {[round(float(x), 3) for x in v[nz[:5]]]}")
    print(f"  length (L2 norm) = {np.linalg.norm(v):.3f}  -> unit vector, so dot product = cosine")
    matryoshka_demo()
    storage_table()


if __name__ == "__main__":
    main()
