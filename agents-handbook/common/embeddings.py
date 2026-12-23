"""Embeddings used across the chapters.

HashEmbedder runs anywhere (no download): it hashes words, word-pairs and
character trigrams into a fixed-size vector and L2-normalises it. It is a
teaching stand-in. Real systems use a trained model, e.g.

    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-en-v1.5")      # 384 dims
    m = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")    # 1024 dims

Set EMBED_MODEL=<hf name> to use one (needs internet the first time).
"""
from __future__ import annotations

import hashlib
import os
import re

import numpy as np


def _h(token: str, dim: int) -> tuple[int, float]:
    d = hashlib.blake2b(token.encode(), digest_size=8).digest()
    n = int.from_bytes(d, "little")
    return n % dim, (1.0 if (n >> 63) & 1 else -1.0)


class HashEmbedder:
    """Signed feature hashing of words + bigrams + char 3-grams."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _features(self, text: str):
        words = re.findall(r"[a-z0-9]+", text.lower())
        feats = [("w:" + w, 1.0) for w in words]
        feats += [("b:" + a + "_" + b, 0.7) for a, b in zip(words, words[1:])]
        for w in words:
            p = f"#{w}#"
            feats += [("c:" + p[i:i + 3], 0.3) for i in range(len(p) - 2)]
        return feats

    def encode(self, texts: list[str] | str) -> np.ndarray:
        single = isinstance(texts, str)
        texts = [texts] if single else texts
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for f, w in self._features(t):
                j, s = _h(f, self.dim)
                out[i, j] += s * w
        out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
        return out[0] if single else out


class STEmbedder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name)
        self.dim = self.m.get_sentence_embedding_dimension()

    def encode(self, texts):
        return self.m.encode(texts, normalize_embeddings=True)


def get_embedder(dim: int = 384):
    name = os.environ.get("EMBED_MODEL")
    if name:
        return STEmbedder(name)
    return HashEmbedder(dim)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


if __name__ == "__main__":
    e = get_embedder()
    v = e.encode(["the policy covers flood damage", "flood is covered by the policy", "the cat sat"])
    print(v.shape, round(cosine(v[0], v[1]), 3), round(cosine(v[0], v[2]), 3))
