# file: ch06_rag/vector_store.py
import json

import numpy as np


class VectorStore:
    """A tiny in-memory vector store: texts + metadata + normalised vectors."""

    def __init__(self) -> None:
        self.texts: list[str] = []
        self.metadata: list[dict] = []
        self.vectors: np.ndarray | None = None  # shape (n_items, dims)

    @staticmethod
    def _normalise(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)  # avoid dividing by zero

    def add(self, texts: list[str], vectors: list[list[float]],
            metadata: list[dict] | None = None) -> None:
        matrix = self._normalise(np.asarray(vectors, dtype=np.float32))
        self.vectors = matrix if self.vectors is None else np.vstack(
            [self.vectors, matrix])
        self.texts.extend(texts)
        self.metadata.extend(metadata or [{} for _ in texts])

    def search(self, query_vector: list[float], k: int = 3) -> list[dict]:
        """Return the k most similar items, best first."""
        if self.vectors is None:
            return []
        query = self._normalise(np.asarray([query_vector], dtype=np.float32))[0]
        scores = self.vectors @ query  # cosine similarity, one per item
        top = np.argsort(-scores)[:k]  # indices of the k highest scores
        return [{"score": float(scores[i]), "text": self.texts[i],
                 **self.metadata[i]} for i in top]

    def save(self, path: str) -> None:
        np.save(f"{path}.npy", self.vectors)
        with open(f"{path}.json", "w", encoding="utf-8") as f:
            json.dump({"texts": self.texts, "metadata": self.metadata}, f)

    @classmethod
    def load(cls, path: str) -> "VectorStore":
        store = cls()
        store.vectors = np.load(f"{path}.npy")
        with open(f"{path}.json", encoding="utf-8") as f:
            data = json.load(f)
        store.texts, store.metadata = data["texts"], data["metadata"]
        return store
