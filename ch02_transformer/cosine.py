# file: ch02_transformer/cosine.py
import numpy as np

# Toy 4-dimensional "embeddings". Pretend the dimensions mean:
#            [royalty, male, female, animal]
vectors = {
    "king":  np.array([0.9, 0.8, 0.1, 0.0]),
    "queen": np.array([0.9, 0.1, 0.8, 0.0]),
    "man":   np.array([0.1, 0.9, 0.1, 0.0]),
    "woman": np.array([0.1, 0.1, 0.9, 0.0]),
    "cat":   np.array([0.0, 0.3, 0.3, 0.9]),
}


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """1.0 = same direction, 0.0 = unrelated, -1.0 = opposite."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


print(f"king vs queen: {cosine(vectors['king'], vectors['queen']):.3f}")
print(f"king vs man:   {cosine(vectors['king'], vectors['man']):.3f}")
print(f"king vs cat:   {cosine(vectors['king'], vectors['cat']):.3f}")

# The famous analogy: king - man + woman ≈ ?
target = vectors["king"] - vectors["man"] + vectors["woman"]
print("king - man + woman =", np.round(target, 2))
ranked = sorted(vectors, key=lambda w: cosine(target, vectors[w]), reverse=True)
for word in ranked[:3]:
    print(f"  {word:6s} {cosine(target, vectors[word]):.3f}")
