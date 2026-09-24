# file: ch03_generation/sampling.py
from collections import Counter

import numpy as np

# Prompt: "For dinner I would like some ..."
vocab = ["pizza", "pasta", "sushi", "salad", "rocks"]
logits = np.array([3.0, 2.5, 2.0, 1.0, -2.0])  # raw scores from the model


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max()                  # numerical stability; result unchanged
    e = np.exp(z)
    return e / e.sum()


def filter_probs(probs: np.ndarray, top_k: int | None = None,
                 top_p: float | None = None) -> np.ndarray:
    """Zero out unlikely tokens (top-k and/or top-p), then renormalise."""
    order = np.argsort(probs)[::-1]           # token ids, most likely first
    keep = np.zeros_like(probs, dtype=bool)
    if top_k is not None:
        keep[order[:top_k]] = True
    else:
        keep[:] = True
    if top_p is not None:
        cumulative = np.cumsum(probs[order])
        # keep the smallest set whose total probability reaches top_p
        cutoff = int(np.searchsorted(cumulative, top_p)) + 1
        nucleus = np.zeros_like(keep)
        nucleus[order[:cutoff]] = True
        keep &= nucleus
    filtered = np.where(keep, probs, 0.0)
    return filtered / filtered.sum()


def sample(logits: np.ndarray, temperature: float = 1.0,
           top_k: int | None = None, top_p: float | None = None,
           rng: np.random.Generator | None = None) -> int:
    """Pick one token id. temperature=0 means greedy (always the top token)."""
    if temperature == 0:
        return int(np.argmax(logits))
    probs = filter_probs(softmax(logits, temperature), top_k, top_p)
    rng = rng or np.random.default_rng()
    return int(rng.choice(len(probs), p=probs))


def show(title: str, probs: np.ndarray) -> None:
    cells = " ".join(f"{w}={p:.2f}" for w, p in zip(vocab, probs))
    print(f"{title:<12s} {cells}")


for t in (0.5, 1.0, 2.0):
    show(f"T={t}", softmax(logits, t))
base = softmax(logits)
show("top_k=2", filter_probs(base, top_k=2))
show("top_p=0.9", filter_probs(base, top_p=0.9))

rng = np.random.default_rng(seed=7)
settings = {"greedy": dict(temperature=0),
            "T=1.0": dict(temperature=1.0),
            "T=1.0,p=0.9": dict(temperature=1.0, top_p=0.9)}
for name, kwargs in settings.items():
    picks = Counter(vocab[sample(logits, rng=rng, **kwargs)] for _ in range(1000))
    counts = " ".join(f"{w}={n}" for w, n in picks.most_common())
    print(f"{name:<12s} {counts}   (out of 1000 draws)")
