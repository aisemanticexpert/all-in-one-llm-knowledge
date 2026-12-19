"""Chapter 6 - Next-token prediction, loss and sampling.

The model's last layer outputs one score (a logit) per vocabulary token.
Everything after that is plain math you can do on paper:

  softmax  -> probabilities
  -log p   -> cross-entropy loss (what training minimises)
  exp(loss)-> perplexity ("how many tokens is the model torn between?")
  temperature, top-k, top-p, min-p -> how we pick the next token

Run:  python -m chapters.ch06_sampling
"""
from __future__ import annotations

import numpy as np

# Prompt: "The claim was paid after the ___"   (a tiny 8-word vocabulary)
VOCAB = ["adjuster", "inspection", "deductible", "storm", "banana", "review", "audit", "the"]
LOGITS = np.array([3.2, 2.9, 2.1, 1.0, -2.0, 2.4, 0.5, -1.0])


def softmax(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = z / T
    z = z - z.max()                      # numerical safety: exp never overflows
    e = np.exp(z)
    return e / e.sum()


def cross_entropy(probs: np.ndarray, target: int) -> float:
    return float(-np.log(probs[target]))


def top_k(p: np.ndarray, k: int) -> np.ndarray:
    keep = np.argsort(p)[::-1][:k]
    q = np.zeros_like(p)
    q[keep] = p[keep]
    return q / q.sum()


def top_p(p: np.ndarray, top_p_: float) -> np.ndarray:
    """Nucleus: smallest set of tokens whose probabilities add up to >= top_p."""
    order = np.argsort(p)[::-1]
    cum = np.cumsum(p[order])
    cut = int(np.searchsorted(cum, top_p_)) + 1
    q = np.zeros_like(p)
    q[order[:cut]] = p[order[:cut]]
    return q / q.sum()


def min_p(p: np.ndarray, ratio: float) -> np.ndarray:
    """Keep tokens with p >= ratio * p_max (scales with the model's confidence)."""
    q = np.where(p >= ratio * p.max(), p, 0.0)
    return q / q.sum()


def show(title: str, p: np.ndarray) -> None:
    kept = [(VOCAB[i], p[i]) for i in np.argsort(p)[::-1] if p[i] > 0]
    print(f"{title:28s} " + "  ".join(f"{w}:{x:.2f}" for w, x in kept))


def main() -> None:
    p = softmax(LOGITS)
    print('Prompt: "The claim was paid after the ___"\n')
    show("softmax T=1.0", p)
    show("T=0.5 (sharper)", softmax(LOGITS, 0.5))
    show("T=1.5 (flatter)", softmax(LOGITS, 1.5))
    show("top-k k=3", top_k(p, 3))
    show("top-p p=0.9", top_p(p, 0.9))
    show("min-p 0.2", min_p(p, 0.2))
    print(f"\ngreedy (argmax) picks: {VOCAB[int(np.argmax(p))]}")

    # Loss = -log(prob of the token that really came next)
    for target in ("inspection", "banana"):
        t = VOCAB.index(target)
        ce = cross_entropy(p, t)
        print(f"if the true next word is '{target}': p={p[t]:.3f}  loss={ce:.3f} nats  "
              f"perplexity={np.exp(ce):.1f}")
    print(f"a random guess over a 128k vocabulary scores loss ln(128000) = {np.log(128_000):.2f}")

    # Sampling is random: draw 2,000 tokens with T=0.8 + top-p 0.9
    rng = np.random.default_rng(42)
    q = top_p(softmax(LOGITS, 0.8), 0.9)
    draws = rng.choice(len(VOCAB), size=2000, p=q)
    counts = np.bincount(draws, minlength=len(VOCAB))
    print("\n2,000 draws with T=0.8, top-p=0.9:")
    for i in np.argsort(counts)[::-1]:
        if counts[i]:
            print(f"  {VOCAB[i]:11s} {counts[i]:5d} " + "#" * (counts[i] // 60))


if __name__ == "__main__":
    main()
