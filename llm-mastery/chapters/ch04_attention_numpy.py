"""Chapter 4a - Attention in plain NumPy, with numbers you can check by hand.

  Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k) + M) V
  M = causal mask: 0 where allowed, -inf where a token would see the future.

Part 1 uses a 3-token example with hand-picked vectors.
Part 2 shows multi-head attention: split d_model into h heads, attend in each,
concatenate, project back.
Run:  python -m chapters.ch04_attention_numpy
"""
from __future__ import annotations

import numpy as np

np.set_printoptions(precision=3, suppress=True)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)          # subtract max: same result, no overflow
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(T: int) -> np.ndarray:
    m = np.triu(np.ones((T, T)), k=1)                # 1 above the diagonal = future
    return np.where(m == 1, -np.inf, 0.0)


def attention(Q, K, V, causal: bool = True):
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (T, T): how much token i 'looks at' token j
    if causal:
        scores = scores + causal_mask(Q.shape[-2])
    weights = softmax(scores, axis=-1)              # each row sums to 1
    return weights @ V, weights


def multi_head(x: np.ndarray, n_heads: int, rng) -> np.ndarray:
    T, d = x.shape
    dh = d // n_heads
    Wq, Wk, Wv, Wo = (rng.normal(0, d ** -0.5, (d, d)) for _ in range(4))
    q, k, v = x @ Wq, x @ Wk, x @ Wv
    # (T, d) -> (heads, T, dh): each head gets its own slice of the features
    split = lambda t: t.reshape(T, n_heads, dh).transpose(1, 0, 2)
    out, w = attention(split(q), split(k), split(v))
    print(f"  per-head weights shape {w.shape}  (heads, T, T)")
    out = out.transpose(1, 0, 2).reshape(T, d)       # concat heads back to (T, d)
    return out @ Wo


def main() -> None:
    print("== Part 1: 3 tokens, d_k = 2 ==")
    tokens = ["the", "claim", "paid"]
    Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    V = np.array([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
    raw = Q @ K.T / np.sqrt(2)
    print("  raw scores QK^T/sqrt(2):\n", raw)
    out, w = attention(Q, K, V)
    print("  attention weights (causal, rows sum to 1):")
    for t, row in zip(tokens, w):
        print(f"   {t:>6s} looks at", {t2: round(float(x), 3) for t2, x in zip(tokens, row)})
    print("  outputs = weights @ V:\n", out)
    print("  'paid' mixes all three value vectors; 'the' can only see itself.")

    print("\n== Part 2: multi-head attention ==")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(5, 8))                       # 5 tokens, d_model 8
    y = multi_head(x, n_heads=2, rng=rng)
    print(f"  input {x.shape} -> output {y.shape}: same shape, each token now carries context")
    T = 131_072
    print(f"\n  cost check: one head's score matrix at T={T:,} in bf16 = {T * T * 2 / 1e9:.0f} GB")
    print("  -> why FlashAttention never materialises the full T x T matrix.")


if __name__ == "__main__":
    main()
