# file: ch02_transformer/attention.py
import numpy as np

np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(seed=42)

tokens = ["the", "cat", "sat", "down"]
d_model, d_k = 8, 4          # embedding size, query/key size

# Pretend these are the token embeddings (4 tokens x 8 numbers each).
X = rng.normal(size=(len(tokens), d_model))

# Learned weight matrices (random here; learned during training in reality).
W_q = rng.normal(size=(d_model, d_k))
W_k = rng.normal(size=(d_model, d_k))
W_v = rng.normal(size=(d_model, d_k))


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)      # for numerical stability
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def attention(X: np.ndarray, causal: bool = True):
    Q, K, V = X @ W_q, X @ W_k, X @ W_v        # each is (4, d_k)
    scores = Q @ K.T / np.sqrt(d_k)            # (4, 4): who matches whom
    if causal:                                 # a token may not see the future
        future = np.triu(np.ones_like(scores, dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
    weights = softmax(scores)                  # each row sums to 1
    return weights @ V, weights


output, weights = attention(X)
print("Attention weights (row = token looking, column = token looked at):")
print("        " + "".join(f"{t:>7s}" for t in tokens))
for tok, row in zip(tokens, weights):
    print(f"{tok:>7s} " + "".join(f"{w:7.2f}" for w in row))
print("Row sums:", weights.sum(axis=1))
print("Output shape:", output.shape)
