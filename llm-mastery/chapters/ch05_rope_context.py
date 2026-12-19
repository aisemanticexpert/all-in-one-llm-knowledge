"""Chapter 5 - Positions and the context window.

What you learn by running it:
  1. RoPE (rotary position embedding) from scratch in numpy.
  2. Proof that a RoPE dot product depends only on the DISTANCE m - n.
  3. Why a bigger RoPE base (10k -> 500k -> 1M) helps long context (wavelengths).
  4. Position Interpolation (PI) and NTK-aware base scaling, the two
     classic tricks for stretching a trained window.
  5. A KV-cache memory calculator for real model configs, and why
     attention cost grows with n^2.

Run:  python -m chapters.ch05_rope_context
"""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- RoPE ---
def rope_freqs(head_dim: int, base: float = 10_000.0) -> np.ndarray:
    """theta_i = base^(-2i/d) for i = 0 .. d/2-1 (one angle speed per pair)."""
    i = np.arange(0, head_dim, 2) / head_dim
    return base ** (-i)


def apply_rope(x: np.ndarray, pos: np.ndarray, base: float = 10_000.0,
               pi_scale: float = 1.0) -> np.ndarray:
    """Rotate every (even, odd) pair of x by angle pos * theta_i.

    x   : (n, head_dim) query or key vectors
    pos : (n,) integer positions
    pi_scale : Position Interpolation factor L_train / L_target (<= 1)
    """
    d = x.shape[-1]
    theta = rope_freqs(d, base)                       # (d/2,)
    ang = (pos[:, None] * pi_scale) * theta[None, :]  # (n, d/2)
    cos, sin = np.cos(ang), np.sin(ang)
    x1, x2 = x[:, 0::2], x[:, 1::2]                   # the two halves of each pair
    out = np.empty_like(x)
    out[:, 0::2] = x1 * cos - x2 * sin                # 2-D rotation
    out[:, 1::2] = x1 * sin + x2 * cos
    return out


def relative_position_check(d: int = 64) -> None:
    rng = np.random.default_rng(0)
    q, k = rng.normal(size=(1, d)), rng.normal(size=(1, d))
    print("RoPE check: score(q at m, k at n) depends only on m - n")
    for m, n in [(5, 2), (105, 102), (4005, 4002), (7, 2)]:
        qm = apply_rope(q, np.array([m]))
        kn = apply_rope(k, np.array([n]))
        print(f"  m={m:5d} n={n:5d} m-n={m - n:2d}  q.k = {float((qm @ kn.T)[0, 0]):+.6f}")


def wavelengths(d: int = 128) -> None:
    print("\nWavelength (tokens per full turn) of pair i = 2*pi/theta_i")
    print(f"  {'pair':>5} {'base 10k':>12} {'base 500k':>12} {'base 1M':>12}")
    for i in (0, 16, 32, 48, 63):
        row = [2 * math.pi / rope_freqs(d, b)[i] for b in (1e4, 5e5, 1e6)]
        print(f"  {i:>5} " + " ".join(f"{w:12,.0f}" for w in row))
    print("  Fast pairs encode local order; slow pairs must stay distinct across"
          " the whole window, so long-context models raise the base.")


def ntk_base(base: float, scale: float, d: int) -> float:
    """NTK-aware scaling: b' = b * s^(d/(d-2)). Slow dims get stretched, fast dims barely move."""
    return base * scale ** (d / (d - 2))


def extension_demo(d: int = 128, train_len: int = 4096, target_len: int = 32768) -> None:
    s = target_len / train_len
    print(f"\nExtend {train_len:,} -> {target_len:,} tokens (scale s = {s:g})")
    print(f"  PI : multiply positions by 1/s = {1 / s:.3f}; max angle stays inside training range")
    nb = ntk_base(10_000, s, d)
    print(f"  NTK: base 10,000 -> {nb:,.0f}")
    th_old, th_ntk = rope_freqs(d, 1e4), rope_freqs(d, nb)
    print(f"  fastest pair speed change : {th_ntk[0] / th_old[0]:.3f}x (unchanged)")
    print(f"  slowest pair speed change : {th_ntk[-1] / th_old[-1]:.3f}x (~1/s, interpolated)")
    # largest angle a slow pair ever sees, compared with training
    seen = train_len * th_old[-1]
    print(f"  slowest pair max angle: trained {seen:.3f} rad | "
          f"naive@{target_len:,} {target_len * th_old[-1]:.3f} | "
          f"PI {target_len / s * th_old[-1]:.3f} | NTK {target_len * th_ntk[-1]:.3f}")


# ------------------------------------------------------------ KV cache ---
CONFIGS = {
    # name: (layers, kv_heads, head_dim)  -- from published configs
    "Llama-3-8B (GQA 32q:8kv)": (32, 8, 128),
    "Llama-3-405B (GQA 128q:8kv)": (126, 8, 128),
    "Llama-3-405B if full MHA (128kv)": (126, 128, 128),
    "Qwen3-235B-A22B (64q:4kv)": (94, 4, 128),
}


def kv_bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_val: int = 2) -> int:
    """2 (K and V) x layers x kv_heads x head_dim x bytes."""
    return 2 * layers * kv_heads * head_dim * bytes_per_val


def kv_table(seq_len: int = 131_072) -> None:
    print(f"\nKV cache in BF16 for ONE sequence of {seq_len:,} tokens")
    for name, (L, kv, hd) in CONFIGS.items():
        b = kv_bytes_per_token(L, kv, hd)
        print(f"  {name:34s} {b / 1024:8.0f} KiB/token  {b * seq_len / 2**30:9.1f} GiB")
    mla = 576 * 61 * 2  # DeepSeek-V3 MLA: 512 latent + 64 rope dims, 61 layers
    print(f"  {'DeepSeek-V3 (MLA latent cache)':34s} {mla / 1024:8.0f} KiB/token  {mla * seq_len / 2**30:9.1f} GiB")


def attention_cost(d_model: int = 4096) -> None:
    print("\nWhy long context is expensive (d_model = %d, one layer)" % d_model)
    d_ff = int(3.5 * d_model)
    for n in (4_096, 32_768, 131_072, 1_048_576):
        score_bytes = n * n * 2                  # one head's n x n scores in BF16
        attn_flops = 4 * n * n * d_model         # QK^T (2n^2d) + scores x V (2n^2d)
        mlp_flops = 6 * n * d_model * d_ff       # SwiGLU: 3 matmuls of n x d x d_ff
        print(f"  n={n:>9,}: one head's score matrix {score_bytes / 2**30:8.2f} GiB | "
              f"attention FLOPs / MLP FLOPs = {attn_flops / mlp_flops:5.2f}")
    print(f"  Attention overtakes the MLP near n = 5.25 x d_model = {int(5.25 * d_model):,} tokens.")
    print("  FlashAttention never stores that matrix; it streams tiles through fast SRAM.")


def main() -> None:
    relative_position_check()
    wavelengths()
    extension_demo()
    kv_table()
    attention_cost()


if __name__ == "__main__":
    main()
