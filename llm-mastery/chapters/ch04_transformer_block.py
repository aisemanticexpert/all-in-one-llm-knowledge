"""Chapter 4b - One modern decoder block in PyTorch (Llama / Qwen style).

  x = x + Attention(RMSNorm(x))      # tokens exchange information
  x = x + SwiGLU_MLP(RMSNorm(x))     # each token is processed on its own

Includes grouped-query attention (GQA): many query heads share a few K/V
heads, which shrinks the KV cache. The main() prints every shape and the
parameter split, then compares KV-cache size for MHA vs GQA.
Run:  python -m chapters.ch04_transformer_block
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * g  - no mean subtraction, no bias."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.g, self.eps = nn.Parameter(torch.ones(d)), eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


class GQAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert n_heads % n_kv_heads == 0
        self.h, self.kv, self.dh = n_heads, n_kv_heads, d // n_heads
        self.wq = nn.Linear(d, n_heads * self.dh, bias=False)
        self.wk = nn.Linear(d, n_kv_heads * self.dh, bias=False)   # fewer K heads
        self.wv = nn.Linear(d, n_kv_heads * self.dh, bias=False)   # fewer V heads
        self.wo = nn.Linear(n_heads * self.dh, d, bias=False)

    def forward(self, x, verbose=False):
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.h, self.dh).transpose(1, 2)    # (B, h, T, dh)
        k = self.wk(x).view(B, T, self.kv, self.dh).transpose(1, 2)   # (B, kv, T, dh)
        v = self.wv(x).view(B, T, self.kv, self.dh).transpose(1, 2)
        rep = self.h // self.kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)  # share K/V
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if verbose:
            print(f"    q {tuple(q.shape)}  k/v stored {B, self.kv, T, self.dh} -> shared to {tuple(k.shape)}")
        return self.wo(out.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    """FFN(x) = W2( SiLU(x W1) * (x W3) )"""

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w1, self.w3 = nn.Linear(d, d_ff, bias=False), nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, d=64, n_heads=8, n_kv_heads=2, d_ff=172):
        super().__init__()
        self.n1, self.attn = RMSNorm(d), GQAttention(d, n_heads, n_kv_heads)
        self.n2, self.mlp = RMSNorm(d), SwiGLU(d, d_ff)

    def forward(self, x, verbose=False):
        x = x + self.attn(self.n1(x), verbose)        # residual 1
        x = x + self.mlp(self.n2(x))                  # residual 2
        return x


def kv_cache_bytes(layers, kv_heads, head_dim, tokens, bytes_per=2):
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per   # 2 = K and V


def main() -> None:
    blk = Block()
    x = torch.randn(1, 6, 64)                        # 1 sequence, 6 tokens, d_model 64
    print("== shape walk-through ==")
    print(f"  input  {tuple(x.shape)}")
    y = blk(x, verbose=True)
    print(f"  output {tuple(y.shape)}  (blocks are stackable: same shape in and out)")
    n_attn = sum(p.numel() for p in blk.attn.parameters())
    n_mlp = sum(p.numel() for p in blk.mlp.parameters())
    print(f"  params: attention {n_attn:,}  MLP {n_mlp:,}  -> MLP holds {n_mlp / (n_attn + n_mlp):.0%}")

    print("\n== why GQA: KV cache for one 128k-token request, Llama-3-405B-like shape ==")
    for name, kv in [("MHA (128 KV heads)", 128), ("GQA (8 KV heads)", 8)]:
        gb = kv_cache_bytes(126, kv, 128, 131_072) / 2 ** 30
        print(f"  {name:20s} {gb:8.1f} GiB in bf16")


if __name__ == "__main__":
    main()
