"""Chapter 7 - Build and train a tiny GPT from scratch (PyTorch, CPU).

Same ingredients as GPT-2 / Llama, just tiny:
  token + position embeddings -> N x [pre-norm, causal self-attention,
  pre-norm, MLP, residuals] -> final norm -> linear head -> logits.
Training = next-token prediction with cross-entropy (teacher forcing).

Data: ~650k characters of English from Python's own docstrings
(common/corpus.py), character-level so there is no tokenizer to train.

Run:  python -m chapters.ch07_tiny_gpt            (~2-3 minutes on 2 CPU cores)
      FAST=1 python -m chapters.ch07_tiny_gpt     (a few seconds)
On a GPU, raise n_layer/n_embd/block_size/steps and it becomes nanoGPT.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.corpus import load_training_text

torch.manual_seed(1337)
torch.set_num_threads(min(4, os.cpu_count() or 1))
FAST = os.environ.get("FAST") == "1"


# ------------------------------------------------------------------ data ---
class CharData:
    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        ids = torch.tensor([self.stoi[c] for c in text], dtype=torch.long)
        n = int(0.9 * len(ids))
        self.train, self.val = ids[:n], ids[n:]

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)

    def batch(self, split: str, B: int, T: int):
        data = self.train if split == "train" else self.val
        ix = torch.randint(len(data) - T - 1, (B,))
        x = torch.stack([data[i:i + T] for i in ix])          # inputs
        y = torch.stack([data[i + 1:i + T + 1] for i in ix])  # same text shifted by one
        return x, y


# ----------------------------------------------------------------- model ---
@dataclass
class Config:
    vocab_size: int
    block_size: int = 128   # context window of this model
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.0


class CausalSelfAttention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n_head = c.n_head
        self.qkv = nn.Linear(c.n_embd, 3 * c.n_embd, bias=False)   # Q, K, V in one matmul
        self.proj = nn.Linear(c.n_embd, c.n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, heads, T, head_dim)
        q, k, v = (t.view(B, T, self.n_head, -1).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # softmax(QK^T/sqrt(d) + mask) V
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.up = nn.Linear(c.n_embd, 4 * c.n_embd, bias=False)
        self.down = nn.Linear(4 * c.n_embd, c.n_embd, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c.n_embd), CausalSelfAttention(c)
        self.ln2, self.mlp = nn.LayerNorm(c.n_embd), MLP(c)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # pre-norm + residual
        x = x + self.mlp(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.tok = nn.Embedding(c.vocab_size, c.n_embd)
        self.pos = nn.Embedding(c.block_size, c.n_embd)   # learned absolute positions (GPT-2 style)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.ln_f = nn.LayerNorm(c.n_embd)
        self.head = nn.Linear(c.n_embd, c.vocab_size, bias=False)
        self.head.weight = self.tok.weight                  # weight tying, as in GPT-2
        self.apply(self._init)                              # small random weights, GPT-2 style

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln_f(x))                      # (B, T, vocab)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new: int, temperature: float = 0.8, top_k: int = 20):
        for _ in range(max_new):
            ctx = idx[:, -self.c.block_size:]            # crop to the context window
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature       # only the last position matters
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx


# -------------------------------------------------------------- training ---
@torch.no_grad()
def estimate_loss(model, data, B, T, iters=5):
    model.eval()
    out = {}
    for split in ("train", "val"):
        out[split] = sum(model(*data.batch(split, B, T))[1].item() for _ in range(iters)) / iters
    model.train()
    return out


def main() -> None:
    data = CharData(load_training_text(300_000 if FAST else 650_000))
    cfg = Config(vocab_size=len(data.chars), n_layer=2 if FAST else 4, block_size=64 if FAST else 128)
    model = TinyGPT(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"vocab={cfg.vocab_size} chars | params={n_params / 1e6:.2f}M | context={cfg.block_size}")
    print(f"loss of a uniform guess = ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.2f}")

    steps, B, lr = (80, 16, 3e-3) if FAST else (300, 16, 3e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for step in range(steps + 1):
        if step % (20 if FAST else 50) == 0:
            l = estimate_loss(model, data, B, cfg.block_size)
            print(f"step {step:4d} | train {l['train']:.3f} | val {l['val']:.3f} | {time.time() - t0:5.1f}s")
        if step == steps:
            break
        x, y = data.batch("train", B, cfg.block_size)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()                                    # gradients of loss w.r.t. every weight
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    prompt = "Return the "
    out = model.generate(torch.tensor([data.encode(prompt)]), max_new=160)
    print("\nsample:\n" + data.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
