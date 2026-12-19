"""Chapter 10 - Mixture of Experts (MoE) layer with a top-k router.

What it teaches
  * A router (one linear layer) scores every expert for every token.
  * Only the top-k experts run for a token -> "active" params << "total" params.
  * Without a load-balancing loss the router collapses onto a few experts.
    The Switch-Transformer auxiliary loss  n_experts * sum_i(f_i * P_i)
    pushes the token share f_i and the router probability P_i toward uniform.

Run:  python3 -m chapters.ch10_moe        (FAST=1 for a shorter run)
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """A normal transformer MLP. Each expert is one of these."""

    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.up, self.down = nn.Linear(d, hidden), nn.Linear(hidden, d)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class MoELayer(nn.Module):
    def __init__(self, d: int = 32, hidden: int = 64, n_experts: int = 8, top_k: int = 2):
        super().__init__()
        self.n, self.k = n_experts, top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(Expert(d, hidden) for _ in range(n_experts))

    def forward(self, x):                       # x: (tokens, d)
        logits = self.router(x)                 # (tokens, n_experts)
        probs = logits.softmax(-1)
        top_p, top_i = probs.topk(self.k, dim=-1)        # pick k experts per token
        top_p = top_p / top_p.sum(-1, keepdim=True)      # renormalise their weights
        out = torch.zeros_like(x)
        for e in range(self.n):                 # run each expert only on its tokens
            rows, slot = (top_i == e).nonzero(as_tuple=True)
            if rows.numel():
                out[rows] += top_p[rows, slot, None] * self.experts[e](x[rows])
        # load-balancing loss (Switch Transformer)
        f = F.one_hot(top_i[:, 0], self.n).float().mean(0)   # share of tokens routed to e
        P = probs.mean(0)                                     # mean router prob for e
        aux = self.n * (f * P).sum()
        usage = torch.bincount(top_i.flatten(), minlength=self.n)
        return out, aux, usage


def count_params(layer: MoELayer) -> tuple[int, int]:
    per_expert = sum(p.numel() for p in layer.experts[0].parameters())
    router = sum(p.numel() for p in layer.router.parameters())
    total = router + per_expert * layer.n
    active = router + per_expert * layer.k
    return total, active


def train(aux_weight: float, steps: int, seed: int = 0):
    torch.manual_seed(seed)
    d = 32
    layer = MoELayer(d=d)
    head = nn.Linear(d, 4)
    opt = torch.optim.Adam(list(layer.parameters()) + list(head.parameters()), lr=3e-3)
    # toy task: classify which quadrant 4 noisy prototype vectors came from
    protos = torch.randn(4, d) * 2
    for _ in range(steps):
        y = torch.randint(0, 4, (256,))
        x = protos[y] + torch.randn(256, d)
        h, aux, usage = layer(x)
        loss = F.cross_entropy(head(h + x), y) + aux_weight * aux
        opt.zero_grad()
        loss.backward()
        opt.step()
    return loss.item(), usage


def main():
    steps = 60 if os.environ.get("FAST") else 250
    layer = MoELayer(d=4096 // 64, hidden=256, n_experts=8, top_k=2)
    total, active = count_params(layer)
    print(f"Toy layer: {total:,} total params, {active:,} active per token "
          f"({active / total:.0%})")
    print("Real models: DeepSeek-V3 671B total / 37B active (5.5%), "
          "Qwen3-235B-A22B (9.4%), Mixtral 8x7B 46.7B / 12.9B\n")

    for w in (0.0, 0.05):
        loss, usage = train(w, steps)
        share = (usage.float() / usage.sum()).tolist()
        print(f"aux_weight={w:<4}  final loss {loss:.3f}")
        print("   tokens per expert:", " ".join(f"{s:4.0%}" for s in share))
        print("   ideal is 12.5% each; collapse = a few experts get most tokens\n")


if __name__ == "__main__":
    main()
