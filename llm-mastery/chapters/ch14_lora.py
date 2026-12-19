"""Chapter 14 - LoRA from scratch, then the same thing with Hugging Face PEFT.

What you will see
  1. Why full fine-tuning is expensive (parameter + memory arithmetic).
  2. A LoRA layer written by hand: y = W x + (alpha/r) * B A x, with W frozen.
  3. Only A and B train (a tiny fraction of the weights) and the loss still drops.
  4. Merging: W' = W + (alpha/r) * B A gives the same outputs with zero extra latency.
  5. The PEFT version (LoraConfig + get_peft_model + merge_and_unload) on a tiny GPT-2.

Run:   python3 -m chapters.ch14_lora          (FAST=1 for a shorter run)
On a real GPU swap the tiny GPT-2 for e.g. "Qwen/Qwen3-0.6B" and add
BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4") for QLoRA.
"""
from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)
FAST = os.environ.get("FAST") == "1"


# ---------------------------------------------------------------- 1. the maths
def lora_params(d_out: int, d_in: int, r: int) -> int:
    """Trainable numbers for one adapted matrix: A is r x d_in, B is d_out x r."""
    return r * (d_in + d_out)


def memory_report():
    d = 4096
    full, lora = d * d, lora_params(d, d, 16)
    print(f"One 4096x4096 projection: full={full:,}  LoRA r=16={lora:,}  "
          f"({100 * lora / full:.2f}% of the weights)")
    # 8B model, full fine-tune with Adam in mixed precision ~ 16 bytes / param
    # (2 weights + 2 grads + 4 fp32 master + 8 Adam moments)
    print(f"8B full fine-tune with Adam ~ {8e9 * 16 / 1e9:.0f} GB of GPU memory"
          f" (before activations). QLoRA on 8B: ~6 GB (Unsloth table).")


# ------------------------------------------------------- 2. a hand-made LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():          # freeze the pretrained weight
            p.requires_grad = False
        self.r, self.scale = r, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))   # B = 0 -> no change at start
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout)
        self.merged = False

    def forward(self, x):
        y = self.base(x)
        if not self.merged:
            y = y + (self.drop(x) @ self.A.T @ self.B.T) * self.scale
        return y

    @torch.no_grad()
    def merge(self):
        """Fold the adapter into W: zero extra cost at inference."""
        self.base.weight += self.scale * (self.B @ self.A)
        self.merged = True


class TinyNet(nn.Module):
    """Stands in for a pretrained model: 3 linear layers."""

    def __init__(self, d=64, n_cls=4):
        super().__init__()
        self.l1, self.l2, self.out = nn.Linear(16, d), nn.Linear(d, d), nn.Linear(d, n_cls)

    def forward(self, x):
        return self.out(F.relu(self.l2(F.relu(self.l1(x)))))


def count(model):
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return train, total


def make_task(seed, n=2000):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 16, generator=g)
    Wt = torch.randn(16, 4, generator=g)
    return X, (X @ Wt).argmax(1)


def train(model, X, y, steps, lr):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(model(X), y)
        opt.zero_grad(); loss.backward(); opt.step()
    acc = (model(X).argmax(1) == y).float().mean().item()
    return loss.item(), acc


def scratch_demo():
    print("\n== LoRA from scratch ==")
    net = TinyNet()
    Xa, ya = make_task(1)                         # "pretraining" task
    print("pretrain  loss/acc:", [round(v, 3) for v in train(net, Xa, ya, 200, 1e-2)])
    Xb, yb = make_task(2)                         # new task = your new data
    print("new task before adapting acc:", round((net(Xb).argmax(1) == yb).float().mean().item(), 3))
    for name in ("l1", "l2", "out"):              # wrap every linear layer
        setattr(net, name, LoRALinear(getattr(net, name), r=4, alpha=8))
    tr, tot = count(net)
    print(f"trainable {tr:,} of {tot:,} params ({100 * tr / tot:.1f}%)")
    loss, acc = train(net, Xb, yb, 120 if FAST else 300, 1e-2)
    print(f"after LoRA  loss={loss:.3f} acc={acc:.3f}")
    before = net(Xb[:5])
    for m in (net.l1, net.l2, net.out):
        m.merge()
    after = net(Xb[:5])
    print("merged == unmerged outputs:", torch.allclose(before, after, atol=1e-5))


# ----------------------------------------------------------- 3. same with PEFT
def peft_demo():
    print("\n== LoRA with Hugging Face PEFT on a tiny GPT-2 ==")
    from peft import LoraConfig, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel
    from transformers.utils import logging as hf_logging
    from common.corpus import DOCS

    hf_logging.set_verbosity_error()
    cfg = GPT2Config(vocab_size=256, n_positions=64, n_embd=64, n_layer=2, n_head=4,
                     bos_token_id=0, eos_token_id=0)
    model = GPT2LMHeadModel(cfg)                  # random weights = our "base model"
    lcfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                      target_modules=["c_attn", "c_proj", "c_fc"],  # attention + MLP
                      fan_in_fan_out=True,                         # GPT-2 uses Conv1D
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()
    text = " ".join(d["text"] for d in DOCS).encode()          # bytes = token ids 0..255
    ids = torch.tensor(list(text[: 64 * 12])).view(12, 64)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for step in range(25 if FAST else 60):
        out = model(input_ids=ids, labels=ids)
        opt.zero_grad(); out.loss.backward(); opt.step()
        if step % 15 == 0:
            print(f"step {step:3d} loss {out.loss.item():.3f}")
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"final loss {out.loss.item():.3f}  (random base, so the drop is small;"
          f" the point is the mechanics). Adapter = {n * 4 / 1024:.0f} KB in fp32")
    model.eval()
    with torch.no_grad():
        a = model(input_ids=ids[:1]).logits
        merged = model.merge_and_unload()     # plain GPT2LMHeadModel again
        b = merged(input_ids=ids[:1]).logits
    print("merge_and_unload keeps outputs:", torch.allclose(a, b, atol=1e-4))


def main():
    memory_report()
    scratch_demo()
    peft_demo()


if __name__ == "__main__":
    main()
