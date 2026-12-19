"""Chapter 12 - Continued pretraining (domain adaptation) and catastrophic forgetting.

What it teaches
  1. "Pretrain" a tiny GPT on general English (stdlib docstrings).
  2. Continue training it on a small insurance corpus two ways:
       a) domain text only            -> domain perplexity drops, general perplexity rises (forgetting)
       b) domain text + 30% replay    -> domain perplexity drops, general mostly kept
  3. Learning-rate re-warm then cosine re-decay, the schedule used for CPT.
  Same objective as pretraining: next-token prediction on raw text. No labels.

On a real GPU you would do the same with e.g. Qwen/Qwen3-0.6B and billions of tokens.

Run:  python3 -m chapters.ch12_continued_pretraining   (FAST=1 for a shorter run)
"""
from __future__ import annotations

import math
import os
import random

import torch
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from transformers import GPT2Config, GPT2LMHeadModel

from common.corpus import DOCS, load_training_text

FAST = bool(os.environ.get("FAST"))
CTX = 64
torch.set_num_threads(1)   # tiny models train faster on one thread (no thread contention)
torch.manual_seed(0)
random.seed(0)


def build_tokenizer(texts: list[str], vocab: int = 1500) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=vocab, min_frequency=2,
                                                        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return tok


def to_ids(tok: Tokenizer, text: str) -> torch.Tensor:
    return torch.tensor(tok.encode(text).ids, dtype=torch.long)


def batch(ids: torch.Tensor, bs: int = 16) -> torch.Tensor:
    """bs random windows of CTX tokens. The HF model shifts labels by one inside."""
    ix = torch.randint(0, len(ids) - CTX, (bs,))
    return torch.stack([ids[i:i + CTX] for i in ix])


def insurance_corpus(n: int = 900, seed: int = 1) -> str:
    """A synthetic 'domain' corpus: real DOCS text plus templated insurance sentences.
    In real life this is your raw domain text (policy wordings, claim notes, manuals)."""
    rnd = random.Random(seed)
    peril = ["fire", "flood", "hail", "windstorm", "theft", "water damage", "collision", "lightning"]
    cov = ["Coverage A dwelling", "Coverage C personal property", "bodily injury liability",
           "property damage liability", "loss of use", "medical payments"]
    obj = ["the insured dwelling", "the scheduled vehicle", "the warehouse", "the rental unit"]
    tmpl = [
        "The adjuster confirmed that {p} is a covered peril under {c} for {o}.",
        "A deductible of {d} dollars applies per occurrence before {c} pays.",
        "The claimant reported {p} to {o}; the first notice of loss was filed on day {n}.",
        "Reserve for the {p} claim was raised to {d} dollars after inspection of {o}.",
        "Subrogation against the responsible party recovered {d} dollars of the {p} loss.",
        "The policy excludes {p} unless an endorsement adds it to {c}.",
        "Incurred loss on the {p} claim equals paid loss plus the outstanding reserve.",
    ]
    out = [d["text"] for d in DOCS if d["id"].startswith(("pol", "clm"))]
    for _ in range(n):
        out.append(rnd.choice(tmpl).format(p=rnd.choice(peril), c=rnd.choice(cov), o=rnd.choice(obj),
                                            d=rnd.choice([500, 1000, 2500, 8000, 12500]), n=rnd.randint(1, 30)))
    return " ".join(out)


@torch.no_grad()
def perplexity(model, ids: torch.Tensor, n: int = 12) -> float:
    model.eval()
    losses = []
    for _ in range(n):
        x = batch(ids, 8)
        losses.append(model(x, labels=x).loss.item())   # HF shifts labels by one inside
    model.train()
    return math.exp(sum(losses) / len(losses))


def lr_at(step: int, total: int, peak: float, warm: int) -> float:
    """Re-warm linearly, then cosine decay to 10% of peak."""
    if step < warm:
        return peak * (step + 1) / warm
    p = (step - warm) / max(1, total - warm)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def train(model, sources: list[tuple[torch.Tensor, float]], steps: int, peak: float, warm: int):
    """sources = [(token_ids, mixing_weight), ...]: each batch is drawn from one source by weight."""
    opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=0.01)
    ws = [w for _, w in sources]
    for s in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(s, steps, peak, warm)
        ids = random.choices([d for d, _ in sources], weights=ws)[0]
        x = batch(ids)
        loss = model(x, labels=x).loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def main():
    general = load_training_text(300_000 if FAST else 600_000)
    domain = insurance_corpus()
    split = int(len(general) * 0.9)
    dsplit = int(len(domain) * 0.85)
    tok = build_tokenizer([general[:split]])                  # base tokenizer never saw insurance text
    g_train, g_test = to_ids(tok, general[:split]), to_ids(tok, general[split:])
    d_train, d_test = to_ids(tok, domain[:dsplit]), to_ids(tok, domain[dsplit:])
    print(f"general {len(g_train):,} train tokens | insurance {len(d_train):,} train tokens | "
          f"vocab {tok.get_vocab_size()}")

    cfg = GPT2Config(vocab_size=tok.get_vocab_size(), n_positions=CTX, n_embd=64, n_layer=2, n_head=2,
                     bos_token_id=0, eos_token_id=0)
    base = GPT2LMHeadModel(cfg)
    print(f"tiny GPT: {sum(p.numel() for p in base.parameters()) / 1e6:.2f}M params")

    steps_pre, steps_cpt = (200, 100) if FAST else (400, 160)
    train(base, [(g_train, 1.0)], steps_pre, peak=3e-3, warm=30)
    print("\nPerplexity (lower = better)        general   insurance")
    print(f"base model after pretraining      {perplexity(base, g_test):8.1f} {perplexity(base, d_test):10.1f}")

    state = {k: v.clone() for k, v in base.state_dict().items()}
    for name, mix in (("CPT domain only", [(d_train, 1.0)]),
                      ("CPT + 30% replay", [(d_train, 0.7), (g_train, 0.3)])):
        m = GPT2LMHeadModel(cfg)
        m.load_state_dict(state)
        train(m, mix, steps_cpt, peak=1e-3, warm=20)          # lower peak LR than pretraining
        print(f"{name:<33} {perplexity(m, g_test):8.1f} {perplexity(m, d_test):10.1f}")
    print("\nRead it: both runs learn insurance text; the replay run forgets less general English.")
    print("(Perplexity is measured on held-out text of each kind. Real CPT uses 1e8-1e11 tokens.)")


if __name__ == "__main__":
    main()
