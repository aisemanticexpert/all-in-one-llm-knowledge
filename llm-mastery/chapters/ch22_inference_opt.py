"""Chapter 22 - Making inference fast: quantization, KV cache, speculative decoding.

Three experiments on tiny GPTs you train in seconds (helpers from chapter 21):

1. Weight quantization. Store each weight in INT8 (or INT4 in groups of 32)
   instead of FP32, then measure memory saved, weight error and the change in
   validation loss. Decode is memory-bound, so fewer bytes per weight = faster.
2. KV cache. Same generation with and without the cache.
3. Speculative decoding. A 1-layer DRAFT model guesses k tokens, the bigger
   TARGET model checks all k in ONE forward pass. Each guess is accepted with
   probability min(1, p/q); on a rejection we resample from max(0, p - q).
   The output distribution is exactly the target's. We prove that two ways:
   greedy outputs are identical, and a Monte Carlo test matches p.

Run:  cd llm-mastery && python3 -m chapters.ch22_inference_opt   (FAST=1 for shorter)

Real tools: llama.cpp GGUF (Q4_K_M), AWQ/GPTQ checkpoints in vLLM,
vLLM `speculative_config={"method": "eagle", ...}` or n-gram speculation.
"""
from __future__ import annotations

import copy
import os
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import transformers

from chapters.ch21_query_trace import build_tokenizer, corpus_ids, generate, train_tiny

FAST = os.environ.get("FAST") == "1"
torch.manual_seed(0)
transformers.logging.set_verbosity_error()


# ------------------------------------------------------------- 1. quantization
def quantize_int8(w: torch.Tensor):
    """Symmetric per-output-column absmax: w ~= q * scale, q in [-127, 127]."""
    scale = w.abs().amax(dim=0, keepdim=True) / 127.0          # one scale per column
    q = torch.clamp((w / scale).round(), -127, 127).to(torch.int8)
    return q, scale


def quantize_int4_grouped(w: torch.Tensor, group: int = 32):
    """INT4 with one scale per group of 32 weights (the idea behind GGUF Q4 / AWQ)."""
    flat = w.reshape(-1, group)
    scale = flat.abs().amax(dim=1, keepdim=True) / 7.0
    q = torch.clamp((flat / scale).round(), -7, 7)
    return (q * scale).reshape(w.shape), scale


def outlier_demo(rows: int = 256, cols: int = 256):
    """Real LLM weights/activations have a few outlier channels. One scale for
    the whole tensor wastes most of the INT8 range on them; per-column or
    per-group scales keep the small weights precise."""
    g = torch.Generator().manual_seed(0)
    w = torch.randn(rows, cols, generator=g) * 0.02
    w[:, :4] *= 40                                    # 4 outlier columns
    def rel(deq):
        return ((deq - w).norm() / w.norm()).item() * 100
    s_t = w.abs().max() / 127                         # per-tensor scale
    per_tensor = torch.clamp((w / s_t).round(), -127, 127) * s_t
    q, s_c = quantize_int8(w)
    per_col = q.float() * s_c
    g4, _ = quantize_int4_grouped(w.T.contiguous())   # groups run along each column
    normal = w[:, 4:]
    def rel_normal(deq):                              # error on the 252 ordinary columns
        return ((deq[:, 4:] - normal).norm() / normal.norm()).item() * 100
    return [("INT8 one scale per tensor", rel(per_tensor), rel_normal(per_tensor)),
            ("INT8 one scale per column", rel(per_col), rel_normal(per_col)),
            ("INT4 one scale per 32 weights", rel(g4.T), rel_normal(g4.T))]


@torch.no_grad()
def val_loss(model, n_batches: int = 4, seq: int = 48) -> float:
    ids = corpus_ids()
    tail = ids[int(len(ids) * 0.9):]                  # held-out 10%
    g = torch.Generator().manual_seed(1)
    losses = []
    for _ in range(n_batches):
        ix = torch.randint(0, len(tail) - seq - 1, (8,), generator=g)
        x = torch.stack([tail[i:i + seq] for i in ix])
        losses.append(model(input_ids=x, labels=x).loss.item())
    return sum(losses) / len(losses)


@torch.no_grad()
def quantized_copy(model, mode: str):
    m = copy.deepcopy(model)
    err, n = 0.0, 0
    for name, p in m.named_parameters():
        if p.dim() == 2 and "wte" not in name and "wpe" not in name:   # matmul weights only
            if mode == "int8":
                q, s = quantize_int8(p.data)
                deq = q.float() * s
            else:
                deq, _ = quantize_int4_grouped(p.data)
            err += ((deq - p.data).norm() / p.data.norm()).item()
            n += 1
            p.data.copy_(deq)                                          # simulate: dequantize
    return m, err / n


@torch.no_grad()
def kl_vs(model_a, model_b, n: int = 64) -> float:
    """KL(a || b) of next-token distributions on held-out text: how much the
    quantized model's predictions moved. 0 = identical."""
    x = corpus_ids()[-n - 1:-1].unsqueeze(0)
    la = torch.log_softmax(model_a(input_ids=x).logits[0], -1)
    lb = torch.log_softmax(model_b(input_ids=x).logits[0], -1)
    return (la.exp() * (la - lb)).sum(-1).mean().item()


def bytes_of(model, bits: int) -> float:
    return sum(p.numel() for p in model.parameters()) * bits / 8 / 2**20


# ------------------------------------------------------------- 3. speculative
@torch.no_grad()
def probs_at(model, ids: list[int], temp: float) -> torch.Tensor:
    """Next-token distributions for every position of `ids` (one forward pass)."""
    logits = model(input_ids=torch.tensor([ids])).logits[0]
    return torch.softmax(logits / temp, -1) if temp > 0 else torch.nn.functional.one_hot(
        logits.argmax(-1), logits.shape[-1]).float()


@torch.no_grad()
def speculative_generate(target, draft, ids: list[int], n_new: int, k: int = 4, temp: float = 1.0):
    ids = list(ids)
    start, target_calls, proposed, accepted = len(ids), 0, 0, 0
    while len(ids) - start < n_new:
        # (a) draft proposes k tokens autoregressively (cheap model)
        guess, qs = [], []
        for _ in range(k):
            q = probs_at(draft, ids + guess, temp)[-1]
            t = int(torch.multinomial(q, 1)) if temp > 0 else int(q.argmax())
            guess.append(t)
            qs.append(q)
        # (b) target scores prompt + all k guesses in ONE pass
        p_all = probs_at(target, ids + guess, temp)
        target_calls += 1
        base = len(ids) - 1
        for i, t in enumerate(guess):
            p, q = p_all[base + i], qs[i]
            proposed += 1
            if torch.rand(()) < torch.clamp(p[t] / q[t], max=1.0):   # accept
                ids.append(t)
                accepted += 1
            else:                                                    # reject -> fix up
                resid = torch.clamp(p - q, min=0)
                resid = resid / resid.sum() if resid.sum() > 0 else p
                ids.append(int(torch.multinomial(resid, 1)))
                break
        else:                                         # all k accepted: one bonus token
            p = p_all[base + k]
            ids.append(int(torch.multinomial(p, 1)) if temp > 0 else int(p.argmax()))
    return ids[start:start + n_new], target_calls, accepted / max(proposed, 1)


def mc_check(p: torch.Tensor, q: torch.Tensor, trials: int = 200_000) -> tuple[float, float, float]:
    """Monte Carlo: speculative sampling of ONE token reproduces p (not q)."""
    x = torch.multinomial(q, trials, replacement=True)               # draft samples
    accept = torch.rand(trials) < torch.clamp(p[x] / q[x], max=1.0)
    resid = torch.clamp(p - q, min=0)
    resid = resid / resid.sum()
    fix = torch.multinomial(resid, trials, replacement=True)
    out = torch.where(accept, x, fix)
    emp = torch.bincount(out, minlength=len(p)).float() / trials
    tv_spec = 0.5 * (emp - p).abs().sum().item()                     # spec vs target
    tv_draft = 0.5 * (q - p).abs().sum().item()                      # draft alone vs target
    direct = torch.bincount(torch.multinomial(p, trials, replacement=True), minlength=len(p)).float() / trials
    tv_noise = 0.5 * (direct - p).abs().sum().item()                 # pure sampling noise
    return tv_spec, tv_draft, tv_noise


def main():
    print("== Chapter 22: inference optimisation ==")
    tok = build_tokenizer()
    steps = 60 if FAST else 200
    target = train_tiny(tok, n_layer=2, n_embd=64, steps=steps, seed=0)
    draft = train_tiny(tok, n_layer=1, n_embd=32, steps=steps, seed=1)
    print(f"target {sum(p.numel() for p in target.parameters())/1e3:.0f}K params, "
          f"draft {sum(p.numel() for p in draft.parameters())/1e3:.0f}K params")

    # 1. quantization
    print("\n[1] weight quantization (matmul weights)")
    base = val_loss(target)
    print(f"    FP32  {bytes_of(target, 32):5.2f} MiB  val loss {base:.4f}")
    for mode, bits in (("int8", 8), ("int4", 4)):
        qm, rel = quantized_copy(target, mode)
        print(f"    {mode.upper():5} {bytes_of(target, bits):5.2f} MiB  val loss {val_loss(qm):.4f}"
              f"  weight error {100 * rel:4.1f}%  KL vs FP32 {kl_vs(target, qm):.5f}")

    print("    weight matrix with 4 outlier columns -> relative error (all / ordinary columns):")
    for label, e_all, e_norm in outlier_demo():
        print(f"      {label:30} {e_all:5.2f}% / {e_norm:5.2f}%")

    # 2. KV cache: count the work (timing on a shared CPU is noisy; ch21 times it)
    L, n = 2000, 500
    with_cache = L + n - 1
    without = sum(L + i for i in range(n))
    params = sum(p.numel() for p in target.parameters())
    print(f"\n[2] KV cache, {L}-token prompt + {n} new tokens:")
    print(f"    token-passes with cache {with_cache:,}  without {without:,}  "
          f"({without / with_cache:.0f}x)  ~{2 * params * without / 1e9:.0f} vs "
          f"{2 * params * with_cache / 1e9:.1f} GFLOPs for this tiny model")

    # 3. speculative decoding
    ctx = corpus_ids()[1000:1040].tolist()
    n_new = 24 if FAST else 48
    plain = [t for t, _ in generate(target, ctx, n_new, use_cache=True, temperature=0)]
    spec, calls, _ = speculative_generate(target, draft, ctx, n_new, k=4, temp=0)
    print(f"\n[3] greedy: speculative output identical to target? {plain == spec}  "
          f"target calls {calls} instead of {n_new}")
    torch.manual_seed(0)
    _, calls, acc = speculative_generate(target, draft, ctx, n_new, k=4, temp=1.0)
    print(f"    sampling T=1: acceptance rate {acc:.0%}, {n_new / calls:.2f} tokens per target call")
    p = probs_at(target, ctx, 1.0)[-1]
    q = probs_at(draft, ctx, 1.0)[-1]
    tv_spec, tv_draft, tv_noise = mc_check(p, q)
    print(f"    Monte Carlo, 200k draws (total variation distance to the target p):")
    print(f"      speculative {tv_spec:.3f} | plain sampling from p {tv_noise:.3f} (noise floor)"
          f" | draft alone {tv_draft:.3f}")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"\n(done in {time.perf_counter() - t0:.0f}s)")
