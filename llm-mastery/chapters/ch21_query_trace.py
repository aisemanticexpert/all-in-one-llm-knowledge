"""Chapter 21 - Life of a user query inside the LLM.

Follows ONE chat request through every stage a real server runs:

  messages -> chat template -> token ids -> PREFILL (one parallel pass, builds
  the KV cache) -> DECODE loop (one token per step, reads the cache) ->
  logits -> sampling -> detokenize -> stream to the client as SSE chunks.

It trains a tiny GPT (2 layers) for a few seconds on Python docstrings so the
probabilities are not random noise, then times prefill vs decode, with and
without the KV cache.

Run:   cd llm-mastery && python3 -m chapters.ch21_query_trace
       FAST=1 python3 -m chapters.ch21_query_trace     (shorter training)

On your own machine try the same trace with a real model, e.g.
    AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B")
and its tokenizer.apply_chat_template(messages, add_generation_prompt=True).
"""
from __future__ import annotations

import json
import os
import time
import warnings
from functools import lru_cache

os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never try to download anything

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import GPT2Config, GPT2LMHeadModel

from common.corpus import load_training_text

FAST = os.environ.get("FAST") == "1"
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
torch.manual_seed(0)
torch.set_num_threads(2)
warnings.filterwarnings("ignore")
TEXT_CHARS = 150_000                     # slice of the corpus used for tokenizer + training


# ---------------------------------------------------------------- tokenizer
@lru_cache(maxsize=1)
def build_tokenizer(vocab_size: int = 1000) -> Tokenizer:
    """Byte-level BPE trained on our offline corpus (same idea as GPT-2/Llama)."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([load_training_text(TEXT_CHARS)], trainer)
    return tok


@lru_cache(maxsize=1)
def corpus_ids() -> torch.Tensor:
    return torch.tensor(build_tokenizer().encode(load_training_text(TEXT_CHARS)).ids)


# ---------------------------------------------------------------- tiny model
def train_tiny(tok: Tokenizer, n_layer: int = 2, n_embd: int = 64, steps: int = 200,
               seq: int = 48, batch: int = 8, seed: int = 0) -> GPT2LMHeadModel:
    """Train a tiny GPT-2 on the corpus for `steps` steps (seconds on CPU)."""
    torch.manual_seed(seed)
    cfg = GPT2Config(vocab_size=tok.get_vocab_size(), n_positions=512, n_embd=n_embd,
                     n_layer=n_layer, n_head=4, bos_token_id=0, eos_token_id=0)
    model = GPT2LMHeadModel(cfg)
    ids = corpus_ids()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for step in range(steps):
        ix = torch.randint(0, len(ids) - seq - 1, (batch,))
        x = torch.stack([ids[i:i + seq] for i in ix])
        loss = model(input_ids=x, labels=x).loss       # labels are shifted inside
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    model.final_loss = loss.item()
    return model


# ---------------------------------------------------------------- 1. template
def chat_template(messages: list[dict], add_generation_prompt: bool = True) -> str:
    """ChatML, the format used by Qwen and many open models."""
    out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")


# ---------------------------------------------------------------- 3. sampling
def sample_next(logits: torch.Tensor, temperature: float = 0.8, top_p: float = 0.9) -> int:
    if temperature == 0:
        return int(logits.argmax())
    probs = torch.softmax(logits / temperature, dim=-1)
    sp, si = probs.sort(descending=True)
    keep = sp.cumsum(0) - sp < top_p                      # nucleus: smallest set >= top_p
    sp = sp * keep
    return int(si[torch.multinomial(sp / sp.sum(), 1)])


# ---------------------------------------------------------------- 4. decoding
@torch.no_grad()
def generate(model, ids: list[int], n_new: int, use_cache: bool = True, temperature: float = 0.8):
    """Yields (token_id, seconds_for_this_step). First step = prefill."""
    x = torch.tensor([ids])
    past = None
    for i in range(n_new):
        t0 = time.perf_counter()
        if use_cache and past is not None:              # only the NEW token goes in
            out = model(input_ids=x[:, -1:], cache=past, use_cache=True)
        else:                                              # no cache: re-read everything
            out = model(input_ids=x, use_cache=use_cache)
        past = out.cache if use_cache else None
        nxt = sample_next(out.logits[0, -1], temperature)
        x = torch.cat([x, torch.tensor([[nxt]])], dim=1)
        yield nxt, time.perf_counter() - t0


def kv_cache_bytes(layers: int, kv_heads: int, head_dim: int, tokens: int, bytes_per: int = 2) -> int:
    """2 (K and V) x layers x kv_heads x head_dim x tokens x bytes."""
    return 2 * layers * kv_heads * head_dim * tokens * bytes_per


def sse(chunk: str) -> str:
    """How an OpenAI-compatible server frames one streamed chunk."""
    return "data: " + json.dumps({"choices": [{"delta": {"content": chunk}}]}) + "\n\n"


def main():
    print("== Chapter 21: life of a query ==")
    tok = build_tokenizer()
    t0 = time.perf_counter()
    model = train_tiny(tok, steps=80 if FAST else 300)
    print(f"tiny GPT trained in {time.perf_counter() - t0:.1f}s, loss {model.final_loss:.2f}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")

    # 1) messages -> one string
    messages = [{"role": "system", "content": "You answer Python questions."},
                {"role": "user", "content": "Return the value of the object"}]
    prompt = chat_template(messages)
    print("\n[1] chat template:\n" + prompt)

    # 2) string -> token ids
    enc = tok.encode(prompt)
    print(f"[2] {len(enc.ids)} tokens. first 12 ids: {enc.ids[:12]}")
    print("    pieces:", enc.tokens[:12])

    # 3) prefill: one forward pass over all prompt tokens -> logits for the NEXT token
    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(input_ids=torch.tensor([enc.ids]), use_cache=True)
        prefill = time.perf_counter() - t0
    probs = torch.softmax(out.logits[0, -1], -1)
    top = probs.topk(5)
    print(f"\n[3] prefill of {len(enc.ids)} tokens took {prefill * 1000:.1f} ms")
    print("    top-5 next tokens:", [(tok.decode([int(i)]), round(float(p), 3))
                                       for p, i in zip(top.values, top.indices)])

    # 4) decode with and without the KV cache, on a longer (RAG-sized) prompt
    long_ids = corpus_ids()[:300].tolist()
    n = 60 if FAST else 150
    with_cache = [dt for _, dt in generate(model, long_ids, n, use_cache=True)]
    no_cache = [dt for _, dt in generate(model, long_ids, n, use_cache=False)]
    L = len(long_ids)
    pushed_cache = L + (n - 1)                       # prompt once, then 1 token per step
    pushed_none = sum(L + i for i in range(n))       # whole sequence every step
    print(f"\n[4] prompt {L} tokens, decode {n} tokens")
    print(f"    tokens pushed through the model: with cache {pushed_cache}, "
          f"without {pushed_none} ({pushed_none / pushed_cache:.0f}x more work)")
    print(f"    time with cache {sum(with_cache):.2f}s, without {sum(no_cache):.2f}s "
          f"({sum(no_cache) / sum(with_cache):.1f}x slower)")

    # 5) sample + detokenize + stream as server-sent events
    print("\n[5] streamed response (SSE frames):")
    for i, (tid, _) in enumerate(generate(model, enc.ids, 12, temperature=0.7)):
        print("   ", sse(tok.decode([tid])).strip())
    print("    data: [DONE]")

    cfg = model.config
    tiny = kv_cache_bytes(cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, 1, 4)
    big = kv_cache_bytes(126, 8, 128, 131_072)            # Llama 3 405B, BF16, GQA 8 kv heads
    print(f"\n[6] KV cache: tiny model {tiny} bytes/token; Llama-3-405B at 128K tokens "
          f"{big / 2**30:.0f} GiB per sequence")


if __name__ == "__main__":
    main()
