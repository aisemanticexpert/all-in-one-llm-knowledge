"""Chapter 2 - Tokenization: byte-pair encoding (BPE) from scratch, then for real.

Part A: the BPE algorithm in ~30 lines on a toy corpus, printing each merge.
Part B: train a byte-level BPE (the GPT-2 / Llama 3 / Qwen3 family of
        tokenizers) with Hugging Face `tokenizers` on ~650k chars of English,
        then look at ids, round-trip decoding and compression (chars/token).

On your own machine you can load a production tokenizer the same way:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")   # vocab 151,669
Run:  python -m chapters.ch02_bpe_tokenizer
"""
from __future__ import annotations

import os
from collections import Counter

from common.corpus import load_training_text

FAST = os.environ.get("FAST") == "1"


# ---------------- Part A: BPE from scratch ----------------
def get_pair_counts(words: dict[tuple[str, ...], int]) -> Counter:
    """Count adjacent symbol pairs, weighted by how often each word occurs."""
    pairs: Counter = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs


def merge(words: dict[tuple[str, ...], int], pair: tuple[str, str]) -> dict[tuple[str, ...], int]:
    """Replace every occurrence of `pair` with one new joined symbol."""
    out = {}
    for symbols, freq in words.items():
        new, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                new.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                new.append(symbols[i])
                i += 1
        out[tuple(new)] = freq
    return out


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    # start: every word is a sequence of characters, '_' marks the word end
    words = Counter(tuple(w) + ("_",) for w in corpus.split())
    words = dict(words)
    merges = []
    for step in range(num_merges):
        pairs = get_pair_counts(words)
        if not pairs:
            break
        best, count = pairs.most_common(1)[0]
        words = merge(words, best)
        merges.append(best)
        print(f"  merge {step + 1:2d}: {best[0]!r:>7} + {best[1]!r:<6} (seen {count}x)"
              f"  -> words now: {[' '.join(w) for w in list(words)[:3]]}")
    return merges


def encode_bpe(word: str, merges: list[tuple[str, str]]) -> list[str]:
    """Encoding = replay the learned merges, in the order they were learned."""
    symbols = list(word) + ["_"]
    for pair in merges:
        i, out = 0, []
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        symbols = out
    return symbols


# ---------------- Part B: a real byte-level BPE ----------------
def train_byte_level(text: str, vocab_size: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # 256 byte alphabet
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["<|endoftext|>"], show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator([text], trainer=trainer)
    return tok


def main() -> None:
    print("== Part A: BPE from scratch ==")
    corpus = "low low low low low lower lower newest newest newest newest newest newest widest widest widest"
    merges = train_bpe(corpus, num_merges=8)
    for w in ["lowest", "newer", "wider"]:
        print(f"  encode {w!r:9} -> {encode_bpe(w, merges)}   (unseen word, still encodable)")

    print("\n== Part B: byte-level BPE on real English ==")
    text = load_training_text(150_000 if FAST else 650_000)
    sample = "The claim was filed under policy HO-3; flood damage is excluded. Ünïcødé 🙂 works too."
    for vs in ([500, 2000] if FAST else [500, 2000, 8000]):
        tok = train_byte_level(text, vs)
        enc = tok.encode(text[:50_000])
        print(f"  vocab {vs:5d}: {50_000 / len(enc.ids):.2f} chars/token on held text")
    enc = tok.encode(sample)
    print("  tokens :", enc.tokens[:18], "...")
    print("  ids    :", enc.ids[:18], "...")
    back = tok.decode(enc.ids)
    print("  round-trip exact:", back == sample)
    print("  bigger vocab -> fewer tokens per text -> cheaper and more text fits the context window,")
    print("  but a bigger embedding table (vocab x d_model) and output layer.")


if __name__ == "__main__":
    main()
