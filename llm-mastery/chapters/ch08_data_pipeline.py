"""Chapter 8 - A pretraining data pipeline in miniature.

Real pipelines (FineWeb, Llama 3, Qwen3) do these steps over billions of web
pages. Here we do the same steps over a few hundred "pages":

  1. normalise text (Unicode NFKC, whitespace)
  2. language check (cheap English heuristic; real ones use fastText lid)
  3. quality filters (Gopher/C4 style heuristics)
  4. near-duplicate removal with MinHash + LSH (FineWeb: 5-grams, 14 bands x 8 rows)
  5. pack documents into fixed-length training sequences with an EOS token

Run:  python -m chapters.ch08_data_pipeline
"""
from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import defaultdict

from common.corpus import load_training_text

STOP = {"the", "be", "to", "of", "and", "that", "have", "with", "this", "is", "a", "in", "for", "it"}


# 1 ---------------------------------------------------------------- clean
def normalise(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)          # full-width chars, ligatures -> plain
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


# 2 ------------------------------------------------------------- language
def looks_english(t: str) -> bool:
    words = re.findall(r"[a-zA-Z']+", t.lower())
    if not words:
        return False
    ascii_share = sum(c.isascii() for c in t) / len(t)
    return ascii_share > 0.9 and sum(w in STOP for w in words) >= 2


# 3 -------------------------------------------------------------- quality
def quality_reasons(t: str) -> list[str]:
    """Return why a page fails (empty list = keep). Thresholds follow Gopher-style rules."""
    words = t.split()
    r = []
    if not 50 <= len(words) <= 100_000:
        r.append("word count")
    mean_len = sum(map(len, words)) / max(1, len(words))
    if not 3 <= mean_len <= 10:
        r.append("mean word length")
    sym = sum(t.count(s) for s in ("#", "...", "{", "}")) / max(1, len(words))
    if sym > 0.1:
        r.append("symbol ratio")
    lines = [l for l in t.splitlines() if l.strip()]
    if lines and len(set(lines)) / len(lines) < 0.7:
        r.append("repeated lines")
    alpha = sum(any(c.isalpha() for c in w) for w in words) / max(1, len(words))
    if alpha < 0.8:
        r.append("too few alphabetic words")
    return r


# 4 --------------------------------------------------------------- MinHash
def shingles(t: str, n: int = 5) -> set[str]:
    w = re.findall(r"\w+", t.lower())
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def minhash(sh: set[str], num_perm: int = 112) -> list[int]:
    """Signature = for each of num_perm hash functions, the minimum hash over all shingles.
    P(two signatures agree at a slot) = Jaccard similarity of the shingle sets."""
    sig = []
    for seed in range(num_perm):
        salt = seed.to_bytes(2, "little")
        sig.append(min(int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8, salt=salt).digest(), "little")
                       for s in sh))
    return sig


def lsh_candidates(sigs: dict[int, list[int]], bands: int = 14, rows: int = 8) -> set[tuple[int, int]]:
    """Split each signature into bands; documents sharing any whole band become candidate pairs."""
    pairs = set()
    for b in range(bands):
        buckets = defaultdict(list)
        for doc, sig in sigs.items():
            buckets[tuple(sig[b * rows:(b + 1) * rows])].append(doc)
        for docs in buckets.values():
            for i in range(len(docs)):
                for j in range(i + 1, len(docs)):
                    pairs.add((docs[i], docs[j]))
    return pairs


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


# 5 --------------------------------------------------------------- packing
def pack(token_lists: list[list[int]], seq_len: int, eos: int) -> list[list[int]]:
    """Concatenate docs separated by EOS, cut into equal blocks. No padding wasted."""
    stream = [t for doc in token_lists for t in doc + [eos]]
    return [stream[i:i + seq_len] for i in range(0, len(stream) - seq_len + 1, seq_len)]


def make_web_pages(n: int = 300) -> list[str]:
    """Fake crawl: real English paragraphs + near-duplicates + junk pages."""
    text = load_training_text(400_000)
    paras = [p for p in text.split("\n\n") if len(p.split()) > 60]
    rnd = random.Random(0)
    pages = rnd.sample(paras, min(n, len(paras)))
    dups = [p.replace("the", "a", 1) + " Read more." for p in rnd.sample(pages, 30)]   # near-dups
    junk = ["BUY NOW!!! " * 40,
            "# # # { } " * 30,
            "\n".join(["Home | About | Contact"] * 25),
            "Lorem ipsum dolor sit amet " * 2,
            "Ｆｕｌｌ ｗｉｄｔｈ text is normalised by NFKC before filtering. " * 12,
            "Dieser Text ist auf Deutsch und wird vom Sprachfilter entfernt. " * 15]
    return pages + dups + junk


def main() -> None:
    pages = make_web_pages()
    print(f"crawled pages: {len(pages)}")
    pages = [normalise(p) for p in pages]
    print("after NFKC  :", pages[-2][:42])

    eng = [p for p in pages if looks_english(p)]
    print(f"language    : kept {len(eng)} / {len(pages)}")

    good, why = [], defaultdict(int)
    for p in eng:
        r = quality_reasons(p)
        if r:
            for x in r:
                why[x] += 1
        else:
            good.append(p)
    print(f"quality     : kept {len(good)} / {len(eng)}  dropped for {dict(why)}")

    sh = {i: shingles(p) for i, p in enumerate(good)}
    sigs = {i: minhash(s) for i, s in sh.items()}
    cands = lsh_candidates(sigs)
    dup = {j for i, j in cands if jaccard(sh[i], sh[j]) > 0.75}
    deduped = [p for i, p in enumerate(good) if i not in dup]
    if cands:
        i, j = sorted(cands)[0]
        est = sum(a == b for a, b in zip(sigs[i], sigs[j])) / len(sigs[i])
        print(f"minhash     : example pair est. Jaccard {est:.2f} vs true {jaccard(sh[i], sh[j]):.2f}")
    print(f"dedup       : {len(cands)} candidate pairs -> removed {len(dup)} near-duplicates, "
          f"{len(deduped)} pages left")

    # pack with a trivial byte "tokenizer" (ids 0-255, EOS = 256)
    toks = [list(p.encode("utf-8")) for p in deduped]
    blocks = pack(toks, seq_len=1024, eos=256)
    total = sum(len(t) + 1 for t in toks)
    print(f"packing     : {total:,} tokens -> {len(blocks)} sequences of 1,024 "
          f"(waste {100 * (total - len(blocks) * 1024) / total:.1f}%)")


if __name__ == "__main__":
    main()
