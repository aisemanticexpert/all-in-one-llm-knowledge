"""Chapter 29 - Hallucination guards you can run.

Four defences, smallest first:
  1. Grounded prompt: numbered sources, cite every sentence, "I don't know" path.
  2. Abstain gate: if the best retrieval score is weak, do not answer at all.
  3. Citation checker: every sentence must cite a source AND share enough
     content words with it. Unsupported sentences are flagged or removed.
  4. Self-consistency: ask N times (temperature > 0), vote, use agreement as
     confidence.  5. Chain-of-Verification: draft -> plan checks -> answer the
     checks independently -> rewrite.

Run:  python3 -m chapters.ch29_hallucination_guard
Uses the mock LLM offline; set LLM_PROVIDER/LLM_MODEL to try a real model.
"""
from __future__ import annotations

import random
import re
from collections import Counter

import numpy as np

from common.corpus import DOCS
from common.embeddings import HashEmbedder
from common.llm import MockLLM, get_llm

EMB = HashEmbedder(384)
STOP = set("a an the of to for is in on and or what does do how which it by be with as at from this that are "
           "was were i my your our".split())
IDK = "I don't know based on the provided documents."

GROUNDED = """You answer using ONLY the numbered sources.
Rules: cite every sentence like [2]. If the sources do not
contain the answer, reply exactly: {idk}

Context:
{sources}

Question: {question}"""


def content(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}


def retrieve(q: str, k: int = 3):
    v = EMB.encode([d["text"] for d in DOCS]) @ EMB.encode(q)
    top = np.argsort(-v)[:k]
    return [(DOCS[i], float(v[i])) for i in top]


def build_prompt(q: str, hits) -> str:
    src = "\n".join(f"[{n}] {d['text']}" for n, (d, _) in enumerate(hits, 1))
    return GROUNDED.format(idk=IDK, sources=src, question=q)


def check_citations(answer: str, hits, min_support: float = 0.5) -> list[dict]:
    """Return one verdict per sentence: ok / no-citation / unsupported."""
    out = []
    for s in re.split(r"(?<=[.!?])\s+", answer.strip()):
        if not s or IDK in s:
            continue
        ids = [int(x) for x in re.findall(r"\[(\d+)\]", s)]
        claim = content(re.sub(r"\[\d+\]", "", s))
        if not ids:
            out.append({"sentence": s, "verdict": "no-citation", "support": 0.0})
            continue
        nums = set(re.findall(r"\d[\d,]*", s.replace("[", " [")) ) - {str(i) for i in ids}
        best = 0.0
        for i in ids:
            if not 0 < i <= len(hits):
                continue
            src = hits[i - 1][0]["text"]
            sup = len(claim & content(src)) / (len(claim) + 1e-9)
            if any(n not in src for n in nums):   # a number the source never states
                sup = min(sup, 0.2)
            best = max(best, sup)
        out.append({"sentence": s, "verdict": "ok" if best >= min_support else "unsupported",
                    "support": round(best, 2)})
    return out


def self_consistency(sample_fn, n: int = 7, min_agree: float = 0.6):
    votes = Counter(sample_fn() for _ in range(n))
    answer, c = votes.most_common(1)[0]
    conf = c / n
    return (answer if conf >= min_agree else IDK), conf, dict(votes)


def chain_of_verification(question: str, draft: str, verify_fn) -> tuple[str, list]:
    # step 2: plan one check per claim in the draft
    claims = [s for s in re.split(r"(?<=[.!?])\s+", draft) if s]
    checks = [(c, verify_fn(c)) for c in claims]  # step 3: answered WITHOUT seeing the draft
    kept = [c for c, ok in checks if ok]           # step 4: keep only verified claims
    return (" ".join(kept) or IDK), checks


def main():
    rng = random.Random(7)
    q = "What is the hurricane deductible for a 400,000 dollar dwelling limit?"
    hits = retrieve(q)
    print("Q:", q)
    for n, (d, s) in enumerate(hits, 1):
        print(f"  [{n}] {d['id']} score={s:.2f}")

    # 1 + 2: abstain gate on weak retrieval
    for question in [q, "Who won the 1998 chess olympiad?"]:
        best = retrieve(question)[0][1]
        print(f"\nAbstain gate for {question[:45]!r}: best score {best:.2f} ->",
              "answer" if best >= 0.45 else "ABSTAIN: " + IDK)

    # 3: citation checker on a good and a bad answer
    good = "The hurricane deductible is usually 2 percent of the Coverage A limit [1]. " \
           "For a 400,000 dollar dwelling limit it is 8,000 dollars [1]."
    bad = "The hurricane deductible is 5,000 dollars flat in every state [1]. It never applies to condos."
    for name, ans in (("good", good), ("bad", bad)):
        print(f"\nCitation check ({name} answer):")
        for v in check_citations(ans, hits):
            print(f"  {v['verdict']:<12} support={v['support']:<5} {v['sentence'][:60]}")

    llm = get_llm()
    if isinstance(llm, MockLLM):   # offline: replay a typical grounded reply
        llm = MockLLM(rules={"hurricane deductible": "For a 400,000 dollar dwelling limit the "
                                                     "hurricane deductible is 8,000 dollars [1]."})
        print("\nGrounded prompt sent to the model (first lines):")
        print("  " + "\n  ".join(build_prompt(q, hits).splitlines()[:6]))
    ans = llm.complete(build_prompt(q, hits))
    print("Model answer:", ans)
    print("  checker:", [v["verdict"] for v in check_citations(ans, hits)] or ["abstained"])

    # 4: self-consistency: a model that knows (70% right) vs one that guesses (35%)
    for p_right in (0.7, 0.35):
        def sampler():
            return "8,000 dollars" if rng.random() < p_right else rng.choice(
                ["4,000 dollars", "1,000 dollars", "2 percent"])
        ans, conf, votes = self_consistency(sampler)
        print(f"\nSelf-consistency, p(right)={p_right}: {votes}\n  -> {ans!r} (agreement {conf:.0%})")

    # 5: Chain-of-Verification: the draft has one true and one invented claim
    draft = "The hurricane deductible is 2 percent of the dwelling limit. It also covers flood damage."
    def verify(claim):  # independent check against retrieved evidence
        ev = retrieve(claim, 1)[0][0]["text"]
        c = content(claim)
        overlap = len(c & content(ev)) / (len(c) + 1e-9)
        contradicted = "flood" in c and "excluded" in ev.lower()
        return overlap >= 0.5 and not contradicted
    final, checks = chain_of_verification(q, draft, verify)
    print("\nChain-of-Verification:")
    for c, ok in checks:
        print(f"  {'KEEP' if ok else 'DROP'}  {c}")
    print("  final:", final)

    # abstention-aware scoring: a confident wrong answer must cost more than "I don't know"
    t = 0.75
    print(f"\nScoring at confidence target t={t}: correct +1, IDK 0, wrong -{t / (1 - t):.0f}")


if __name__ == "__main__":
    main()
