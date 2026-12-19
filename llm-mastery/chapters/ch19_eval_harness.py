"""Chapter 19 - Evaluating models: the four tools you will use every week.

1. exact match + token F1     (SQuAD-style scoring for short answers)
2. pass@k                     (unbiased estimator from the Codex paper, used for code)
3. pairwise LLM-as-judge      (with position swap to cancel position bias)
4. contamination check        (n-gram overlap between eval items and training text)

Run:  cd llm-mastery && python3 -m chapters.ch19_eval_harness
"""
from __future__ import annotations

import random
import re
import string
from collections import Counter
from math import comb

from common.corpus import QA, load_training_text


# ------------------------------------------------------------------ 1. EM / F1
def normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


# ------------------------------------------------------------------ 2. pass@k
def pass_at_k(n: int, c: int, k: int) -> float:
    """n samples generated, c of them passed the tests. Probability that at
    least one of k randomly chosen samples passes = 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def fake_code_model(rng: random.Random):
    """Stands in for an LLM writing `add(a, b)`. Right 30% of the time."""
    options = ["return a + b", "return a - b", "return a * b", "return b"]
    return rng.choices(options, weights=[3, 3, 2, 2])[0]


def run_tests(body: str) -> bool:
    ns: dict = {}
    exec(f"def add(a, b):\n    {body}", ns)               # sandbox this in real life!
    return all(ns["add"](a, b) == a + b for a, b in [(1, 2), (5, 5), (0, 7)])


# ------------------------------------------------------------------ 3. judge
def biased_judge(question: str, first: str, second: str) -> str:
    """A deliberately biased judge, like real ones: it likes the FIRST answer
    and LONGER answers. Returns 'A' (first) or 'B' (second).
    Swap for common.llm.get_llm() with a rubric prompt to judge for real."""
    score_a = len(first) * 1.0 + 25                        # +25 = position bias
    score_b = len(second) * 1.0
    return "A" if score_a >= score_b else "B"


def debiased_judge(question: str, x: str, y: str) -> str:
    """Ask twice with the order swapped; only a consistent verdict counts."""
    v1 = biased_judge(question, x, y)                      # x shown first
    v2 = biased_judge(question, y, x)                      # y shown first
    if v1 == "A" and v2 == "B":
        return "x wins"
    if v1 == "B" and v2 == "A":
        return "y wins"
    return "tie (judge was inconsistent)"


# ------------------------------------------------------------------ 4. contamination
def ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    w = normalize(text).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def contamination(eval_items: list[str], train_text: str, n: int = 8) -> list[float]:
    """Fraction of each item's n-grams that also appear in the training text.
    GPT-3 used 13-grams on web-scale data; short items need smaller n."""
    train = ngrams(train_text, n)
    return [len(ngrams(e, n) & train) / max(1, len(ngrams(e, n))) for e in eval_items]


def main():
    print("== Chapter 19: evaluation harness ==\n[1] exact match / F1")
    preds = ["8,000 dollars", "No. Flood is excluded from HO-3", "paid plus reserve"]
    for qa, p in zip([QA[0], QA[1], QA[3]], preds):
        print(f"   gold={qa['a']!r:42} pred={p!r:36} EM={exact_match(p, qa['a']):.0f} F1={f1(p, qa['a']):.2f}")

    print("\n[2] pass@k on a toy coding task (n=20 samples)")
    rng = random.Random(0)
    samples = [fake_code_model(rng) for _ in range(20)]
    c = sum(run_tests(s) for s in samples)
    for k in (1, 5, 10):
        print(f"   c={c}/20 passed -> pass@{k} = {pass_at_k(20, c, k):.3f}")

    print("\n[3] pairwise judge (it likes the first answer and longer answers)")
    q = "Does HO-3 cover flood?"
    right = "No. Flood is excluded; buy a separate flood policy."
    wrong = "Yes. Flood is covered under the dwelling coverage A."   # same length
    print("   case 1, equal length:")
    print("     right shown first ->", biased_judge(q, right, wrong), "| wrong shown first ->", biased_judge(q, wrong, right))
    print("     with position swap ->", debiased_judge(q, right, wrong), " (position bias caught)")
    long_wrong = wrong + " Water damage of every kind is included under open perils."
    print("   case 2, wrong answer is longer:")
    print("     with position swap ->", debiased_judge(q, right, long_wrong),
          " (swap cannot fix length bias: use a rubric + length control)")

    print("\n[4] contamination check against the training corpus (8-grams)")
    train = load_training_text(300_000)
    prose = [p for p in train.split("\n\n") if len(p) > 300 and p.count("|") == 0]
    leaked = prose[40][:300]                               # an "eval item" copied from training text
    items = [qa["q"] for qa in QA[:3]] + [leaked]
    for it, frac in zip(items, contamination(items, train)):
        flag = "CONTAMINATED" if frac > 0.5 else "clean"
        print(f"   {frac:5.0%}  {flag:12} {it[:60]!r}")


if __name__ == "__main__":
    main()
