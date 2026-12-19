"""Chapter 34 - Intent classifier: four tiers in a cascade (cheapest first).

  tier 1  rules        regex / keywords          ~0 ms, exact, brittle
  tier 2  kNN          embed query, compare with labelled examples, threshold
  tier 3  classifier   logistic regression trained on embeddings (sklearn)
  tier 4  LLM          zero-shot, output forced to an enum (structured output)
Below every threshold -> "none": ask a clarifying question or hand to a human.

It prints accuracy per tier on a held-out test set and a confusion matrix.
Offline it uses HashEmbedder + MockLLM. For real use set
EMBED_MODEL=BAAI/bge-small-en-v1.5 and LLM_PROVIDER=... (see common/).

Run:  python3 -m chapters.ch34_intent_classifier
"""
from __future__ import annotations

import json
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from common.embeddings import get_embedder
from common.llm import get_llm

INTENTS = ["claim_status", "new_quote", "billing", "coverage_question"]

TRAIN = {
    "claim_status": ["where is my claim", "any update on my claim", "status of claim CLM-101",
                     "has my claim been approved", "when will my claim be paid", "track my claim",
                     "is the adjuster done with my claim", "my claim number is CLM-205, what is happening"],
    "new_quote": ["I want a quote for car insurance", "how much would home insurance cost",
                  "price a policy for my new house", "get me a quote", "quote for renters insurance",
                  "what would it cost to insure my boat", "new policy price please", "compare premiums for auto"],
    "billing": ["why was I charged twice", "update my credit card", "pay my premium",
                "my bill is wrong", "change my payment date", "refund my overpayment",
                "set up autopay", "how do I pay my invoice"],
    "coverage_question": ["does my policy cover flood", "am I covered for a burst pipe",
                          "is theft covered", "what is my deductible", "does homeowners cover mold",
                          "what does coverage A mean", "am I covered if a tree falls", "is earthquake excluded"],
}
TEST = [("can you tell me where my claim stands", "claim_status"), ("claim CLM-777 update?", "claim_status"),
        ("how much for a policy on my truck", "new_quote"), ("I need a home insurance quote", "new_quote"),
        ("I was billed the wrong amount", "billing"), ("I'd like to pay my premium now", "billing"),
        ("is water damage covered", "coverage_question"), ("does my plan cover hail", "coverage_question"),
        ("what's the weather tomorrow", "none"), ("tell me a joke", "none")]

VAL = [("what happened with my claim", "claim_status"), ("quote for a motorbike", "new_quote"),
       ("I see a double charge", "billing"), ("is fire damage covered", "coverage_question"),
       ("who won the game last night", "none"), ("book me a flight", "none"),
       ("write a poem about cats", "none")]

RULES = [(re.compile(r"\bCLM-\d+\b|\bclaim (status|update)\b", re.I), "claim_status"),
         (re.compile(r"\bquote\b", re.I), "new_quote"),
         (re.compile(r"\b(autopay|invoice|bill(ed|ing)?|charged|refund)\b", re.I), "billing"),
         (re.compile(r"\b(covered|cover|deductible|excluded)\b", re.I), "coverage_question")]


def tier_rules(q: str):
    for rx, intent in RULES:
        if rx.search(q):
            return intent, 1.0
    return None, 0.0


class KNN:
    def __init__(self, emb, k=3):
        self.emb, self.k = emb, k
        self.labels = [i for i, ex in TRAIN.items() for _ in ex]
        self.E = emb.encode([e for ex in TRAIN.values() for e in ex])

    def __call__(self, q: str):
        sims = self.E @ self.emb.encode(q)            # cosine: vectors are unit length
        top = np.argsort(-sims)[: self.k]
        votes: dict[str, float] = {}
        for i in top:
            votes[self.labels[i]] = votes.get(self.labels[i], 0) + float(sims[i])
        intent = max(votes, key=votes.get)
        return intent, float(sims[top[0]])            # confidence = best similarity


class LogReg:
    def __init__(self, emb):
        self.emb = emb
        X = emb.encode([e for ex in TRAIN.values() for e in ex])
        y = [i for i, ex in TRAIN.items() for _ in ex]
        self.clf = LogisticRegression(max_iter=2000, C=10).fit(X, y)

    def __call__(self, q: str):
        p = self.clf.predict_proba(self.emb.encode([q]))[0]
        return self.clf.classes_[p.argmax()], float(p.max())


def tier_llm(llm, q: str):
    # "none" first: if the model is unsure, the safe answer is to abstain
    schema = {"type": "object", "properties": {"intent": {"type": "string", "enum": ["none"] + INTENTS}}}
    system = (f"Classify the customer message into exactly one intent: {', '.join(INTENTS)}, "
              "or none if it fits nothing. Return JSON.")
    out = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": q}],
                   json_schema=schema)
    return json.loads(out.text)["intent"], 0.6        # LLM self-reported confidence is poorly calibrated


def calibrate(scorer, val, grid=np.arange(0.30, 0.86, 0.01)) -> float:
    """Pick the threshold that maximises accuracy on a validation set that
    INCLUDES out-of-scope queries (label 'none'). Same idea as semantic-router's fit()."""
    def acc(t):
        return np.mean([(scorer(q)[0] if scorer(q)[1] >= t else "none") == g for q, g in val])
    return float(max(grid, key=acc))


def cascade(q, knn, logreg, llm, t_knn=0.45, t_lr=0.55):
    intent, conf = tier_rules(q)
    if intent:
        return intent, "rules", conf
    intent, conf = knn(q)
    if conf >= t_knn:
        return intent, "knn", conf
    intent, conf = logreg(q)
    if conf >= t_lr:
        return intent, "logreg", conf
    intent, _ = tier_llm(llm, q)
    return (intent, "llm", 0.6) if intent in INTENTS else ("none", "fallback", 0.0)


def main():
    emb, llm = get_embedder(), get_llm()
    knn, lr = KNN(emb), LogReg(emb)
    t_knn, t_lr = calibrate(knn, VAL), calibrate(lr, VAL)
    print(f"calibrated thresholds: kNN {t_knn:.2f}, logreg {t_lr:.2f}\n")
    print(f"{'query':42s} {'gold':18s} {'pred':18s} tier    conf")
    preds = []
    for q, gold in TEST:
        intent, tier, conf = cascade(q, knn, lr, llm, t_knn, t_lr)
        preds.append(intent)
        mark = "ok" if intent == gold else "XX"
        print(f"{q[:40]:42s} {gold:18s} {intent:18s} {tier:7s} {conf:.2f} {mark}")
    golds = [g for _, g in TEST]
    acc = np.mean([p == g for p, g in zip(preds, golds)])
    print(f"\ncascade accuracy: {acc:.0%}")
    for name, fn in [("rules only", lambda q: tier_rules(q)[0] or "none"),
                     ("kNN only", lambda q: knn(q)[0]), ("logreg only", lambda q: lr(q)[0])]:
        a = np.mean([fn(q) == g for q, g in TEST])
        print(f"  {name:12s} {a:.0%}")
    labels = INTENTS + ["none"]
    cm = confusion_matrix(golds, preds, labels=labels)
    print("\nconfusion matrix (rows = true, cols = predicted):")
    print(" " * 18 + " ".join(f"{l[:6]:>6s}" for l in labels))
    for l, row in zip(labels, cm):
        print(f"{l:18s}" + " ".join(f"{v:6d}" for v in row))


if __name__ == "__main__":
    main()
