"""Chapter 40: the model factory, a model training another model, end to end.

What it teaches
  The data flywheel that keeps a small production model improving:

    production traces -> mine failures -> TEACHER labels them (soft labels)
    -> JUDGE filters bad labels -> train STUDENT (distillation loss)
    -> EVAL GATE vs the current model -> CANARY on 10% traffic
    -> promote or roll back -> repeat

  The task is small on purpose (routing support messages into 5 intents) so
  the whole loop runs in seconds on a CPU and every number can be inspected.
  In real life the teacher is a large model (your own, or one whose terms
  allow it), the student is a small open model fine-tuned with LoRA, and the
  eval gate runs your golden set plus safety checks.

Run
  cd llm-mastery && python3 -m chapters.ch40_model_factory
"""
from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.embeddings import HashEmbedder

FAST = os.environ.get("FAST") == "1"
LABELS = ["billing", "claim_status", "coverage", "cancel", "complaint"]
rng = random.Random(7)
torch.manual_seed(7)

# ------------------------------------------------------------------ world
# "easy" phrasings are what the seed data covers; "hard" ones are how real
# users also talk. The student only learns them through the flywheel.
EASY = {
    "billing": ["why was my card charged twice", "my premium bill is wrong", "update my payment method"],
    "claim_status": ["what is the status of my claim", "has my claim been paid", "track claim progress"],
    "coverage": ["does my policy cover flood", "is water damage covered", "what is my deductible"],
    "cancel": ["cancel my policy", "i want to end my insurance", "stop my policy renewal"],
    "complaint": ["i want to file a complaint", "your service is terrible", "speak to a manager now"],
}
HARD = {   # new ways users talk arrive in two waves (A, then B)
    "billing": ["the autopay pulled money early", "invoice amount looks off this month", "refund the extra installment",
                "why did the premium jump at renewal", "double debit on my bank statement", "payment plan fee seems wrong"],
    "claim_status": ["adjuster never called back about the fire", "any update on the hail damage payout", "when will the check for my car arrive",
                     "is the inspection for my roof done", "who is handling my water loss file", "settlement still pending after weeks"],
    "coverage": ["am i protected if a tree falls on the garage", "would a burst pipe be included", "is my laptop protected away from home",
                 "does the plan pay for a rental car", "are my jewels insured for theft", "would mold after a leak count"],
    "cancel": ["i sold the car so drop it", "no longer need this plan after moving", "terminate coverage at end of month",
               "switching insurers next week", "please do not renew in june", "close the account for my late father"],
    "complaint": ["this is the third time nobody helped me", "unacceptable wait on the phone", "i will report you to the regulator",
                  "your agent was rude to me", "i am escalating this to the ombudsman", "worst experience ever with your staff"],
}
WAVE = {"A": {k: v[:3] for k, v in HARD.items()}, "B": {k: v[3:] for k, v in HARD.items()}}
FILL = ["", "please", "hi", "thanks", "asap", "today", "again", "for my home", "for my auto"]


def sample(n: int, hard_share: float, hard: dict | None = None) -> list[tuple[str, int]]:
    out = []
    for _ in range(n):
        y = rng.randrange(len(LABELS))
        bank = (hard or HARD) if rng.random() < hard_share else EASY
        text = f"{rng.choice(FILL)} {rng.choice(bank[LABELS[y]])} {rng.choice(FILL)}".strip()
        out.append((text, y))
    return out


# ------------------------------------------------------------------ teacher + judge
LEXICON = {   # the "big model": knows many more ways people say things
    "billing": "charged card premium bill payment autopay money invoice amount refund installment jump debit bank fee",
    "claim_status": "status claim paid track progress adjuster called update payout check arrive inspection handling file settlement pending",
    "coverage": "cover covered flood water damage deductible protected tree included pipe laptop pay rental insured theft mold count",
    "cancel": "cancel end stop renewal sold drop no longer need terminate switching insurers renew close account",
    "complaint": "complaint terrible manager nobody helped unacceptable wait report regulator third rude escalating ombudsman worst staff",
}
LEX = {k: set(v.split()) for k, v in LEXICON.items()}


def teacher(text: str, noise: float = 0.05, temperature: float = 0.7) -> np.ndarray:
    """Soft labels (a probability for every class) - this is what makes it distillation."""
    words = set(text.lower().split())
    scores = np.array([len(words & LEX[c]) for c in LABELS], dtype=float)
    if rng.random() < noise:                    # teachers are wrong sometimes
        scores = np.roll(scores, rng.randrange(1, len(LABELS)))
    p = np.exp(scores / temperature)
    return p / p.sum()


def judge(text: str, p: np.ndarray, min_conf: float = 0.5) -> bool:
    """Keep a label only if a second, independent look agrees and the teacher is confident.
    (In practice: a second model, a rubric-based LLM judge, or self-consistency.)"""
    second = teacher(" ".join(reversed(text.split())), noise=0.0)   # paraphrase-ish second pass
    return int(p.argmax()) == int(second.argmax()) and p.max() >= min_conf


# ------------------------------------------------------------------ student
EMB = HashEmbedder(dim=512)


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(512, 64), nn.ReLU(), nn.Linear(64, len(LABELS)))

    def forward(self, x):
        return self.net(x)


def featurize(texts):
    return torch.tensor(EMB.encode(list(texts)))


def train_student(data: list[tuple[str, int, np.ndarray | None]], epochs: int = 60,
                  T: float = 2.0, alpha: float = 0.5) -> Student:
    """Loss = alpha * CE(hard label) + (1-alpha) * T^2 * KL(student_T || teacher_T)."""
    m = Student()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    X = featurize(t for t, _, _ in data)
    y = torch.tensor([lab for _, lab, _ in data])
    soft = torch.tensor(np.stack([s if s is not None else np.eye(len(LABELS))[lab]
                                  for _, lab, s in data]), dtype=torch.float32)
    for _ in range(epochs if not FAST else 20):
        logits = m(X)
        ce = F.cross_entropy(logits, y)
        t_soft = (soft.clamp_min(1e-6).log() / T).softmax(-1)        # soften the teacher too
        kd = F.kl_div(F.log_softmax(logits / T, -1), t_soft, reduction="batchmean") * T * T
        loss = alpha * ce + (1 - alpha) * kd
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()


@torch.no_grad()
def predict(m: Student, texts):
    p = F.softmax(m(featurize(texts)), -1)
    conf, y = p.max(-1)
    return y.tolist(), conf.tolist()


def evaluate(m: Student, golden) -> dict:
    yhat, _ = predict(m, [t for t, _ in golden])
    ys = [y for _, y in golden]
    per = {}
    for c in range(len(LABELS)):
        idx = [i for i, y in enumerate(ys) if y == c]
        per[LABELS[c]] = sum(yhat[i] == c for i in idx) / max(1, len(idx))
    return {"acc": sum(a == b for a, b in zip(yhat, ys)) / len(ys), "per_class": per}


# ------------------------------------------------------------------ the loop
def eval_gate(cand: dict, base: dict, min_gain=0.01, max_class_drop=0.03) -> tuple[bool, str]:
    if cand["acc"] < base["acc"] + min_gain:
        return False, f"overall {cand['acc']:.3f} not >= baseline {base['acc']:.3f} + {min_gain}"
    for c in LABELS:
        if cand["per_class"][c] < base["per_class"][c] - max_class_drop:
            return False, f"class '{c}' regressed {base['per_class'][c]:.2f} -> {cand['per_class'][c]:.2f}"
    return True, "passed"


def canary(cand: Student, base: Student, hard: dict, n: int = 2000, share: float = 0.10) -> tuple[float, float]:
    """Send 10% of live traffic to the candidate; compare thumbs-down rates."""
    traffic = sample(n, hard_share=0.4, hard=hard)
    arms = ["cand" if rng.random() < share else "base" for _ in traffic]
    texts = [t for t, _ in traffic]
    pc, pb = predict(cand, texts)[0], predict(base, texts)[0]
    down = {"cand": [0, 0], "base": [0, 0]}
    for (text, y), arm, a, b in zip(traffic, arms, pc, pb):
        pred = a if arm == "cand" else b
        down[arm][0] += int(pred != y and rng.random() < 0.7)   # 70% of wrong answers get a thumbs-down
        down[arm][1] += 1
    return down["cand"][0] / max(1, down["cand"][1]), down["base"][0] / max(1, down["base"][1])


def main():
    seed = [(t, y, None) for t, y in sample(40, hard_share=0.0)]          # small hand-labelled set
    golden = sample(250 if not FAST else 120, hard_share=0.4)              # held-out, true labels
    prod = train_student(seed)
    base_scores = evaluate(prod, golden)
    print(f"v0 (seed only, {len(seed)} examples): golden acc = {base_scores['acc']:.3f}")
    pool: list = list(seed)

    live = {k: [] for k in LABELS}                                          # phrasings seen live so far
    scenarios = [("round 1: wave A of new phrasings goes live", "A", 0.05, True),
                 ("round 2: wave B goes live", "B", 0.05, True),
                 ("round 3: noisy teacher, judge switched off", None, 0.60, False)]
    for version, (name, wave, noise, use_judge) in enumerate(scenarios, start=1):
        print(f"\n=== {name} ===")
        if wave:
            for k in LABELS:
                live[k] += WAVE[wave][k]
        traffic = sample(600 if not FAST else 300, hard_share=0.4, hard=live)   # 1. production traces
        preds, confs = predict(prod, [t for t, _ in traffic])
        failures = [t for (t, y), p, c in zip(traffic, preds, confs)
                    if (p != y and rng.random() < 0.7) or c < 0.55]       # 2. thumbs-down or low confidence
        print(f"traces={len(traffic)}  mined failures={len(failures)}")
        labelled = [(t, teacher(t, noise=noise)) for t in failures]        # 3. teacher soft labels
        kept = [(t, p) for t, p in labelled if (judge(t, p) if use_judge else True)]   # 4. judge
        print(f"teacher labelled={len(labelled)}  judge kept={len(kept)}"
              + ("" if use_judge else "  (judge OFF)"))
        batch = [(t, int(p.argmax()), p) for t, p in kept]
        cand_pool = pool + batch
        cand = train_student(cand_pool)                                     # 5. distill into student
        cand_scores = evaluate(cand, golden)                                # 6. eval gate
        ok, why = eval_gate(cand_scores, base_scores)
        print(f"candidate v{version}: acc {cand_scores['acc']:.3f} vs prod {base_scores['acc']:.3f} -> gate {why}")
        if not ok:
            print("ROLLBACK: keep the current production model")
            continue
        c_down, b_down = canary(cand, prod, live)                                 # 7. canary
        print(f"canary thumbs-down: candidate {c_down:.3f} vs prod {b_down:.3f}")
        if c_down <= b_down + 0.01:
            prod, base_scores, pool = cand, cand_scores, cand_pool          # 8. promote
            print(f"PROMOTED v{version}")
        else:
            print("ROLLBACK after canary")
    print("\nFinal production model per-class accuracy:",
          {k: round(v, 2) for k, v in base_scores["per_class"].items()})


if __name__ == "__main__":
    main()
