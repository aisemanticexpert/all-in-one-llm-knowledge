"""Chapter 18 - A self-learning pipeline: generate -> judge -> filter -> train -> eval gate.

Toy task: add two numbers a + b with a, b in 0..19 (400 possible questions).
A tiny neural net starts from only 40 human-labelled examples ("seed data").
Each round it:

  1. GENERATES: picks new questions and samples k=8 answers per question
     from its own distribution (k=16, temperature 1.3), focusing on questions
     it has not solved yet.
  2. JUDGES: a verifier checks every answer. Here it is exact arithmetic, the
     same idea as unit tests for code or a checker for math (RLVR, STaR,
     rejection-sampling fine-tuning). Set JUDGE=llm to route the verdict
     through common.llm instead (an LLM-as-judge, for tasks with no checker).
  3. FILTERS + DECONTAMINATES: keeps only verified answers and drops any
     question that is in the held-out eval set.
  4. TRAINS a fresh model on seed data + ALL accepted data so far
     (accumulate, never replace: the defence against model collapse).
  5. EVAL GATE: the new model ships only if held-out accuracy does not drop
     by more than 1 point. Otherwise we roll back.

A second run skips the verifier and trains on the model's own unchecked
answers. Watch it stall: errors get copied into the data and reinforced.

Run:  cd llm-mastery && python3 -m chapters.ch18_self_learning   (FAST=1 shorter)
"""
from __future__ import annotations

import json
import os
import random

import torch
import torch.nn as nn

FAST = os.environ.get("FAST") == "1"
N = 20                                    # a, b in 0..N-1
torch.set_num_threads(2)


def encode(pairs: list[tuple[int, int]]) -> torch.Tensor:
    # numbers as numbers (a/N, b/N). With one-hot digits the net only memorises
    # and gets 0% on unseen pairs, so it could never sample a right answer.
    return torch.tensor([[a / N, b / N] for a, b in pairs], dtype=torch.float)


class Adder(nn.Module):
    """Tiny 'model': two numbers in, a probability distribution over sums 0..38 out."""
    def __init__(self, hid: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, hid), nn.ReLU(), nn.Linear(hid, hid), nn.ReLU(),
                                 nn.Linear(hid, 2 * N - 1))

    def forward(self, x):
        return self.net(x)


def train(data: list[tuple[int, int, int]], epochs: int = 400, seed: int = 0) -> Adder:
    torch.manual_seed(seed)
    m = Adder()
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    x = encode([(a, b) for a, b, _ in data])
    y = torch.tensor([s for _, _, s in data])
    for _ in range(epochs):
        loss = nn.functional.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m


@torch.no_grad()
def accuracy(m: Adder, pairs) -> float:
    pred = m(encode(pairs)).argmax(-1)
    return (pred == torch.tensor([a + b for a, b in pairs])).float().mean().item()


@torch.no_grad()
def sample_answers(m: Adder, pairs, k: int, temperature: float = 1.0) -> torch.Tensor:
    probs = torch.softmax(m(encode(pairs)) / temperature, -1)
    return torch.multinomial(probs, k, replacement=True)        # (len(pairs), k)


def judge(a: int, b: int, answer: int) -> bool:
    """Verifier. Swap for unit tests, a SQL executor, or an LLM judge."""
    if os.environ.get("JUDGE") == "llm":
        from common.llm import get_llm
        schema = {"type": "object", "properties": {"verdict": {"enum": ["correct", "wrong"]}}}
        r = get_llm().chat([{"role": "user", "content":
                             f"Is {a}+{b}={answer} correct? Return JSON."}], json_schema=schema)
        return json.loads(r.text).get("verdict") == "correct"
    return a + b == answer


def run(verify: bool, rounds: int, rng: random.Random) -> list[str]:
    all_pairs = [(a, b) for a in range(N) for b in range(N)]
    rng.shuffle(all_pairs)
    eval_set = all_pairs[:80]                                    # never trained on
    seed_pairs = all_pairs[80:120]
    pool = all_pairs[120:]                                       # unlabeled questions
    seed = [(a, b, a + b) for a, b in seed_pairs]                # 40 human labels
    synthetic: dict[tuple[int, int], int] = {}
    model = train(seed)
    best = accuracy(model, eval_set)
    log = [f"round 0: seed only (40 examples) -> eval acc {best:.0%}"]
    for r in range(1, rounds + 1):
        unsolved = [p for p in pool if p not in synthetic]       # retry what is not solved yet
        batch = rng.sample(unsolved, min(120, len(unsolved)))
        batch = [p for p in batch if p not in eval_set]          # decontaminate
        if not batch:
            log.append(f"round {r}: every pool question already has a label -> stop")
            break
        answers = sample_answers(model, batch, k=16, temperature=1.3)
        accepted = rejected = 0
        for (a, b), cand in zip(batch, answers.tolist()):
            if verify:
                good = [s for s in cand if judge(a, b, s)]
                if good:
                    synthetic[(a, b)] = good[0]
                    accepted += 1
                else:
                    rejected += 1
            else:                                                 # no judge: trust the model
                synthetic[(a, b)] = max(set(cand), key=cand.count)
                accepted += 1
        data = seed + [(a, b, s) for (a, b), s in synthetic.items()]   # accumulate
        candidate = train(data, seed=r)
        acc = accuracy(candidate, eval_set)
        wrong = sum(1 for (a, b), s in synthetic.items() if a + b != s)
        if acc >= best - 0.01:                                    # eval gate
            model, best, verdict = candidate, max(best, acc), "SHIP"
        else:
            verdict = "ROLLBACK"
        log.append(f"round {r}: kept {accepted:3d} rejected {rejected:3d} | train set {len(data):3d} "
                   f"({wrong} wrong labels) | eval acc {acc:.0%} -> {verdict}")
    return log


def main():
    rounds = 3 if FAST else 6
    print("== Chapter 18: self-learning loop (a+b, a,b < 20) ==\n")
    print("A) WITH a verifier (STaR / rejection sampling):")
    for line in run(verify=True, rounds=rounds, rng=random.Random(7)):
        print("  ", line)
    print("\nB) WITHOUT a verifier (model trusts its own answers):")
    for line in run(verify=False, rounds=rounds, rng=random.Random(7)):
        print("  ", line)
    print("\nLesson: self-generated data only helps when something you trust filters it.")


if __name__ == "__main__":
    main()
