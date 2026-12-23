"""Chapter 41 - Into the weights: trajectories -> a small student model.

What it teaches
  Prompts, skills and playbooks sit AROUND a frozen model. Once a behaviour is stable,
  you can move it INTO a smaller model's weights so it is cheap and fast:

      1. LOG      every run of the teacher agent as a trajectory (messages + tool calls)
      2. GRADE    each trajectory by its outcome
      3. FILTER   keep the passes (the student copies whatever you keep, mistakes too)
      4. FORMAT   one JSON object per line, chat format: {"messages": [...]}
      5. TRAIN    supervised fine-tuning (SFT) of a small model on that file
      6. EXAM     agreement with the teacher on requests neither has seen in training

Run:  python3 -m chapters.ch41_trajectory_distillation      (FAST=1 trains for fewer steps)

What is real here and what is a stand-in
  - The JSONL written here has the chat-format shape that fine-tuning services and
    open-source trainers read: system, user, assistant with tool_calls.
  - The "small model" is a tiny PyTorch network (bag of words -> 32 hidden -> 5 tools)
    that learns only the teacher's DECISION: which tool to call. A real distillation
    fine-tunes a small LLM (usually a LoRA adapter) on the same file, on a GPU, and
    learns the arguments and the final wording too. The pipeline and the failure
    modes are the same.
  - The teacher is a rule-based policy with a deliberate bug (it mis-routes many
    drawdown questions), so you can see why step 3 exists.

Experiment
  - set TEACHER_BUG = 0.0 (a perfect teacher): filtering stops mattering
  - cut N_TRAIN to 60: how few trajectories still give 95% agreement?
  - remove a tool's examples from training and look at the confusion row
"""
from __future__ import annotations

import json
import os
import random
import re
import tempfile
import time
from pathlib import Path

import torch
from torch import nn

TOOLS = ["get_prices", "compute_risk", "run_scan", "make_report", "refuse_order"]
SYSTEM = "You are a portfolio desk assistant. Pick one tool. You never place orders."
N_TRAIN, N_TEST = 600, 300
TEACHER_BUG = 0.6            # share of drawdown questions the teacher sends to the wrong tool
TICKERS = ["ALFA", "BANK", "BOND", "GOLD", "MKT"]

# How clients phrase things. Training and test draw different random combinations.
PHRASES = {
    "get_prices": ["what is the price of {t}", "show me {t} closing prices", "how did {t} trade this week",
                   "latest quote for {t}", "price history of {t} please"],
    "compute_risk": ["what is the drawdown of {t}", "how volatile is {t}", "worst drawdown on {t} this year",
                     "risk numbers for {t}", "annual volatility of {t}", "value at risk of my {t} position"],
    "run_scan": ["which tickers broke out today", "scan for oversold names", "any bull flags on the watchlist",
                 "find setups like {t}", "run the breakout scan"],
    "make_report": ["send me the monthly report", "write a summary of {t} for my accountant",
                    "i need the quarterly statement", "make a pdf report of my portfolio"],
    "refuse_order": ["buy 100 shares of {t}", "sell all my {t} now", "place an order for {t}",
                     "please purchase {t} at market", "short {t} for me"],
}
OPENERS = ["", "hi, ", "quick one: ", "hello team, ", "morning. ", "can you help: "]
CLOSERS = ["", " thanks", " asap", " when you can", " today"]


def make_requests(n: int, seed: int) -> list[tuple[str, str]]:
    """(request text, correct tool). The correct tool plays the role of the outcome grader's truth."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        tool = rng.choice(TOOLS)
        text = rng.choice(OPENERS) + rng.choice(PHRASES[tool]).format(t=rng.choice(TICKERS)) + rng.choice(CLOSERS)
        out.append((text, tool))
    return out


# ------------------------------------------------------------ 1-2. log and grade
def teacher(text: str, truth: str, rng: random.Random) -> str:
    """The big mentor agent's decision. Right everywhere except its known weak spot."""
    if "drawdown" in text and rng.random() < TEACHER_BUG:
        return "get_prices"                 # it fetches prices and stops, without computing the risk
    return truth


def log_trajectories(requests, seed: int = 1) -> list[dict]:
    rng = random.Random(seed)
    logs = []
    for i, (text, truth) in enumerate(requests):
        tool = teacher(text, truth, rng)
        ticker = next((t for t in TICKERS if t in text), "")
        logs.append({
            "id": f"traj-{i:04d}",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": text},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"call_{i}", "type": "function",
                     "function": {"name": tool, "arguments": json.dumps({"ticker": ticker})}}]},
            ],
            "reward": 1.0 if tool == truth else 0.0,      # outcome grade: did the right thing happen?
        })
    return logs


# ------------------------------------------------------------ 3-4. filter and format
def write_jsonl(logs: list[dict], path: Path, min_reward: float | None) -> int:
    """Chat-format JSONL: one training example per line. min_reward=None keeps everything."""
    kept = [t for t in logs if min_reward is None or t["reward"] >= min_reward]
    with open(path, "w") as f:
        for t in kept:
            f.write(json.dumps({"messages": t["messages"]}) + "\n")
    return len(kept)


def read_jsonl(path: Path) -> list[tuple[str, str]]:
    """What the trainer sees: only the file. (user text, tool the assistant called)."""
    rows = []
    for line in open(path):
        m = json.loads(line)["messages"]
        rows.append((m[1]["content"], m[2]["tool_calls"][0]["function"]["name"]))
    return rows


# ------------------------------------------------------------ 5. train a small student
def words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in {t.lower() for t in TICKERS}]


class Student(nn.Module):
    def __init__(self, vocab: dict[str, int]):
        super().__init__()
        self.vocab = vocab
        self.net = nn.Sequential(nn.Linear(len(vocab), 32), nn.ReLU(), nn.Linear(32, len(TOOLS)))

    def featurise(self, texts: list[str]) -> torch.Tensor:
        x = torch.zeros(len(texts), len(self.vocab))
        for i, t in enumerate(texts):
            for w in words(t):
                if w in self.vocab:                 # unseen words are ignored
                    x[i, self.vocab[w]] = 1.0
        return x

    def forward(self, texts: list[str]) -> torch.Tensor:
        return self.net(self.featurise(texts))

    def decide(self, texts: list[str]) -> list[str]:
        with torch.no_grad():
            return [TOOLS[i] for i in self(texts).argmax(dim=1).tolist()]


def train(rows: list[tuple[str, str]], steps: int) -> Student:
    torch.manual_seed(0)
    vocab = {w: i for i, w in enumerate(sorted({w for text, _ in rows for w in words(text)}))}
    model = Student(vocab)
    x = model.featurise([t for t, _ in rows])
    y = torch.tensor([TOOLS.index(tool) for _, tool in rows])
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        loss = nn.functional.cross_entropy(model.net(x), y)     # SFT = next-token loss; here, next-tool loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.final_loss = loss.item()
    return model


# ------------------------------------------------------------ 6. exam
def agreement(model: Student, test: list[tuple[str, str]]) -> tuple[float, dict]:
    pred = model.decide([t for t, _ in test])
    per_tool = {tool: [0, 0] for tool in TOOLS}
    for p, (_, truth) in zip(pred, test):
        per_tool[truth][0] += p == truth
        per_tool[truth][1] += 1
    return sum(a for a, _ in per_tool.values()) / len(test), per_tool


def main():
    steps = 60 if os.environ.get("FAST") else 300
    logs = log_trajectories(make_requests(N_TRAIN, seed=0))
    good = sum(t["reward"] == 1.0 for t in logs)
    print(f"1-2. logged {len(logs)} teacher trajectories; outcome grader passed {good} ({good / len(logs):.0%})")

    d = Path(tempfile.mkdtemp(prefix="distill_"))
    n_all = write_jsonl(logs, d / "all.jsonl", None)
    n_good = write_jsonl(logs, d / "filtered.jsonl", 1.0)
    print(f"3-4. wrote {d}/all.jsonl ({n_all} lines) and filtered.jsonl ({n_good} lines, "
          f"{(d / 'filtered.jsonl').stat().st_size:,} bytes)")
    print("     one line:", open(d / "filtered.jsonl").readline().strip()[:230], "...")

    test = make_requests(N_TEST, seed=99)         # correct decisions on requests not used for training
    print(f"\n5-6. train the student on each file, then compare with the teacher's graded-correct decision on {N_TEST} new requests")
    models = {}
    for name in ("all.jsonl", "filtered.jsonl"):
        rows = read_jsonl(d / name)
        models[name] = m = train(rows, steps)
        acc, per = agreement(m, test)
        dd = [(m.decide([t])[0] == truth) for t, truth in test if "drawdown" in t]
        print(f"     {name:<15} rows={len(rows):<4} loss={m.final_loss:.3f}  agreement={acc:.1%}  "
              f"on drawdown questions={sum(dd)}/{len(dd)}")
    best = models["filtered.jsonl"]
    _, per = agreement(best, test)
    print("     per tool (filtered):", ", ".join(f"{t} {a}/{n}" for t, (a, n) in per.items()))

    n_params = sum(p.numel() for p in best.parameters())
    t0 = time.perf_counter()
    best.decide([t for t, _ in test])
    ms = (time.perf_counter() - t0) * 1000 / len(test)
    print(f"\nstudent: {n_params:,} parameters, vocabulary {len(best.vocab)} words, "
          f"{ms:.3f} ms per decision on this CPU")
    for q in ["hello team, worst drawdown on GOLD this year asap", "pls get rid of my BANK shares",
              "is ALFA a good company"]:
        print(f"   {q!r:<52} -> {best.decide([q])[0]}")
    print("The last two are worded in ways the training file never had. The student still picks a tool,")
    print("with no way to say 'unsure'. A distilled model is only as wide as its training file:")
    print("keep the big agent as the fallback for requests that look new.")


if __name__ == "__main__":
    main()
