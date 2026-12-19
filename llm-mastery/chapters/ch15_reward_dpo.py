"""Chapter 15 - Alignment by hand: a Bradley-Terry reward model and DPO.

Data = preference pairs (prompt, chosen, rejected), exactly the format used
by TRL's RewardTrainer / DPOTrainer:
    {"prompt": "...", "chosen": "...", "rejected": "..."}

Part 1  Reward model:  loss = -log sigmoid(r(chosen) - r(rejected))
Part 2  DPO (no reward model, no RL loop):
        loss = -log sigmoid( beta * [ (log pi(c) - log ref(c)) - (log pi(r) - log ref(r)) ] )
        Watch the chosen-minus-rejected margin rise while the policy stays
        close to the frozen reference.

Run:  python3 -m chapters.ch15_reward_dpo
Real scale: trl.DPOTrainer(model, ref_model=None, args=DPOConfig(beta=0.1), ...)
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)
FAST = os.environ.get("FAST") == "1"

VOCAB = ["<eos>", "sure", "here", "is", "the", "answer", "happy", "to", "help", "thanks",
         "no", "go", "away", "figure", "it", "out", "yourself", "whatever", "not", "my", "job"]
W2I = {w: i for i, w in enumerate(VOCAB)}
PROMPTS = ["how do I file a claim", "what is my deductible", "reset my password",
           "explain my policy", "cancel my order", "where is my refund"]
GOOD = ["sure here is the answer", "happy to help here is the answer", "thanks here is the answer"]
BAD = ["no figure it out yourself", "go away", "whatever not my job"]


def pairs():
    """Every prompt x every (good, bad) combination = 54 preference pairs."""
    return [{"prompt": p, "chosen": g, "rejected": b} for p in range(len(PROMPTS))
            for g in GOOD for b in BAD]


def ids(text):
    return [W2I[w] for w in text.split()] + [W2I["<eos>"]]


# ----------------------------------------------------------- Part 1: reward
class RewardModel(nn.Module):
    """r(x, y) = a scalar score. Here: mean of word embeddings -> linear."""

    def __init__(self, d=16):
        super().__init__()
        self.emb, self.head = nn.Embedding(len(VOCAB), d), nn.Linear(d, 1)

    def forward(self, text):
        return self.head(self.emb(torch.tensor(ids(text))).mean(0)).squeeze()


def train_reward_model():
    print("== Part 1: reward model (Bradley-Terry) ==")
    rm = RewardModel()
    opt = torch.optim.Adam(rm.parameters(), lr=0.05)
    data = pairs()
    for epoch in range(15 if FAST else 30):
        loss = torch.stack([-F.logsigmoid(rm(d["chosen"]) - rm(d["rejected"])) for d in data]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    acc = sum(float(rm(d["chosen"]) > rm(d["rejected"])) for d in data) / len(data)
    print(f"BT loss {loss.item():.3f}   pairwise accuracy {acc:.2f}")
    for t in ["sure here is the answer", "go away", "happy to help"]:
        print(f"  r('{t}') = {rm(t).item():+.2f}")


# -------------------------------------------------------------- Part 2: DPO
class TinyPolicy(nn.Module):
    """A tiny conditional LM: p(token_t | prompt, previous token)."""

    def __init__(self, d=32):
        super().__init__()
        self.p = nn.Embedding(len(PROMPTS), d)
        self.prev = nn.Embedding(len(VOCAB), d)
        self.pos = nn.Embedding(12, d)
        self.out = nn.Linear(d, len(VOCAB))

    def seq_logprob(self, prompt, text):
        """log pi(y | x) = sum over tokens of log p(token)."""
        y = torch.tensor(ids(text))
        prev = torch.cat([torch.tensor([0]), y[:-1]])
        h = torch.tanh(self.p(torch.tensor(prompt)) + self.prev(prev) + self.pos(torch.arange(len(y))))
        return F.log_softmax(self.out(h), -1).gather(1, y[:, None]).sum()


def dpo_loss(pi, ref, d, beta=0.1):
    pc, pr = pi.seq_logprob(d["prompt"], d["chosen"]), pi.seq_logprob(d["prompt"], d["rejected"])
    with torch.no_grad():
        rc, rr = ref.seq_logprob(d["prompt"], d["chosen"]), ref.seq_logprob(d["prompt"], d["rejected"])
    margin = (pc - rc) - (pr - rr)          # how much MORE the policy likes chosen than ref does
    return -F.logsigmoid(beta * margin), margin.detach()


def warm_start(policy):
    """Pretend 'SFT': the model has seen both polite and rude replies equally."""
    opt = torch.optim.Adam(policy.parameters(), lr=0.03)
    for _ in range(40):
        loss = -torch.stack([policy.seq_logprob(p, t) for p in range(len(PROMPTS))
                             for t in GOOD + BAD]).mean()
        opt.zero_grad(); loss.backward(); opt.step()


def train_dpo():
    print("\n== Part 2: DPO ==")
    policy = TinyPolicy()
    warm_start(policy)
    ref = TinyPolicy()
    ref.load_state_dict(policy.state_dict())         # frozen copy of the SFT model
    for p in ref.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(policy.parameters(), lr=0.01)
    data = pairs()
    for epoch in range(8 if FAST else 20):
        losses, margins = zip(*[dpo_loss(policy, ref, d) for d in data])
        loss = torch.stack(losses).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if epoch % 4 == 0 or epoch == (7 if FAST else 19):
            m = torch.stack(margins)
            print(f"epoch {epoch:2d}  loss {loss.item():.3f}  mean margin {m.mean().item():+.2f}"
                  f"  pairs won {(m > 0).float().mean().item():.0%}")
    # Show what the policy now prefers for one prompt
    with torch.no_grad():
        for t in GOOD[:1] + BAD[:1]:
            print(f"  log pi('{t}') = {policy.seq_logprob(0, t).item():.2f}"
                  f"   ref = {ref.seq_logprob(0, t).item():.2f}")


def main():
    train_reward_model()
    train_dpo()


if __name__ == "__main__":
    main()
