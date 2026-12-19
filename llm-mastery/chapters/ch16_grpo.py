"""Chapter 16 - Reasoning-style RL: GRPO with a verifiable reward, plus self-consistency.

The task is a toy "math exam": prompt = "a + b" (a, b in 0..9), the answer is
one token 0..18. The reward is verifiable: a program checks it (1 if right,
0 if wrong). No reward model, no human labels. That is RLVR.

GRPO (DeepSeekMath, used for DeepSeek-R1), one step:
  1. For each prompt sample a GROUP of G answers from the current policy.
  2. Score each answer with the checker -> rewards r_1..r_G.
  3. Advantage A_i = (r_i - mean(r)) / (std(r) + eps)   <- no critic network.
  4. Maximise  min(ratio * A, clip(ratio, 1-e, 1+e) * A) - beta * KL(pi || ref)
     where ratio = pi_new(answer) / pi_old(answer).

Answers here are a single token, so this is the bandit special case of GRPO.
With real LLMs the same maths runs over every token of a long reasoning chain:
    trl.GRPOTrainer(model, reward_funcs=[my_checker], args=GRPOConfig(num_generations=8))

Run:  python3 -m chapters.ch16_grpo
"""
from __future__ import annotations

import os
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)
FAST = os.environ.get("FAST") == "1"
N_ANS = 19                                     # answers 0..18


class Policy(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.a, self.b = nn.Embedding(10, d), nn.Embedding(10, d)
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(d, d), nn.ReLU(), nn.Linear(d, N_ANS))

    def forward(self, a, b):                   # logits over the 19 possible answers
        return self.mlp(self.a(a) + self.b(b))


def reward(a, b, ans):                          # the verifier: a program, not a model
    return (ans == a + b).float()


def accuracy(pi, n=500):
    a, b = torch.randint(0, 10, (n,)), torch.randint(0, 10, (n,))
    with torch.no_grad():
        return (pi(a, b).argmax(-1) == a + b).float().mean().item()


def grpo(steps=None, P=32, G=8, eps=0.2, beta=0.02, lr=3e-3):
    steps = steps or (120 if FAST else 300)
    pi, ref = Policy(), Policy()
    ref.load_state_dict(pi.state_dict())       # reference = starting model, frozen
    opt = torch.optim.Adam(pi.parameters(), lr=lr)
    print(f"start accuracy {accuracy(pi):.2f}")
    for step in range(steps):
        a, b = torch.randint(0, 10, (P,)), torch.randint(0, 10, (P,))
        with torch.no_grad():                   # 1. sample a group per prompt
            old_logp = F.log_softmax(pi(a, b), -1)
            ans = torch.multinomial(old_logp.exp(), G, replacement=True)      # P x G
            r = reward(a[:, None], b[:, None], ans)                          # 2. verify
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)  # 3.
        for _ in range(2):                      # a couple of updates per batch (PPO style)
            logp = F.log_softmax(pi(a, b), -1)
            new = logp.gather(1, ans)
            ratio = (new - old_logp.gather(1, ans)).exp()
            surr = torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv)  # 4. clip
            with torch.no_grad():
                ref_lp = F.log_softmax(ref(a, b), -1).gather(1, ans)
            kl = (ref_lp - new).exp() - (ref_lp - new) - 1                     # k3 estimator
            loss = -(surr - beta * kl).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        if step == 0:
            i = 0
            print(f"one group  {a[i].item()}+{b[i].item()}: answers {ans[i].tolist()}")
            print(f"           rewards   {r[i].int().tolist()}")
            print(f"           advantage {[round(x, 2) for x in adv[i].tolist()]}")
        if (step + 1) % (steps // 5) == 0:
            print(f"step {step + 1:4d}  mean reward {r.mean().item():.2f}  accuracy {accuracy(pi):.2f}")
    return pi


def self_consistency(pi, k=9, n=400, temperature=1.5):
    """Test-time compute without training: sample k answers, take the majority."""
    a, b = torch.randint(0, 10, (n,)), torch.randint(0, 10, (n,))
    with torch.no_grad():
        probs = F.softmax(pi(a, b) / temperature, -1)
        samples = torch.multinomial(probs, k, replacement=True)
    single = (samples[:, 0] == a + b).float().mean().item()
    votes = torch.tensor([Counter(row.tolist()).most_common(1)[0][0] for row in samples])
    major = (votes == a + b).float().mean().item()
    print(f"\nself-consistency (T={temperature}): 1 sample {single:.2f}  ->  "
          f"majority of {k} {major:.2f}")


def main():
    print("== GRPO with a verifiable reward ==")
    pi = grpo()
    self_consistency(pi)


if __name__ == "__main__":
    main()
