"""Chapter 17 - Distillation: a big model teaching a small one.

Setup (a stand-in for "teacher LLM -> student LLM"):
  * teacher  = big network trained on plenty of labelled data
  * student  = small network, only 300 labelled examples of its own
  * transfer set = 6,000 UNLABELLED inputs the teacher can answer

Three students, same size, same training budget:
  A. labels only                      (what you have without a teacher)
  B. sequence-level / "hard" distill  (train on the teacher's answers = how
                                       R1-Distill models were made: SFT on teacher outputs)
  C. logit distillation (Hinton 2015) (match the teacher's soft probabilities;
                                       needs the teacher's logits = white-box access)

KD loss = T^2 * KL( softmax(teacher/T) || softmax(student/T) )

Run:  python3 -m chapters.ch17_distillation
Real scale: trl.DistillationTrainer / GKDTrainer, or SFT on teacher-generated text.
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_num_threads(2)
FAST = os.environ.get("FAST") == "1"
D, C = 20, 10


def make_data(n, seed):
    """10-class problem with curved decision boundaries."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, D, generator=g)
    W1 = torch.randn(D, 32, generator=torch.Generator().manual_seed(99))
    W2 = torch.randn(32, C, generator=torch.Generator().manual_seed(98))
    y = (torch.tanh(X @ W1) @ W2).argmax(1)
    return X, y


def mlp(h):
    return nn.Sequential(nn.Linear(D, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, C))


def fit(model, X, target, steps, kind="ce", T=4.0):
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (128,))
        out = model(X[idx])
        if kind == "ce":                                   # hard labels
            loss = F.cross_entropy(out, target[idx])
        else:                                              # soft labels (teacher logits)
            loss = T * T * F.kl_div(F.log_softmax(out / T, -1),
                                    F.softmax(target[idx] / T, -1), reduction="batchmean")
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def acc(model, X, y):
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


def main():
    steps = 300 if FAST else 700
    Xtr, ytr = make_data(20000, 1)            # teacher's big labelled set
    Xs, ys = make_data(300, 2)                # student's small labelled set
    Xu, _ = make_data(6000, 3)                # unlabelled transfer set
    Xte, yte = make_data(4000, 4)             # test set

    teacher = fit(mlp(256), Xtr, ytr, steps * 2)
    nt = sum(p.numel() for p in teacher.parameters())
    print(f"teacher  {nt:>7,} params   test acc {acc(teacher, Xte, yte):.3f}")
    with torch.no_grad():
        t_logits = teacher(Xu)

    torch.manual_seed(1)
    a = fit(mlp(24), Xs, ys, steps)                                   # A
    torch.manual_seed(1)
    b = fit(mlp(24), Xu, t_logits.argmax(1), steps)                   # B
    torch.manual_seed(1)
    c = fit(mlp(24), Xu, t_logits, steps, kind="kd")                  # C
    ns = sum(p.numel() for p in a.parameters())
    print(f"students {ns:>7,} params ({nt // ns}x smaller)")
    print(f"  A labels only (300 ex)         test acc {acc(a, Xte, yte):.3f}")
    print(f"  B teacher answers (hard)       test acc {acc(b, Xte, yte):.3f}")
    print(f"  C teacher logits (soft, T=4)   test acc {acc(c, Xte, yte):.3f}")
    with torch.no_grad():
        p = F.softmax(t_logits[0] / 4, -1)
    print("soft target for one input (T=4):", [round(v, 2) for v in p.tolist()])
    print("-> the 'dark knowledge': which wrong classes are nearly right.")


if __name__ == "__main__":
    main()
