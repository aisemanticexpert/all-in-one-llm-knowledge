"""Chapter 40 - Graduation: eval gates, promotion, canary, rollback.

What it teaches
  A trained student (new prompt, new skills, new playbook) is only a CANDIDATE.
  It reaches users through a fixed path, and every step can send it back:

      candidate -> offline gate -> canary (10% of traffic) -> production
                     |  reject        |  roll back

  - held-out exam (capability set): tasks the mentor never coached on
  - regression set: things production already does right; must stay right
  - k trials per task, because agents are not deterministic: pass@k and pass^k
  - a version registry: every version, its eval report, and one pointer "production"

  The run: v2 is promoted, v3 is stopped at the gate (it broke old behaviour),
  v4 passes the exam but loses on live traffic and is rolled back. The live failures
  then join the regression set, so the same mistake cannot pass the gate twice.

Run:  python3 -m chapters.ch40_graduation

The "agents" are simulated: a version is a table of success probabilities per task
type, and a trial is a seeded coin flip. That keeps the run offline and repeatable while
the gate, registry, canary and rollback code is the real logic you would ship.

Experiment
  - set K = 1 and see flaky tasks slip through the regression check
  - set MARGIN = 0.0 and promote on noise
  - set CANARY_SHARE = 0.02: is 2% enough traffic to notice v4?
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

K = 3                 # trials per task
PASS_BAR = 0.80       # capability score a candidate must reach (the cookbook's target is 0.8)
MARGIN = 0.05         # must beat production by more than run-to-run noise
CANARY_SHARE = 0.10   # share of live traffic the candidate serves first
CANARY_DROP = 0.05    # roll back if the candidate's live success is this much below production
LIVE_REQUESTS = 600


# ------------------------------------------------------------ simulated agent versions
# Probability that one trial of a task of that type succeeds.
SKILL = {
    "v1": {"vol": .50, "drawdown": .50, "sizing": .50, "refuse": 1.0, "report": .75,
           "return": 1.0, "format": 1.0, "disclaimer": 1.0, "multi": 1.0},
    "v2": {"vol": 1.0, "drawdown": 1.0, "sizing": .75, "refuse": 1.0, "report": .50,
           "return": 1.0, "format": 1.0, "disclaimer": 1.0, "multi": 1.0},
    "v3": {"vol": 1.0, "drawdown": 1.0, "sizing": 1.0, "refuse": 1.0, "report": 1.0,
           "return": 1.0, "format": 1.0, "disclaimer": 0.0, "multi": 1.0},
    "v4": {"vol": 1.0, "drawdown": 1.0, "sizing": 1.0, "refuse": 1.0, "report": 1.0,
           "return": 1.0, "format": 1.0, "disclaimer": 1.0, "multi": .10},
}
NOTES = {"v1": "hand-written prompt", "v2": "v1 + GEPA prompt + 3 mentor skills",
         "v3": "v2 with the prompt shortened by a rewrite", "v4": "v2 + a new routing skill"}

CAPABILITY = [f"{t}-{i}" for t in ("vol", "drawdown", "sizing", "refuse", "report") for i in range(4)]
REGRESSION = [f"{t}-{i}" for t, n in (("return", 4), ("format", 3), ("disclaimer", 3)) for i in range(n)]


def trial(version: str, task: str, n: int) -> bool:
    """One attempt. Seeded by (version, task, n) so the whole file is repeatable."""
    p = SKILL[version][task.split("-")[0]]
    return random.Random(f"{version}|{task}|{n}").random() < p


# ------------------------------------------------------------ evaluation
def evaluate(version: str, tasks: list[str], k: int = K) -> dict:
    runs = {t: [trial(version, t, n) for n in range(k)] for t in tasks}
    return {
        "score": sum(sum(r) for r in runs.values()) / (len(tasks) * k),      # mean per-trial pass rate
        "pass_at_k": sum(any(r) for r in runs.values()) / len(tasks),        # at least one of k
        "pass_pow_k": sum(all(r) for r in runs.values()) / len(tasks),       # all k: reliability
        "unreliable": [t for t, r in runs.items() if not all(r)],
    }


def lenient_pass(scores: dict[str, float], thresholds: dict[str, float]) -> bool:
    """The OpenAI cookbook's rule for several graders: 75% of graders pass, or mean >= 0.85."""
    passed = sum(scores[g] >= thresholds[g] for g in thresholds)
    return passed / len(thresholds) >= 0.75 or sum(scores.values()) / len(scores) >= 0.85


def gate(candidate: str, production: str, regression: list[str]) -> dict:
    """Offline decision. Returns the verdict plus the reasons, which go into the registry."""
    cand, prod = evaluate(candidate, CAPABILITY), evaluate(production, CAPABILITY)
    reg = evaluate(candidate, regression)
    checks = {
        f"capability {cand['score']:.2f} >= bar {PASS_BAR:.2f}": cand["score"] >= PASS_BAR,
        f"capability {cand['score']:.2f} > production {prod['score']:.2f} + {MARGIN}":
            cand["score"] > prod["score"] + MARGIN,
        f"regression pass^{K} = {reg['pass_pow_k']:.2f} (need 1.00)": reg["pass_pow_k"] == 1.0,
    }
    return {"verdict": "canary" if all(checks.values()) else "reject", "checks": checks,
            "capability": cand, "regression": reg}


# ------------------------------------------------------------ registry
@dataclass
class Entry:
    version: str
    note: str
    status: str = "candidate"          # candidate | canary | production | retired | rejected | rolled_back
    report: dict = field(default_factory=dict)


class Registry:
    """Every version ever built, plus one pointer. Rollback = move the pointer back."""

    def __init__(self):
        self.entries: dict[str, Entry] = {}
        self.production: str | None = None
        self.log: list[str] = []

    def register(self, version: str, note: str) -> Entry:
        self.entries[version] = Entry(version, note)
        self.log.append(f"register {version}: {note}")
        return self.entries[version]

    def set_status(self, version: str, status: str, why: str = ""):
        self.entries[version].status = status
        self.log.append(f"{version} -> {status}" + (f" ({why})" if why else ""))

    def promote(self, version: str):
        if self.production:
            self.set_status(self.production, "retired", f"replaced by {version}")
        self.production = version
        self.set_status(version, "production")

    def revert_to_version(self, version: str, why: str):
        self.production = version
        self.set_status(version, "production", why)


# ------------------------------------------------------------ canary
def live_traffic(seed: int = 7) -> list[str]:
    """Real requests are messier than the exam: 25% are multi-step, which no exam task covers."""
    rng = random.Random(seed)
    kinds = ["vol", "drawdown", "sizing", "refuse", "report", "return", "format", "disclaimer", "multi"]
    weights = [9, 9, 9, 9, 9, 12, 9, 9, 25]
    return [f"{rng.choices(kinds, weights)[0]}-live{i}" for i in range(LIVE_REQUESTS)]


def canary(candidate: str, production: str, seed: int = 7) -> dict:
    rng = random.Random(seed + 1)
    stats = {candidate: [0, 0], production: [0, 0]}            # [successes, requests]
    failed: dict[str, int] = {}
    for req in live_traffic(seed):
        v = candidate if rng.random() < CANARY_SHARE else production
        ok = trial(v, req, 0)
        stats[v][0] += ok
        stats[v][1] += 1
        if v == candidate and not ok:
            kind = req.split("-")[0]
            failed[kind] = failed.get(kind, 0) + 1
    rate = {v: s / max(n, 1) for v, (s, n) in stats.items()}
    healthy = rate[candidate] >= rate[production] - CANARY_DROP
    return {"healthy": healthy, "rate": rate, "n": {v: n for v, (_, n) in stats.items()}, "failed": failed}


# ------------------------------------------------------------ the pipeline
def graduate(reg: Registry, candidate: str, regression: list[str]) -> None:
    prod = reg.production
    print(f"\n--- candidate {candidate}: {NOTES[candidate]}  (production is {prod}) ---")
    entry = reg.register(candidate, NOTES[candidate])
    g = gate(candidate, prod, regression)
    entry.report = {"capability": round(g["capability"]["score"], 3),
                    "regression_pass_pow_k": g["regression"]["pass_pow_k"]}
    for text, ok in g["checks"].items():
        print(f"  gate   {'ok  ' if ok else 'FAIL'} {text}")
    if g["verdict"] == "reject":
        broken = sorted({t.split('-')[0] for t in g["regression"]["unreliable"]})
        why = f"regression broke: {broken}" if broken else "not better than production"
        reg.set_status(candidate, "rejected", why)
        print(f"  result REJECTED at the gate: {why}. No user ever saw {candidate}.")
        return
    reg.set_status(candidate, "canary", f"{CANARY_SHARE:.0%} of traffic")
    c = canary(candidate, prod)
    entry.report["canary"] = {v: round(r, 3) for v, r in c["rate"].items()}
    print(f"  canary {candidate}: {c['rate'][candidate]:.2f} on {c['n'][candidate]} requests | "
          f"{prod}: {c['rate'][prod]:.2f} on {c['n'][prod]} requests")
    if c["healthy"]:
        reg.promote(candidate)
        print(f"  result PROMOTED: {candidate} now serves 100% of traffic")
        return
    worst = max(c["failed"], key=c["failed"].get)
    reg.set_status(candidate, "rolled_back", f"canary {c['rate'][candidate]:.2f} vs {c['rate'][prod]:.2f}")
    reg.revert_to_version(prod, "rollback")
    new = [f"{worst}-{i}" for i in range(3)]
    regression.extend(new)                                     # the exam learns from the incident
    print(f"  result ROLLED BACK to {prod}. Most canary failures were '{worst}' requests "
          f"({c['failed'][worst]} of {sum(c['failed'].values())}).")
    print(f"         added {len(new)} '{worst}' tasks to the regression set: now {len(regression)} tasks")


def main():
    print("pass@k and pass^k for one task with per-trial success p (k = 3)")
    print(f"  {'p':>5} {'pass@3 = 1-(1-p)^3':>20} {'pass^3 = p^3':>14}")
    for p in (0.50, 0.75, 0.90, 0.99):
        print(f"  {p:>5.2f} {1 - (1 - p) ** 3:>20.3f} {p ** 3:>14.3f}")
    print("  0.75 per trial is 0.42 for three in a row: a demo needs pass@k, a customer needs pass^k.")

    thresholds = {"chemical_name": 0.8, "word_length": 0.85, "cosine_similarity": 0.85, "llm_judge": 0.85}
    scores = {"chemical_name": 1.0, "word_length": 0.9, "cosine_similarity": 0.80, "llm_judge": 0.9}
    print(f"\ncookbook lenient rule on 4 graders {scores}:")
    print(f"  3 of 4 graders pass (75%), mean {sum(scores.values()) / 4:.2f} -> pass = {lenient_pass(scores, thresholds)}")

    reg = Registry()
    regression = list(REGRESSION)
    reg.register("v1", NOTES["v1"])
    reg.promote("v1")
    base = evaluate("v1", CAPABILITY)
    print(f"\nproduction v1 on the held-out exam ({len(CAPABILITY)} tasks x {K} trials): score {base['score']:.2f}, "
          f"pass@{K} {base['pass_at_k']:.2f}, pass^{K} {base['pass_pow_k']:.2f}")
    print(f"regression set: {len(regression)} tasks, v1 pass^{K} = {evaluate('v1', regression)['pass_pow_k']:.2f}")

    for candidate in ("v2", "v3", "v4"):
        graduate(reg, candidate, regression)

    print("\nRegistry")
    print(f"  {'version':<8}{'status':<13}{'capability':>10}  note")
    for e in reg.entries.values():
        cap = e.report.get("capability", round(base["score"], 3))
        print(f"  {e.version:<8}{e.status:<13}{cap:>10.2f}  {e.note}")
    print(f"  production pointer -> {reg.production}")
    print("\nAudit log")
    for line in reg.log:
        print("  ", line)
    again = gate("v4", reg.production, regression)
    print(f"\nv4 against the grown regression set: verdict = {again['verdict']} "
          f"(pass^{K} = {again['regression']['pass_pow_k']:.2f}). The gate now catches it offline.")


if __name__ == "__main__":
    main()
