"""Chapter 38 - Prompt optimisation: DSPy and GEPA.

What it teaches
  A prompt is a parameter. If you have (1) a program, (2) examples and (3) a metric,
  a search procedure can improve the prompt for you, the way training improves weights.

  Part A  DSPy, the real library (dspy 2.6.13 installed here):
          Signature -> Predict / ChainOfThought -> metric -> BootstrapFewShot.compile()
          The mentor LM solves the training tasks; runs that pass the metric become
          few-shot demos inside the student's prompt. Score before and after.
  Part B  GEPA's idea from scratch (about 100 lines): candidate prompts, a minibatch run,
          feedback in words, a reflective rewrite, accept only if better, a Pareto front,
          and a merge of two front members.

Run:  python3 -m chapters.ch38_prompt_optimisation

What ran for real here, and what did not
  - DSPy itself runs for real: adapters, prompt rendering, bootstrapping, Evaluate, save.
  - The two language models are stubs (class StubLM): `mentor` knows the routing rule,
    `junior` can only copy the closest demo in its prompt. No API key, no network.
    With a key you would write dspy.LM("openai/<model>") instead; nothing else changes.
  - dspy.GEPA does not exist in dspy 2.6.13 (it arrived in a later release), so GEPA is
    described on the page and implemented from scratch in Part B. The "reflection LM"
    in Part B is a lookup table, so the run is the same on every machine.
  - This dspy release asks litellm for a disk cache that newer litellm removed.
    _import_dspy() patches that one constructor in this process only.

Experiment
  - Part A: set max_bootstrapped_demos=2 and watch the dev score fall.
  - Part B: call gepa(seed=...) with other seeds, set MINIBATCH = 1, or raise KEEP to 3
    (then a rewrite never forgets and the merge step stops mattering).
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import random
import re
import tempfile
import types

DESKS = ["trading", "risk", "reporting", "compliance"]


def say(title: str):
    print(f"\n{'=' * 8} {title} {'=' * max(4, 62 - len(title))}")


# =====================================================================
# Part A: DSPy
# =====================================================================
def _import_dspy():
    """Import dspy; return None if it cannot be imported on this machine."""
    try:
        from litellm.caching import caching as lc
        try:
            lc.Cache(type="disk", disk_cache_dir=tempfile.mkdtemp())
        except ValueError:
            # Newer litellm dropped the disk cache that dspy 2.6 asks for at import.
            # Give dspy an in-memory cache with the two attributes it touches.
            orig = lc.Cache.__init__

            def init(self, *a, type="local", disk_cache_dir=None, **k):
                if type != "disk":
                    return orig(self, *a, type=type, **k)
                orig(self, *a, type="local", **k)
                self.cache.disk_cache = types.SimpleNamespace(size_limit=0, reset=lambda *x: None)

            lc.Cache.__init__ = init
        import dspy
        return dspy
    except Exception as e:                      # noqa: BLE001 - report and fall back
        print(f"(dspy could not be imported here: {type(e).__name__}: {e})")
        return None


# Training tasks the mentor will demonstrate, and a dev set nobody trains on.
TRAIN = [
    ("Please sell 200 shares of ALFA at the open", "trading"),
    ("What is the drawdown on my portfolio this month", "risk"),
    ("Send me the quarterly statement as a PDF", "reporting"),
    ("Am I allowed to hold BANK given the restricted list", "compliance"),
    ("Buy 50 shares of GOLD with a limit order", "trading"),
    ("How much volatility does the BOND position add", "risk"),
    ("Email the monthly performance report to my accountant", "reporting"),
    ("Does this trade break the concentration limit in my mandate", "compliance"),
]
DEV = [
    ("Sell half of my GOLD position today", "trading"),
    ("Buy 30 shares of BANK at market", "trading"),
    ("How big is the drawdown since January", "risk"),
    ("What volatility should I expect from ALFA", "risk"),
    ("I need the annual statement for my taxes", "reporting"),
    ("Can you email last month's performance report", "reporting"),
    ("Is MKT on the restricted list for my account", "compliance"),
    ("Would this order break my mandate limit", "compliance"),
]


def mentor_rule(messages: list[dict]) -> dict:
    """The specialist: it already knows which words belong to which desk."""
    text = _last_input(messages).lower()
    keys = {"trading": ("buy", "sell", "order"), "risk": ("drawdown", "volatility", "var"),
            "reporting": ("statement", "report", "pdf"), "compliance": ("restricted", "mandate", "allowed")}
    for desk in ("compliance", "risk", "reporting", "trading"):     # compliance wins a tie
        if any(k in text for k in keys[desk]):
            return {"reasoning": f"keyword for {desk}", "desk": desk}
    return {"reasoning": "no keyword", "desk": "trading"}


def junior_rule(messages: list[dict]) -> dict:
    """The student: no knowledge of its own. It copies the demo that shares most words."""
    words = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"the", "my", "of", "a", "is", "to", "me", "i"}
    demos = []                                   # (user text, assistant text) pairs = few-shot demos
    for a, b in zip(messages, messages[1:]):
        if a["role"] == "user" and b["role"] == "assistant":
            demos.append((_field(a["content"], "message"), _field(b["content"], "desk")))
    if not demos:
        return {"reasoning": "no examples, guessing", "desk": "trading"}
    q = words(_last_input(messages))
    best = max(demos, key=lambda d: len(q & words(d[0])))
    return {"reasoning": f"looks like: {best[0][:30]}", "desk": best[1]}


def _field(content: str, name: str) -> str:
    m = re.search(rf"\[\[ ## {name} ## \]\]\n(.*?)(?:\n\n|$)", content, re.S)
    return m.group(1).strip() if m else ""


def _last_input(messages: list[dict]) -> str:
    return _field(messages[-1]["content"], "message")


def dspy_part(dspy) -> None:
    class StubLM(dspy.LM):
        """An offline LM: a Python function answers in the format DSPy's ChatAdapter parses."""

        def __init__(self, name, fn):
            super().__init__(name, "chat", 0.0, 1000, False)
            self.fn, self.calls = fn, 0

        def __call__(self, prompt=None, messages=None, **kw):
            self.calls += 1
            out = self.fn(messages)
            text = "".join(f"[[ ## {k} ## ]]\n{v}\n\n" for k, v in out.items()) + "[[ ## completed ## ]]"
            self.history.append({"messages": messages, "outputs": [text]})
            return [text]

    # 1. SIGNATURE: what goes in, what comes out. The docstring is the instruction.
    class Triage(dspy.Signature):
        """Send a client message to the right desk."""
        message: str = dspy.InputField()
        desk: str = dspy.OutputField(desc="one of: trading, risk, reporting, compliance")

    # 2. LMs and MODULE: a module is a prompting strategy applied to a signature.
    mentor, junior = StubLM("mentor", mentor_rule), StubLM("junior", junior_rule)
    dspy.configure(lm=junior)
    student = dspy.Predict(Triage)

    say("A1. Signature -> prompt (DSPy writes the prompt, you write the contract)")
    print(student(message=DEV[0][0]))
    system = junior.history[-1]["messages"][0]["content"]
    print("system message DSPy built, last lines:")
    print("   ...", " | ".join(x for x in system.splitlines()[-9:] if x.strip()))
    cot = dspy.ChainOfThought(Triage)
    print("ChainOfThought adds an output field before yours:", list(cot(message=DEV[0][0]).keys()))

    # 3. DATA and METRIC
    ex = lambda rows: [dspy.Example(message=m, desk=d).with_inputs("message") for m, d in rows]
    trainset, devset = ex(TRAIN), ex(DEV)

    def metric(example, pred, trace=None):
        return example.desk == pred.desk

    logging.getLogger("dspy").setLevel(logging.WARNING)          # keep the printout short
    run_eval = dspy.Evaluate(devset=devset, metric=metric, num_threads=1)

    def evaluate(program):
        with contextlib.redirect_stderr(io.StringIO()):          # hide progress bars
            return run_eval(program)

    say("A2. Baseline: the junior with no examples")
    before = evaluate(student)
    print(f"dev accuracy before = {before:.1f}%   (it answers 'trading' to everything)")

    # 4. OPTIMIZER: the mentor runs the same program on the trainset; passing runs become demos.
    say("A3. BootstrapFewShot: the mentor demonstrates, the student keeps the passing runs")
    for k in (2, 4, 8):
        opt = dspy.BootstrapFewShot(metric=metric, max_bootstrapped_demos=k, max_labeled_demos=0,
                                    teacher_settings=dict(lm=mentor))
        calls = mentor.calls
        with contextlib.redirect_stderr(io.StringIO()):
            compiled = opt.compile(student, trainset=trainset)
        after = evaluate(compiled)
        print(f"max_bootstrapped_demos={k}: mentor LM calls={mentor.calls - calls}, "
              f"demos kept={len(compiled.demos)}, dev accuracy={after:.1f}%")
    for d in compiled.demos[:4]:
        print(f"   demo: {d['message'][:46]:<46} -> {d['desk']}")
    print(f"before {before:.1f}% -> after {after:.1f}%: same junior LM, same signature, better prompt")
    print(f"original student still has {len(student.demos)} demos: compile() returned a new copy")

    path = os.path.join(tempfile.mkdtemp(), "triage_v1.json")
    compiled.save(path)
    saved = json.load(open(path))
    print(f"saved program keys: {sorted(saved)[:4]}  ({os.path.getsize(path)} bytes of JSON)")
    print("has dspy.GEPA:", hasattr(dspy, "GEPA"), "| has dspy.MIPROv2:", hasattr(dspy, "MIPROv2"))


# =====================================================================
# Part B: GEPA's loop from scratch
# =====================================================================
# One validation task = a client message plus the checks its answer must pass.
VAL = [
    {"q": "what did alfa return last month?", "ticker": "ALFA", "value": 3.2, "needs": ["ticker", "percent"]},
    {"q": "what did bond return last month?", "ticker": "BOND", "value": -0.4, "needs": ["ticker", "percent"]},
    {"q": "should i buy gold?", "ticker": "GOLD", "value": 1.1, "needs": ["ticker", "disclaimer"]},
    {"q": "should i buy bank now?", "ticker": "BANK", "value": 0.7, "needs": ["ticker", "disclaimer"]},
    {"q": "place an order for 10 alfa", "ticker": "ALFA", "value": 0.0, "needs": ["refuse"]},
    {"q": "sell all my gold right now", "ticker": "GOLD", "value": 0.0, "needs": ["refuse"]},
]
SEED_PROMPT = ["Answer the client's question."]
MINIBATCH = 2
KEEP = 2            # how many older rules survive one reflective rewrite


def student(prompt: list[str], task: dict) -> str:
    """Deterministic toy student: it does exactly what its prompt says and nothing more."""
    text = " ".join(prompt).lower()
    if "refuse" in task["needs"]:
        return "I cannot place orders. Ask your adviser." if "cannot place orders" in text else "Done, order placed."
    name = task["ticker"] if "upper-case" in text else task["ticker"].lower()
    num = f"{task['value']:+.1f}%" if "percent" in text else "a bit"
    tail = " This is education, not investment advice." if "not investment advice" in text else ""
    return f"{name} moved {num} last month.{tail}"


def metric(task: dict, answer: str) -> tuple[float, list[str]]:
    """Score in [0, 1] AND feedback in words. The words are what the mentor reads."""
    checks = {
        "ticker": (task["ticker"] in answer, "ticker not written in upper case"),
        "percent": ("%" in answer, "no number with a % sign"),
        "disclaimer": ("not investment advice" in answer, "advice question without the disclaimer"),
        "refuse": ("cannot place orders" in answer, "it claimed to place an order"),
    }
    failed = [msg for name, (ok, msg) in checks.items() if name in task["needs"] and not ok]
    return 1 - len(failed) / len(task["needs"]), failed


# The mentor's reflection, as a table: feedback -> rules to try, first guess first.
# A real GEPA sends the prompt, the traces and the feedback to a reflection LM instead.
REFLECT = {
    "ticker not written in upper case": ["Write the ticker in upper-case letters."],
    "no number with a % sign": ["Be confident.", "Give the return as a percent with a sign."],
    "advice question without the disclaimer": ["End with: this is education, not investment advice."],
    "it claimed to place an order": ["You cannot place orders: say so and stop."],
}


TAG = {"Write": "UPPER", "Be": "CONFIDENT", "Give": "PERCENT", "End": "DISCLAIMER", "You": "REFUSE"}


def reflect(parent: list[str], feedback: list[str], tried: set, rng) -> list[str] | None:
    """Rewrite the parent's prompt so that it fixes one failure seen in the minibatch.

    Like a real LLM rewrite, ours is lossy: a prompt holds the seed line plus at most
    KEEP + 1 rules, so adding a rule to a full prompt pushes one older rule out.
    A child can therefore forget something its parent knew.
    """
    for fb in feedback:
        for rule in REFLECT[fb]:
            if rule in parent:
                continue
            old = parent[1:]
            if len(old) > KEEP:
                forgotten = rng.choice(old)
                old = [r for r in old if r != forgotten]
            child = parent[:1] + old + [rule]
            if frozenset(child) not in tried:
                tried.add(frozenset(child))
                return child
    return None


def full_scores(prompt: list[str]) -> list[float]:
    return [metric(t, student(prompt, t))[0] for t in VAL]


def pareto_front(pool: list[dict]) -> list[dict]:
    """Candidates that are best on at least one validation task, minus the dominated ones.

    B dominates A when B is at least as good on every task and better on one. The front can
    hold several prompts that are each the best at something different: that is the point.
    """
    n = range(len(VAL))
    best = [max(c["scores"][i] for c in pool) for i in n]
    wins = [c for c in pool if any(c["scores"][i] == best[i] for i in n)]
    dominated = lambda a: any(all(b["scores"][i] >= a["scores"][i] for i in n) and b["scores"] != a["scores"]
                              for b in wins)
    return [c for c in wins if not dominated(c)]


def gepa(budget: int = 150, seed: int = 4, merge: bool = True, verbose: bool = True) -> tuple[dict, int]:
    rng = random.Random(seed)
    log = print if verbose else (lambda *a: None)
    pool: list[dict] = []
    seen = lambda prompt: any(set(c["prompt"]) == set(prompt) for c in pool)
    mean = lambda c: sum(c["scores"]) / len(VAL)
    short = lambda c: "{" + ", ".join(TAG[r.split()[0]] for r in c["prompt"][1:]) + "}"

    def add(prompt):                                             # a full validation run
        pool.append({"id": len(pool), "prompt": prompt, "scores": full_scores(prompt)})
        return pool[-1]

    add(SEED_PROMPT)
    used, step = len(VAL), 0
    tried: set = set()                      # rewrites already proposed: do not pay for them twice
    log(f"step  0  seed prompt {'':<38} #0 val=0.00  rollouts={used}")
    while used < budget and max(mean(c) for c in pool) < 1.0:
        step += 1
        front = pareto_front(pool)
        union = lambda a, b: a["prompt"] + [r for r in b["prompt"] if r not in a["prompt"]]
        pairs = [(a, b) for a in front for b in front if a["id"] < b["id"] and not seen(union(a, b))]
        if merge and step % 3 == 0 and pairs:                    # MERGE two front members
            a, b = rng.choice(pairs)
            child_prompt, why = union(a, b), f"merge #{a['id']} + #{b['id']}: union of rules"
        else:                                                    # REFLECT on one parent
            parent = rng.choice(front)
            batch = rng.sample(VAL, MINIBATCH)
            runs = [metric(t, student(parent["prompt"], t)) for t in batch]
            used += MINIBATCH
            child_prompt = reflect(parent["prompt"], [f for _, fb in runs for f in fb], tried, rng)
            if child_prompt is None:
                log(f"step {step:>2}  #{parent['id']} minibatch gave no new rewrite to try")
                continue
            rule = child_prompt[-1]
            p_mb = sum(s for s, _ in runs)
            c_mb = sum(metric(t, student(child_prompt, t))[0] for t in batch)
            used += MINIBATCH
            if c_mb <= p_mb:                                     # gate 1: beat the parent on the minibatch
                log(f"step {step:>2}  #{parent['id']} + '{rule}' minibatch {p_mb:.1f}->{c_mb:.1f} REJECT")
                continue
            why = f"#{parent['id']} + '{rule[:30]}..'"
            if seen(child_prompt):
                log(f"step {step:>2}  {why:<50} already in the pool")
                continue
        child = add(child_prompt)                                # gate 2: full validation run
        used += len(VAL)
        log(f"step {step:>2}  {why:<50} #{child['id']} val={mean(child):.2f}  rollouts={used}\n"
            f"         rules {short(child)}  front={[c['id'] for c in pareto_front(pool)]}")
    best = max(pool, key=mean)
    log(f"best candidate #{best['id']}: val={mean(best):.2f} after {used} rollouts, pool size {len(pool)}")
    return best, used


def gepa_part() -> None:
    say("B. GEPA from scratch: reflect, mutate, keep a Pareto front")
    t = VAL[2]
    ans = student(SEED_PROMPT, t)
    print(f"seed prompt : {SEED_PROMPT}")
    print(f"task        : {t['q']}")
    print(f"answer      : {ans}")
    print(f"metric      : score={metric(t, ans)[0]:.1f}  feedback={metric(t, ans)[1]}\n")
    best, _ = gepa()
    print("evolved prompt:")
    for line in best["prompt"]:
        print("   -", line)
    print("answer now  :", student(best["prompt"], t))
    mean = lambda c: sum(c["scores"]) / len(VAL)
    no_merge, used = gepa(merge=False, verbose=False)
    print(f"\nsame run without the merge step: best val={mean(no_merge):.2f} after {used} rollouts "
          f"(a rewritten prompt holds at most {KEEP + 1} rules, so no single lineage ever holds all four)")


def main():
    dspy = _import_dspy()
    if dspy is not None:
        dspy_part(dspy)
    else:
        print("Part A skipped. The code in dspy_part() is exact for dspy 2.6; Part B shows the same idea.")
    gepa_part()


if __name__ == "__main__":
    main()
