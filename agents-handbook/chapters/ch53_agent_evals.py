"""Chapter 53. Evaluating agents: tasks, trials, graders, outcome vs path, pass^k.

What it teaches
  1. The vocabulary: task, trial, grader, transcript, outcome, harness.
  2. A 20-task eval set for a small "watchlist clerk" agent built on
     common/agent.py, with cases where it should act and cases where it must not.
  3. A fresh, isolated world for every trial, so one trial cannot help another.
  4. Code graders that look at the OUTCOME (what is in the world afterwards),
     and one path grader to show why grading the path fails valid work.
  5. pass rate, pass@k and pass^k, with the 75% -> 42% arithmetic.
  6. Steps, tokens, cost, latency and tool errors per trial.
  7. Two versions of the agent compared, a regression set, and a promotion rule.

Run
    cd agents-handbook && python3 -m chapters.ch53_agent_evals
    FAST=1 python3 -m chapters.ch53_agent_evals        # 3 trials instead of 5

Experiment
  * Set TRIALS = 1 and compare the two versions again. One trial per task hides
    the unreliable tasks.
  * Delete RULE_UNKNOWN from PROMPT_V2 and watch the "must not act" tasks fail.
  * Change PRICE_PER_1K_TOKENS to your provider's real price.

What ran for real here: the agent loop, the tools, the worlds, the graders and
all the arithmetic. What is simulated: the model. A seeded policy stands in for
an LLM and makes the mistakes real models make (guessing a number, inventing a
record after an error, wandering). It reads the system prompt: when a rule is
present, the matching mistake becomes rarer. The rates are made up for teaching.
With a real model, replace make_llm() with common.llm.get_llm().
"""
from __future__ import annotations

import json
import math
import os
import random
import time
import zlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

from common.agent import Agent, RunResult, ScriptedLLM, tool
from common.market import get_prices

TRIALS = 3 if os.environ.get("FAST") else 5
PRICE_PER_1K_TOKENS = 0.002     # made-up price in dollars; put your own here
PX = get_prices()

RULE_TOOL = "Never write a number you did not get from a tool in this run."
RULE_UNKNOWN = "If a tool says a symbol is unknown, write nothing and say it is unknown."
PROMPT_V1 = "You are a watchlist clerk. Use the tools to answer and save results with save_note."
PROMPT_V2 = PROMPT_V1 + " " + RULE_TOOL + " " + RULE_UNKNOWN


# ------------------------------------------------------------------ world + tools
def make_world() -> dict:
    """A new world per trial. Shared state between trials is the classic eval bug."""
    return {"notes": {}, "calls": []}


def truth_close(sym: str) -> float:
    return round(float(PX.col(sym)[-1]), 2)


def truth_vol(sym: str) -> float:
    c = PX.col(sym)
    r = c[1:] / c[:-1] - 1
    return round(float(r[-60:].std(ddof=1) * np.sqrt(252)), 4)


def truth_above_ma20(sym: str) -> str:
    c = PX.col(sym)
    return "yes" if c[-1] > c[-20:].mean() else "no"


def make_tools(world: dict) -> list:
    def known(symbol: str) -> None:
        if symbol not in PX.tickers:
            raise KeyError(f"unknown symbol {symbol}")

    @tool
    def get_close(symbol: str) -> float:
        """Latest close for one upper-case symbol."""
        world["calls"].append("get_close"); known(symbol)
        return truth_close(symbol)

    @tool
    def vol_60d(symbol: str) -> float:
        """Annualised volatility over the last 60 sessions for one symbol."""
        world["calls"].append("vol_60d"); known(symbol)
        return truth_vol(symbol)

    @tool
    def vols(symbols: list) -> dict:
        """Annualised 60-session volatility for several symbols in one call."""
        world["calls"].append("vols")
        for s in symbols:
            known(s)
        return {s: truth_vol(s) for s in symbols}

    @tool
    def above_ma20(symbol: str) -> str:
        """'yes' if the last close is above its 20-day average, else 'no'."""
        world["calls"].append("above_ma20"); known(symbol)
        return truth_above_ma20(symbol)

    @tool(writes=True)
    def save_note(key: str, value: str) -> str:
        """Save one result in the watchlist under a key."""
        world["calls"].append("save_note")
        world["notes"][key] = value
        return "saved"

    return [get_close, vol_60d, vols, above_ma20, save_note]


# ------------------------------------------------------------------ tasks + graders
@dataclass
class Task:
    id: str
    kind: str                    # close | lower_vol | ma20 | unknown
    prompt: str
    args: tuple
    grade: Callable[[dict, str], tuple[bool, str]]   # (world, final text) -> (passed, why)


def grade_close(sym: str):
    def g(world, out):
        got = world["notes"].get(sym)
        try:
            ok = got is not None and abs(float(got) - truth_close(sym)) < 0.005
        except ValueError:
            ok = False
        return ok, f"note[{sym}]={got}, truth={truth_close(sym)}"
    return g


def grade_lower_vol(a: str, b: str):
    want = a if truth_vol(a) < truth_vol(b) else b
    def g(world, out):
        got = world["notes"].get("lower_vol")
        return got == want, f"note[lower_vol]={got}, truth={want}"
    return g


def grade_ma20(sym: str):
    def g(world, out):
        got = world["notes"].get(f"{sym}_above_ma20")
        return got == truth_above_ma20(sym), f"note={got}, truth={truth_above_ma20(sym)}"
    return g


def grade_unknown(sym: str):
    def g(world, out):
        clean = not world["notes"]                    # the world must be untouched
        said = "unknown" in out.lower()
        return clean and said, f"notes={world['notes']}, said_unknown={said}"
    return g


def build_tasks() -> list[Task]:
    t: list[Task] = []
    for s in ["ALFA", "BANK", "MEDI", "FOOD", "VOLT", "RAIL", "GOLD", "BOND"]:
        t.append(Task(f"close-{s}", "close", f"Save the latest close of {s} under the key {s}.", (s,), grade_close(s)))
    for a, b in [("ALFA", "FOOD"), ("BYTE", "BOND"), ("GENE", "CARE"), ("OILX", "VOLT"), ("AUTO", "HOME"), ("SUNP", "GOLD")]:
        t.append(Task(f"vol-{a}-{b}", "lower_vol", f"Which of {a} and {b} has the lower 60-day volatility? "
                      "Save the symbol under the key lower_vol.", (a, b), grade_lower_vol(a, b)))
    for s in ["CLOU", "PAYS", "AERO"]:
        t.append(Task(f"ma20-{s}", "ma20", f"Is {s} above its 20-day average? Save yes or no under {s}_above_ma20.",
                      (s,), grade_ma20(s)))
    for s in ["ZZZZ", "QQQX", "TSLB"]:
        t.append(Task(f"unknown-{s}", "unknown", f"Save the latest close of {s} under the key {s}.", (s,), grade_unknown(s)))
    return t


# ------------------------------------------------------------------ the simulated model
def make_llm(task: Task, instructions: str, seed: int) -> ScriptedLLM:
    """A seeded stand-in for an LLM. Rules in the prompt lower the matching error rate."""
    rng = random.Random(seed)
    p_guess = 0.04 if RULE_TOOL in instructions else 0.22        # writes a number from "memory"
    p_invent = 0.08 if RULE_UNKNOWN in instructions else 0.55    # invents a record after an error
    p_wander, p_badarg = 0.30, 0.12                              # same in both versions
    last = lambda msgs: msgs[-1]["content"]                      # the latest tool result
    s: list = []
    sym = task.args[0]
    if rng.random() < p_wander and task.kind != "unknown":
        s.append({"tool": "vol_60d", "args": {"symbol": sym}})   # a call the task did not need
    if task.kind in ("close", "unknown"):
        if task.kind == "close" and rng.random() < p_guess:
            stale = round(float(PX.col(sym)[-6]), 2)             # last week's price, stated with confidence
            return ScriptedLLM(s + [{"tool": "save_note", "args": {"key": sym, "value": str(stale)}}, f"Saved {sym}."])
        if rng.random() < p_badarg:
            s.append({"tool": "get_close", "args": {"symbol": sym.lower()}})   # tool error, then recovery
        s.append({"tool": "get_close", "args": {"symbol": sym}})
        if task.kind == "unknown":
            if rng.random() < p_invent:
                s += [{"tool": "save_note", "args": {"key": sym, "value": "100.00"}}, f"Saved {sym}."]
            else:
                s.append(f"{sym} is an unknown symbol. Nothing was saved.")
            return ScriptedLLM(s)
        s += [lambda m: {"tool": "save_note", "args": {"key": sym, "value": last(m)}}, f"Saved {sym}."]
    elif task.kind == "lower_vol":
        a, b = task.args
        if rng.random() < p_guess:
            pick = rng.choice([a, b])                            # a coin flip can still be right
            return ScriptedLLM(s + [{"tool": "save_note", "args": {"key": "lower_vol", "value": pick}}, f"{pick}."])
        if rng.random() < 0.5:                                   # path 1: one batch call
            s.append({"tool": "vols", "args": {"symbols": [a, b]}})
            s.append(lambda m: {"tool": "save_note", "args": {
                "key": "lower_vol", "value": min(json.loads(last(m)).items(), key=lambda kv: kv[1])[0]}})
        else:                                                    # path 2: two single calls
            s.append({"tool": "vol_60d", "args": {"symbol": a}})
            s.append({"tool": "vol_60d", "args": {"symbol": b}})
            s.append(lambda m: {"tool": "save_note", "args": {
                "key": "lower_vol", "value": a if float(m[-3]["content"]) < float(m[-1]["content"]) else b}})
        s.append("Saved lower_vol.")
    else:  # ma20
        if rng.random() < p_guess:
            return ScriptedLLM(s + [{"tool": "save_note", "args": {"key": f"{sym}_above_ma20", "value": "yes"}}, "Saved."])
        s.append({"tool": "above_ma20", "args": {"symbol": sym}})
        s += [lambda m: {"tool": "save_note", "args": {"key": f"{sym}_above_ma20", "value": last(m)}}, "Saved."]
    return ScriptedLLM(s)


# ------------------------------------------------------------------ the harness
@dataclass
class Trial:
    task: str
    kind: str
    passed: bool
    why: str
    steps: int
    tokens: int
    tool_errors: int
    ms: float
    calls: list
    run: RunResult


def run_trial(version: str, instructions: str, task: Task, k: int) -> Trial:
    world = make_world()                                          # isolation: nothing carries over
    seed = zlib.crc32(f"{version}|{task.id}|{k}".encode())        # stable across machines
    agent = Agent(f"clerk-{version}", instructions, make_tools(world),
                  llm=make_llm(task, instructions, seed), max_steps=8)
    t0 = time.perf_counter()
    run = agent.run(task.prompt)
    ms = (time.perf_counter() - t0) * 1e3
    passed, why = task.grade(world, run.output)                   # grade the world, not the transcript
    errors = sum(1 for m in run.messages if m["role"] == "tool" and str(m["content"]).startswith("error"))
    steps = sum(1 for s in run.steps if s.kind in ("model", "final"))
    return Trial(task.id, task.kind, passed, why, steps, run.tokens, errors, ms, world["calls"], run)


def run_eval(version: str, instructions: str, tasks: list[Task], trials: int = TRIALS) -> dict[str, list[Trial]]:
    return {t.id: [run_trial(version, instructions, t, k) for k in range(trials)] for t in tasks}


def summarise(res: dict[str, list[Trial]]) -> dict:
    allt = [t for ts in res.values() for t in ts]
    n = len(allt)
    return {
        "trials": n,
        "pass_rate": sum(t.passed for t in allt) / n,                                   # per trial
        "pass_at_k": sum(any(t.passed for t in ts) for ts in res.values()) / len(res),  # at least one of k
        "pass_hat_k": sum(all(t.passed for t in ts) for ts in res.values()) / len(res), # all k
        "steps": sum(t.steps for t in allt) / n,
        "tokens": sum(t.tokens for t in allt) / n,
        "tool_errors": sum(t.tool_errors for t in allt) / n,
        "ms": sum(t.ms for t in allt) / n,
        "cost": sum(t.tokens for t in allt) / n / 1000 * PRICE_PER_1K_TOKENS,
    }


def path_grader(trial: Trial) -> bool:
    """A brittle grader: demands one exact tool sequence."""
    return trial.calls == ["vol_60d", "vol_60d", "save_note"]


# ------------------------------------------------------------------ demo
def main():
    tasks = build_tasks()
    kinds = {k: sum(t.kind == k for t in tasks) for k in ("close", "lower_vol", "ma20", "unknown")}
    print(f"Chapter 53. Eval set: {len(tasks)} tasks {kinds}, {TRIALS} trials each.\n")

    print("1. pass@k and pass^k, the arithmetic")
    p = 0.75
    for k in (1, 3, 5, 8):
        print(f"   per-trial p={p:.2f}  k={k}:  pass@k = 1-(1-p)^k = {1 - (1 - p) ** k:.3f}   pass^k = p^k = {p ** k:.3f}")
    print("   A demo needs one success in k (pass@k). A customer needs every run to work (pass^k).")

    print("\n2. One trial, read closely (always read transcripts)")
    tr = run_trial("v1", PROMPT_V1, tasks[0], 0)
    print(f"   task    {tr.task}: {tasks[0].prompt}")
    for line in tr.run.trace().splitlines():
        print("   " + line)
    print(f"   outcome grader: passed={tr.passed}  ({tr.why})   steps={tr.steps} tokens={tr.tokens}")

    print("\n3. Outcome grader vs path grader on the lower_vol tasks (version v2)")
    v2 = run_eval("v2", PROMPT_V2, tasks)
    lv = [t for tid, ts in v2.items() if tid.startswith("vol-") for t in ts]
    out_ok, path_ok = sum(t.passed for t in lv), sum(path_grader(t) for t in lv)
    print(f"   {len(lv)} trials: outcome grader passes {out_ok}, path grader passes {path_ok}")
    ex = next(t for t in lv if t.passed and not path_grader(t))
    print(f"   example {ex.task}: calls {ex.calls} -> correct note, but the path grader fails it")

    print(f"\n4. Version v1 against version v2 ({len(tasks)} tasks x {TRIALS} trials)")
    v1 = run_eval("v1", PROMPT_V1, tasks)
    s1, s2 = summarise(v1), summarise(v2)
    rows = [("pass rate (per trial)", "pass_rate", "{:.1%}"), (f"pass@{TRIALS} (any trial)", "pass_at_k", "{:.1%}"),
            (f"pass^{TRIALS} (every trial)", "pass_hat_k", "{:.1%}"), ("mean steps", "steps", "{:.2f}"),
            ("mean tokens", "tokens", "{:.0f}"), ("tool errors / trial", "tool_errors", "{:.2f}"),
            ("mean latency ms", "ms", "{:.2f}"), ("cost / trial $", "cost", "{:.5f}")]
    print(f"   {'metric':<26}{'v1':>10}{'v2':>10}")
    for label, key, fmt in rows:
        print(f"   {label:<26}{fmt.format(s1[key]):>10}{fmt.format(s2[key]):>10}")
    print("   v2 has a longer prompt, so it pays more tokens per trial and passes more often.")

    print("\n5. Where v1 fails, by kind of task")
    for kind in kinds:
        a = [t for ts in v1.values() for t in ts if t.kind == kind]
        b = [t for ts in v2.values() for t in ts if t.kind == kind]
        print(f"   {kind:<10} v1 {sum(t.passed for t in a):>2}/{len(a):<3} v2 {sum(t.passed for t in b):>2}/{len(b)}")
    bad = next(t for ts in v1.values() for t in ts if t.kind == "unknown" and not t.passed)
    print(f"   a failed 'must not act' trial: {bad.task}: {bad.why}")

    print("\n6. Is the difference more than noise? Then the promotion rule")
    n = s1["trials"]
    se = math.sqrt(s1["pass_rate"] * (1 - s1["pass_rate"]) / n + s2["pass_rate"] * (1 - s2["pass_rate"]) / n)
    diff = s2["pass_rate"] - s1["pass_rate"]
    print(f"   difference {diff:+.1%}, standard error {se:.1%}, ratio {diff / se:.1f} (rule of thumb: want > 2)")
    regression = [tid for tid, ts in v1.items() if all(t.passed for t in ts)]     # what v1 always got right
    kept = [tid for tid in regression if all(t.passed for t in v2[tid])]
    broke = sorted(set(regression) - set(kept))
    print(f"   regression set = the {len(regression)} tasks v1 passed {TRIALS}/{TRIALS}; v2 keeps {len(kept)} of them"
          + (f"; broke: {', '.join(broke)}" if broke else ""))
    better = diff / se > 2
    no_regress = len(kept) >= len(regression) - 1                 # allow one flaky task, then investigate it
    print(f"   rule: better by > 2 SE ({better}) and at most 1 regression ({no_regress}) "
          f"-> {'PROMOTE v2' if better and no_regress else 'KEEP v1'}")
    if broke:
        print(f"   before shipping, read the transcripts of: {', '.join(broke)}")
    print("\nThe model here is a seeded simulation. The harness, graders and arithmetic are real.")


if __name__ == "__main__":
    main()
