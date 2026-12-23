"""Chapter 25 - The coordinator agent, built one job at a time.

What it teaches
  A coordinator does six jobs. Each one is a method on the Coordinator class:
    1. triage    how much effort does this request deserve? (0, 1 or many workers)
    2. plan      split the request into independent sub-tasks
    3. brief     write each worker a brief: objective, context, output format,
                 boundaries, budget
    4. dispatch  run the workers in parallel threads; validate each result against
                 the result contract; retry once with a sharper brief; fall back
    5. merge     join the findings into one answer, every claim with a citation [n]
    6. decide    done, one more round, or stop and report the gap?
  A ledger records model calls and tokens per agent, so the bill is visible.

Run:  python3 -m chapters.ch25_coordinator
      python3 -m chapters.ch25_coordinator "What was the one-year return of GOLD?"

What ran for real: the Coordinator class, threads, contract validation, retries,
fallback, merging, token accounting, and the tools (seeded synthetic market).
What is scripted: the model. Small Python rules stand in for the planner, the
workers and the writer (ScriptedLLM), so the trace is identical on every machine.
One worker is made to answer in prose on its first try and one tool is made to
fail, so you can watch a retry and a fallback happen.

Experiment: set MAX_WORKERS = 1 and compare wall time; set TOKEN_BUDGET = 300
and watch the coordinator stop early; remove "Return ONLY JSON" from the retry.
Education, not investment advice. The tickers are made up.
"""
from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from common.agent import Agent, ScriptedLLM, tool
from common.market import get_prices

QUESTION = ("Compare ALFA, BANK and GOLD over the last year: which paid best for its risk, "
            "how did they move together, and was there news?")
MAX_WORKERS = 4          # threads running at the same time
MAX_ATTEMPTS = 2         # first try + one retry per sub-task
TOKEN_BUDGET = 4000      # whole request, all agents
PRICES = get_prices()


# ------------------------------------------------------------ tools for workers
def _window(ticker: str) -> np.ndarray:
    return PRICES.close[-253:, PRICES.tickers.index(ticker)]


@tool
def ticker_stats(ticker: str) -> dict:
    """One-year return and annualised volatility (in %) for one ticker."""
    time.sleep(0.05)
    c = _window(ticker)
    d = c[1:] / c[:-1] - 1
    return {"ticker": ticker, "return_pct": round(float(c[-1] / c[0] - 1) * 100, 1),
            "vol_pct": round(float(d.std(ddof=1) * np.sqrt(252)) * 100, 1)}


@tool
def correlation(tickers: str) -> dict:
    """Pairwise correlation of daily returns over one year. tickers = 'AAA,BBB,CCC'."""
    time.sleep(0.05)
    names = tickers.split(",")
    r = np.column_stack([_window(t)[1:] / _window(t)[:-1] - 1 for t in names])
    cm = np.corrcoef(r, rowvar=False)
    return {f"{a}-{b}": round(float(cm[i, j]), 2)
            for i, a in enumerate(names) for j, b in enumerate(names) if i < j}


@tool
def headlines(ticker: str) -> list:
    """Recent headlines for a ticker."""
    raise TimeoutError("news feed did not answer in 2 s")     # this demo's planted failure


TOOLBOX = {t.name: t for t in (ticker_stats, correlation, headlines)}


def tickers_in(text: str) -> list[str]:
    return [w for w in dict.fromkeys(re.findall(r"[A-Z]{3,4}", text)) if w in PRICES.tickers]


# ------------------------------------------------------------ data shapes
@dataclass
class SubTask:
    id: str
    objective: str
    tool: str                       # the one tool this worker may use
    arg: str


@dataclass
class Brief:
    objective: str                  # one sentence, one deliverable
    context: str                    # what the worker cannot know by itself
    output_format: str              # the result contract, spelled out
    boundaries: str                 # what NOT to do
    budget: int                     # max loop steps for this worker

    def text(self) -> str:
        return (f"OBJECTIVE: {self.objective}\nCONTEXT: {self.context}\n"
                f"OUTPUT: {self.output_format}\nBOUNDARIES: {self.boundaries}\n"
                f"BUDGET: at most {self.budget} steps")


CONTRACT = 'JSON {"status": "ok"|"failed", "findings": [{"claim": str, "source": str}], "note": str}'


def check_contract(raw: str) -> dict:
    """Parse and validate a worker's reply. Raises ValueError with a reason the retry can quote."""
    try:
        r = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError("reply was not JSON")
    if r.get("status") not in ("ok", "failed") or not isinstance(r.get("findings"), list):
        raise ValueError("missing status or findings")
    if r["status"] == "ok" and not all(f.get("claim") and f.get("source") for f in r["findings"]):
        raise ValueError("a finding has no source")
    return r


@dataclass
class Ledger:
    rows: list = field(default_factory=list)

    def add(self, who: str, calls: int, tokens: int):
        self.rows.append((who, calls, tokens))

    @property
    def tokens(self) -> int:
        return sum(r[2] for r in self.rows)


# ------------------------------------------------------------ scripted "brains"
def planner_brain(messages):
    """Stand-in for the planning call: one sub-task per independent piece of work."""
    q = messages[-1]["content"]
    names = tickers_in(q)
    plan = [{"id": f"stats-{t}", "objective": f"One-year return and volatility of {t}",
             "tool": "ticker_stats", "arg": t} for t in names]
    if len(names) > 1 and re.search(r"together|correlat", q):
        plan.append({"id": "corr", "objective": "Correlation of daily returns between " + ", ".join(names),
                     "tool": "correlation", "arg": ",".join(names)})
    if "news" in q:
        plan.append({"id": "news", "objective": f"Recent headlines for {names[0]}",
                     "tool": "headlines", "arg": names[0]})
    return json.dumps(plan)


def worker_brain(task: SubTask):
    """Stand-in for a worker model: one tool call, then a reply in the contract."""
    def step(messages):
        obs = [m["content"] for m in messages if m["role"] == "tool"]
        if not obs:
            key = "tickers" if task.tool == "correlation" else "ticker"
            return {"tool": task.tool, "args": {key: task.arg}}
        src = f"{task.tool}({task.arg})"
        if obs[0].startswith("error"):
            return json.dumps({"status": "failed", "findings": [], "note": obs[0]})
        data = json.loads(obs[0])
        if task.tool == "ticker_stats":
            claims = [f"{task.arg} returned {data['return_pct']}% with {data['vol_pct']}% volatility"]
        else:
            claims = [f"{pair} correlation {v}" for pair, v in data.items()]
        if task.arg == "BANK" and "Return ONLY JSON" not in messages[1]["content"]:
            return "Sure! " + claims[0] + "."           # planted: prose instead of the contract
        return json.dumps({"status": "ok", "findings": [{"claim": c, "source": src} for c in claims], "note": ""})
    return step


def writer_brain(messages):
    """Stand-in for the merge call: writes from the numbered findings it was given, nothing else."""
    body = messages[-1]["content"]
    found = re.findall(r"\[(\d+)\] (\w+) returned (-?[\d.]+)% with ([\d.]+)% volatility", body)
    lines = [m for m in re.findall(r"\[\d+\] .+", body)]
    out = []
    if len(found) == 1:
        n, t, ret, vol = found[0]
        out.append(f"{t} returned {ret}% over one year with {vol}% volatility [{n}].")
    elif found:
        best = max(found, key=lambda f: float(f[2]) / float(f[3]))
        out.append(f"{best[1]} paid best for its risk: {best[2]}% return on {best[3]}% volatility, "
                   f"ratio {float(best[2]) / float(best[3]):.2f} [{best[0]}].")
        out += [f"{f[1]}: {f[2]}% on {f[3]}% [{f[0]}]." for f in found if f is not best]
    out += [re.sub(r"\[(\d+)\] (.+)", r"\2 [\1].", ln) for ln in lines if "correlation" in ln]
    gaps = re.findall(r"GAP: (.+)", body)
    out += [f"Not answered: {g}." for g in gaps]
    return " ".join(out)


# ------------------------------------------------------------ the coordinator
class Coordinator:
    def __init__(self, show=print):
        self.ledger, self.show = Ledger(), show

    # 1. triage: cheap rules first. Count what the request names before spending a model call.
    def triage(self, q: str) -> str:
        n, wide = len(tickers_in(q)), bool(re.search(r"together|correlat|news|compare", q))
        effort = "direct" if n <= 1 and not wide else "team" if n <= 4 else "large"
        self.show(f"1 TRIAGE   {n} ticker(s), wide={wide} -> effort = {effort}")
        return effort

    # 2. plan: one model call that returns JSON. Sub-tasks must not depend on each other.
    def plan(self, q: str) -> list[SubTask]:
        planner = Agent("planner", "Split the request into independent sub-tasks. Return a JSON list.",
                        llm=ScriptedLLM([planner_brain]))
        res = planner.run(q)
        self.ledger.add("coordinator.plan", 1, res.tokens)
        tasks = [SubTask(**t) for t in json.loads(res.output)]
        self.show(f"2 PLAN     {len(tasks)} sub-tasks: " + ", ".join(t.id for t in tasks))
        return tasks

    # 3. brief: the worker starts with an empty context. The brief is all it knows.
    def brief(self, t: SubTask, q: str, retry_reason: str = "") -> Brief:
        fmt = CONTRACT + (f". Return ONLY JSON, no other text (last reply rejected: {retry_reason})"
                          if retry_reason else "")
        return Brief(objective=t.objective + ".",
                     context=f"Part of a larger question: '{q[:60]}...'. Others cover the other parts.",
                     output_format=fmt,
                     boundaries=f"Use only the tool {t.tool}. Do not compare, rank or advise.",
                     budget=3)

    # 4a. one worker: run, validate, retry once, else report failure in the same contract
    def run_one(self, t: SubTask, q: str) -> dict:
        reason = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            b = self.brief(t, q, reason)
            worker = Agent(f"worker.{t.id}", "You are a worker. Do exactly what the brief says.",
                           [TOOLBOX[t.tool]], llm=ScriptedLLM([worker_brain(t)]), max_steps=b.budget)
            res = worker.run(b.text())
            self.ledger.add(f"worker.{t.id}#{attempt}", 2, res.tokens)
            try:
                r = check_contract(res.output)
            except ValueError as e:
                reason = str(e)
                self.show(f"           {t.id}: attempt {attempt} rejected ({reason})")
                continue
            if r["status"] == "ok":
                return {"id": t.id, "attempts": attempt, **r}
            reason = r["note"]
            self.show(f"           {t.id}: attempt {attempt} failed ({reason[:48]})")
        # fallback: no second source exists here, so the gap is reported in the same contract
        return {"id": t.id, "attempts": MAX_ATTEMPTS, "status": "failed", "findings": [], "note": reason}

    # 4b. dispatch: all workers at once, results back in plan order
    def dispatch(self, tasks: list[SubTask], q: str) -> list[dict]:
        self.show(f"4 DISPATCH {len(tasks)} workers, {MAX_WORKERS} threads")
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            results = list(pool.map(lambda t: self.run_one(t, q), tasks))
        for r in results:
            self.show(f"           {r['id']:<11} {r['status']:<6} attempts={r['attempts']} "
                      f"findings={len(r['findings'])}")
        self.show(f"           wall time {1e3 * (time.perf_counter() - t0):.0f} ms")
        return results

    # 5. merge: number the sources in code, then let the writer use only those numbers
    def merge(self, q: str, results: list[dict]) -> str:
        sources, lines = [], []
        for r in results:
            for f in r["findings"]:
                if f["source"] not in sources:
                    sources.append(f["source"])
                lines.append(f"[{sources.index(f['source']) + 1}] {f['claim']}")
            if r["status"] == "failed":
                lines.append(f"GAP: {r['id']} ({r['note'][:60]})")
        writer = Agent("writer", "Answer from the numbered findings only. Cite [n] after every claim. "
                       "Name every GAP.", llm=ScriptedLLM([writer_brain]))
        res = writer.run(f"QUESTION: {q}\nFINDINGS:\n" + "\n".join(lines))
        self.ledger.add("coordinator.merge", 1, res.tokens)
        refs = "\n".join(f"  [{i}] {s}" for i, s in enumerate(sources, 1))
        self.show(f"5 MERGE    {len(lines)} lines in, {len(sources)} sources")
        return res.output + "\nSources:\n" + refs

    # 6. decide: stop when every sub-task is answered, or when another round cannot help
    def decide(self, results: list[dict]) -> str:
        failed = [r["id"] for r in results if r["status"] == "failed"]
        if not failed:
            verdict = "done"
        elif self.ledger.tokens > TOKEN_BUDGET:
            verdict = "stop: budget spent, report gaps " + str(failed)
        else:
            verdict = "done with gaps " + str(failed) + " (retries used; a human or another source is needed)"
        self.show(f"6 DECIDE   {verdict}")
        return verdict

    def run(self, q: str) -> str:
        effort = self.triage(q)
        if effort == "direct":                       # one ticker, one fact: no team, no plan
            t = SubTask("direct", "Answer directly", "ticker_stats", (tickers_in(q) or ["MKT"])[0])
            results = [self.run_one(t, q)]
        else:
            tasks = self.plan(q)
            if effort == "large":                    # cap the team; the rest waits for round 2
                tasks = tasks[:MAX_WORKERS + 1]
            self.show("3 BRIEF    example brief sent to the first worker:")
            self.show("           " + self.brief(tasks[0], q).text().replace("\n", "\n           "))
            results = self.dispatch(tasks, q)
        answer = self.merge(q, results)
        self.decide(results)
        return answer


def main():
    q = " ".join(sys.argv[1:]) or QUESTION
    print(f"REQUEST: {q}\n")
    c = Coordinator()
    answer = c.run(q)
    print("\nANSWER\n" + answer)
    print(f"\nLEDGER (tokens = words here){'':>6}calls  tokens")
    for who, calls, tokens in c.ledger.rows:
        print(f"  {who:<30}{calls:>5}{tokens:>8}")
    workers = sum(r[2] for r in c.ledger.rows if r[0].startswith("worker"))
    print(f"  {'TOTAL':<30}{sum(r[1] for r in c.ledger.rows):>5}{c.ledger.tokens:>8}"
          f"   (workers {100 * workers // c.ledger.tokens}%, budget {TOKEN_BUDGET})")


if __name__ == "__main__":
    main()
