"""Chapter 24 - Multi-agent patterns in miniature, with the token bill.

What it teaches
  One question, answered five ways on the same small runtime (common/agent.py):
    0. single agent          one loop, one context, tools called in turn
    1. pipeline              A -> B -> C, each output is the next input
    2. fan-out / gather      N workers in parallel threads, code joins the results
    3. orchestrator-worker   a lead agent calls workers as tools and writes the answer
    4. generator-critic      a writer drafts, a critic checks, loop with a round limit
  After each run the file prints how many model calls and tokens it used, so you
  can see where the multi-agent bill comes from: every extra agent re-reads its
  own instructions and its own history.

Run:  python3 -m chapters.ch24_patterns

What ran for real: the agent loops, the tools (numbers come from the seeded
synthetic market in common/market.py), the threads, the token counting.
What is scripted: the "model". ScriptedLLM replays small Python rules so the
output is the same on every machine. Token counts are word counts, good enough
to compare patterns with each other, not to predict a real invoice.

Experiment: change QUESTION to name 1 ticker or 6 and watch the bill;
set MAX_ROUNDS = 1 and see the critic loop stop with an open issue.
Education, not investment advice. The tickers are made up.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common.agent import Agent, ScriptedLLM, tool
from common.market import get_prices

QUESTION = "Compare ALFA, BANK and GOLD over the last year: return and risk."
MAX_ROUNDS = 3
DISCLAIMER = "Education, not investment advice."
PRICES = get_prices()


# ------------------------------------------------------------ the one tool
@tool
def ticker_stats(ticker: str) -> dict:
    """One-year return, annualised volatility and max drawdown (all in %) for one ticker."""
    time.sleep(0.05)                       # stands in for a slow data call
    c = PRICES.close[-253:, PRICES.tickers.index(ticker)]
    daily = c[1:] / c[:-1] - 1
    peak = np.maximum.accumulate(c)
    return {"ticker": ticker, "return_pct": round(float(c[-1] / c[0] - 1) * 100, 1),
            "vol_pct": round(float(daily.std(ddof=1) * np.sqrt(252)) * 100, 1),
            "max_drawdown_pct": round(float((c / peak - 1).min()) * 100, 1)}


def tickers_in(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Z]{3,4}", text) if w in PRICES.tickers]


def line(d: dict) -> str:
    return (f"{d['ticker']}: return {d['return_pct']}%, vol {d['vol_pct']}%, "
            f"max drawdown {d['max_drawdown_pct']}%")


def verdict(rows: list[dict]) -> str:
    best = max(rows, key=lambda d: d["return_pct"] / d["vol_pct"])
    return f"Best return per unit of risk: {best['ticker']} ({best['return_pct'] / best['vol_pct']:.2f})."


def tool_results(messages: list[dict]) -> list[dict]:
    return [json.loads(m["content"]) for m in messages if m["role"] == "tool" and m["content"].startswith("{")]


# ------------------------------------------------------------ scripted "brains"
def looker_brain(messages):
    """Call ticker_stats for each ticker in the task, then report the lines."""
    todo, seen = tickers_in(messages[1]["content"]), tool_results(messages)
    if len(seen) < len(todo):
        return {"tool": "ticker_stats", "args": {"ticker": todo[len(seen)]}}
    return "\n".join(line(d) for d in seen) + "\n" + verdict(seen) if len(seen) > 1 else line(seen[0])


def make_worker(name: str) -> Agent:
    # A new ScriptedLLM per agent: every agent has its own context and its own counter.
    return Agent(name, "You look up statistics for the ticker in the task. Report one line.",
                 [ticker_stats], llm=ScriptedLLM([looker_brain]))


class Bill:
    """Adds up model calls and tokens over every agent that took part."""
    def __init__(self):
        self.calls = self.tokens = 0

    def add(self, res):
        self.calls += sum(1 for s in res.steps if s.kind in ("model", "final"))
        self.tokens += res.tokens
        return res


# ------------------------------------------------------------ 0. single agent
def single_agent(q: str):
    bill = Bill()
    a = Agent("solo", "You are an analyst. Use ticker_stats for every ticker, then compare.",
              [ticker_stats], llm=ScriptedLLM([looker_brain]))
    return bill.add(a.run(q)).output, bill


# ------------------------------------------------------------ 1. pipeline
def pipeline(q: str):
    """extract -> compute -> write. The order is fixed in code, not chosen by a model."""
    bill = Bill()
    extract = Agent("extract", "List the tickers in the request, comma separated.",
                    llm=ScriptedLLM([lambda m: ", ".join(tickers_in(m[-1]["content"]))]))
    compute = make_worker("compute")
    write = Agent("write", "Turn the statistics into two sentences for a client.",
                  llm=ScriptedLLM([lambda m: m[-1]["content"].replace("\n", " ") + " " + DISCLAIMER]))
    out = q
    for agent in (extract, compute, write):
        out = bill.add(agent.run(out)).output          # the only thing passed on is the output text
    return out, bill


# ------------------------------------------------------------ 2. fan-out / gather
def fan_out_gather(q: str):
    """One worker per ticker, all at once. Gathering is plain code here."""
    bill = Bill()
    names = tickers_in(q)
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        futures = [pool.submit(make_worker(f"w-{t}").run, f"Statistics for {t}") for t in names]
        results = [bill.add(f.result()) for f in futures]         # same order as names
    return "\n".join(r.output for r in results), bill


# ------------------------------------------------------------ 3. orchestrator-worker
def orchestrator_worker(q: str):
    """The lead decides at run time which workers to call. Workers are tools to it."""
    bill = Bill()

    @tool
    def ask_worker(task: str) -> str:
        """Give one narrow task to a fresh worker and get back a one-line result."""
        return bill.add(make_worker("worker").run(task)).output

    def lead_brain(messages):
        todo = tickers_in(messages[1]["content"])
        got = [m["content"] for m in messages if m["role"] == "tool"]
        if len(got) < len(todo):
            return {"tool": "ask_worker", "args": {"task": f"Statistics for {todo[len(got)]} only."}}
        rows = [dict(zip(("return_pct", "vol_pct"), map(float, re.findall(r"(-?[\d.]+)%", g)[:2])),
                     ticker=g.split(":")[0]) for g in got]
        return "\n".join(got) + "\n" + verdict(rows)

    lead = Agent("lead", "Split the question into one task per ticker, delegate, then compare.",
                 [ask_worker], llm=ScriptedLLM([lead_brain]))
    return bill.add(lead.run(q)).output, bill


# ------------------------------------------------------------ 4. generator-critic
def generator_critic(q: str):
    """Writer and critic are separate agents. The loop is code with a hard round limit."""
    bill = Bill()
    facts, gathered = fan_out_gather(q)                # the writer needs facts before it can write
    bill.calls, bill.tokens = gathered.calls, gathered.tokens

    def writer_brain(messages):
        task = messages[-1]["content"]
        draft = "ALFA, BANK and GOLD all had a good year."            # round 1: vague on purpose
        if "numbers" in task:
            draft = facts.replace("\n", " ")
        if "disclaimer" in task:
            draft = facts.replace("\n", " ") + " " + DISCLAIMER
        return draft

    def critic_brain(messages):
        draft, issues = messages[-1]["content"], []
        if not re.search(r"\d", draft):
            issues.append("add the numbers")
        elif DISCLAIMER not in draft:
            issues.append("add the disclaimer line")
        return json.dumps({"ok": not issues, "issues": issues})

    writer = Agent("writer", "Write the comparison.", llm=ScriptedLLM([writer_brain]))
    critic = Agent("critic", "Check the draft. Return JSON {ok, issues}.", llm=ScriptedLLM([critic_brain]))
    task, draft = f"Write: {q}", ""
    for rnd in range(1, MAX_ROUNDS + 1):
        draft = bill.add(writer.run(task)).output
        review = json.loads(bill.add(critic.run(draft)).output)
        print(f"   round {rnd}: critic says {'OK' if review['ok'] else review['issues']}")
        if review["ok"]:
            break
        task = f"Write: {q}\nFix: {'; '.join(review['issues'])}. Keep earlier fixes (numbers)."
    else:
        draft += "  [stopped at round limit with open issues]"
    return draft, bill


def main():
    print(f"QUESTION: {QUESTION}\n")
    rows = []
    for name, fn in [("0 single agent", single_agent), ("1 pipeline", pipeline),
                     ("2 fan-out/gather", fan_out_gather), ("3 orchestrator-worker", orchestrator_worker),
                     ("4 generator-critic", generator_critic)]:
        print(f"--- {name} " + "-" * (58 - len(name)))
        t0 = time.perf_counter()
        out, bill = fn(QUESTION)
        ms = (time.perf_counter() - t0) * 1e3
        print("   " + out.replace("\n", "\n   "))
        rows.append((name, bill.calls, bill.tokens, ms))
        print()
    base = rows[0][2]
    print(f"{'pattern':<24}{'model calls':>12}{'tokens':>9}{'vs single':>11}{'wall ms':>9}")
    for name, calls, tokens, ms in rows:
        print(f"{name:<24}{calls:>12}{tokens:>9}{tokens / base:>10.1f}x{ms:>9.0f}")
    print("\nRead the table: fan-out is the fastest (the three slow tool calls overlap) and the")
    print("orchestrator is the dearest (the lead re-reads its history on every delegation).")
    print("This toy has tiny contexts. Anthropic measured about 4x the tokens of a chat for one")
    print("agent and about 15x for its multi-agent research system, where contexts are large.")


if __name__ == "__main__":
    main()
