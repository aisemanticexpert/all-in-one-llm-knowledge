"""Chapter 15 - Send fan-out, subgraphs, the functional API, retries, durable execution.

What it teaches
  Part 1  Send: map-reduce. A router returns one Send per item, the target node runs
          once per Send in the same step, a reducer collects the results.
  Part 2  subgraphs: a compiled graph used as a node (shared state keys), and a graph
          called from inside a node (different state, you translate in and out).
  Part 3  functional API: @entrypoint is the workflow, @task is one saved unit of work.
          Normal Python control flow, same checkpointer, same interrupt().
  Part 4  RetryPolicy: the default retry_on retries ConnectionError but NOT ValueError.
  Part 5  durable execution: a run that crashes at step 2 resumes at step 2.
          A task that finished is not run again, so side effects belong in tasks.

Run:  python3 -m chapters.ch15_langgraph_advanced

Everything runs for real on the installed langgraph, offline. No model is needed:
the "workers" are small functions over the made-up market in common/market.py
(synthetic prices, made-up tickers; education, not investment advice).

To experiment:
  * Part 1: remove `Annotated[..., operator.add]` from `results` and read the error;
  * Part 3: turn `fetch_close` into a plain function (delete @task) and count its calls again;
  * Part 4: raise TimeoutError instead of ConnectionError (it is an OSError: not retried).
"""
from __future__ import annotations

import operator
import warnings
from typing import Annotated

from typing_extensions import TypedDict

from common.market import get_prices
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.func import entrypoint, task
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, RetryPolicy, Send, interrupt

warnings.simplefilter("ignore")

PRICES = get_prices()                                         # seeded synthetic market, same on every machine


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


def total_return(ticker: str) -> float:
    """Percent change from the first close to the last. Maths lives in code, not in a model."""
    col = PRICES.close[:, PRICES.tickers.index(ticker)]
    return round(float(col[-1] / col[0] - 1) * 100, 1)


# ------------------------------------------------------------ part 1: Send
class Scan(TypedDict):
    tickers: list[str]
    results: Annotated[list[dict], operator.add]              # every worker appends here
    best: str


def fan_out(state: Scan):
    """A router that returns Send objects instead of a node name.
    Send(node, arg): run `node` with `arg` as ITS input. One Send = one run of the node."""
    return [Send("analyse", {"ticker": t}) for t in state["tickers"]]


def analyse(state: dict):
    # `state` here is the Send payload ({"ticker": ...}), not the graph state.
    return {"results": [{"ticker": state["ticker"], "ret": total_return(state["ticker"])}]}


def pick_best(state: Scan):
    # Runs once, after ALL analyse runs of the step have been merged by the reducer.
    top = max(state["results"], key=lambda r: r["ret"])
    return {"best": f"{top['ticker']} ({top['ret']}%)"}


def build_scan():
    g = StateGraph(Scan)
    g.add_node("analyse", analyse)
    g.add_node("pick_best", pick_best)
    g.add_conditional_edges(START, fan_out, ["analyse"])      # the list names where Sends may go
    g.add_edge("analyse", "pick_best")
    g.add_edge("pick_best", END)
    return g.compile()


def part1_send():
    say("1. Send: map-reduce fan-out")
    app = build_scan()
    for step, update in enumerate(app.stream({"tickers": ["ALFA", "BANK", "GOLD"], "results": []},
                                             stream_mode="updates"), 1):
        print(f"  update {step}: {update}")
    print("  (the three analyse runs share one step; the order of their updates can differ between runs)")
    out = app.invoke({"tickers": ["ALFA", "BANK", "GOLD", "BOND"], "results": []})
    print(f"  4 tickers in -> {len(out['results'])} results, best = {out['best']}  (same graph, no rewiring)")


# ------------------------------------------------------------ part 2: subgraphs
class Doc(TypedDict):
    text: str
    words: int


def count_words(state: Doc):
    return {"words": len(state["text"].split())}


def build_counter():
    g = StateGraph(Doc)
    g.add_node("count_words", count_words)
    g.add_edge(START, "count_words")
    g.add_edge("count_words", END)
    return g.compile()


class ParentShared(TypedDict):
    text: str                                                 # same key names as the child: it reads/writes them
    words: int
    verdict: str


class ParentOther(TypedDict):
    report: str                                               # different key names: the child knows none of them
    length: int


def part2_subgraphs():
    say("2. subgraphs")
    counter = build_counter()

    def judge(state: ParentShared):
        return {"verdict": "short" if state["words"] < 6 else "long"}

    g = StateGraph(ParentShared)
    g.add_node("counter", counter)                            # a compiled graph IS a valid node
    g.add_node("judge", judge)
    g.add_edge(START, "counter")
    g.add_edge("counter", "judge")
    g.add_edge("judge", END)
    shared = g.compile()
    print("  as a node, shared keys   :", shared.invoke({"text": "ALFA beat BANK this year"}))

    def call_counter(state: ParentOther):
        child_out = counter.invoke({"text": state["report"]})  # translate in
        return {"length": child_out["words"]}                  # translate out

    g = StateGraph(ParentOther)
    g.add_node("call_counter", call_counter)
    g.add_edge(START, "call_counter")
    g.add_edge("call_counter", END)
    other = g.compile()
    print("  inside a node, own state :", other.invoke({"report": "GOLD was flat"}))

    print("  stream(subgraphs=True, version='v2') shows the child's steps too (ns = where it ran):")
    for ev in shared.stream({"text": "ALFA beat BANK"}, stream_mode="updates", subgraphs=True, version="v2"):
        ns = tuple(part.split(":")[0] for part in ev["ns"])   # drop the run id after the colon
        print(f"    ns={ns!s:<13} data={ev['data']}")


# ------------------------------------------------------------ part 3: functional API
CALLS = {"fetch_close": 0, "workflow body": 0}


@task
def fetch_close(ticker: str) -> float:
    """One unit of work. Its result is written to the checkpoint when it finishes."""
    CALLS["fetch_close"] += 1
    return round(float(PRICES.close[-1, PRICES.tickers.index(ticker)]), 2)


@entrypoint(checkpointer=InMemorySaver())
def price_report(ticker: str, *, previous: int | None = None):
    """The workflow: ordinary Python (if, for, try). `previous` is what the last run on this thread saved."""
    CALLS["workflow body"] += 1
    price = fetch_close(ticker).result()                      # calling a task returns a future
    ok = interrupt(f"Publish '{ticker} closed at {price}'?")  # the same interrupt() as in a graph
    runs_so_far = (previous or 0) + 1
    answer = f"published: {ticker} {price}" if ok else "not published"
    # value = what the caller gets back, save = what the NEXT run on this thread receives as `previous`
    return entrypoint.final(value=f"{answer} (run {runs_so_far} on this thread)", save=runs_so_far)


@task
def ret_of(ticker: str) -> float:
    return total_return(ticker)


@entrypoint()
def parallel_returns(tickers: list[str]) -> dict:
    futures = [ret_of(t) for t in tickers]                    # start all tasks first...
    return dict(zip(tickers, [f.result() for f in futures]))  # ...then collect: they ran in parallel


def part3_functional():
    say("3. functional API: @entrypoint and @task")
    cfg = {"configurable": {"thread_id": "desk-1"}}
    paused = price_report.invoke("ALFA", cfg)
    print("  paused :", paused["__interrupt__"][0].value)
    print("  resumed:", price_report.invoke(Command(resume=True), cfg))
    print("  calls  :", CALLS, "<- the body ran twice, the task once")
    price_report.invoke("BANK", cfg)
    print("  again  :", price_report.invoke(Command(resume=False), cfg))
    print("  fan-out with plain Python:", parallel_returns.invoke(["ALFA", "BANK", "GOLD"]))


# ------------------------------------------------------------ part 4: RetryPolicy
class Job(TypedDict):
    log: Annotated[list[str], operator.add]


def attempts_until_ok(exc_type, **policy):
    """A node that fails twice with exc_type, then works. Returns (outcome, attempts made)."""
    count = {"n": 0}

    def flaky(state: Job):
        count["n"] += 1
        if count["n"] < 3:
            raise exc_type("upstream said no")
        return {"log": ["ok"]}

    g = StateGraph(Job)
    # initial_interval: wait before retry 1; backoff_factor multiplies it each time; jitter adds randomness.
    g.add_node("flaky", flaky, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.01,
                                                        jitter=False, **policy))
    g.add_edge(START, "flaky")
    g.add_edge("flaky", END)
    try:
        g.compile().invoke({"log": []})
        return "succeeded", count["n"]
    except Exception as e:
        return f"raised {type(e).__name__}", count["n"]


def part4_retry():
    say("4. RetryPolicy and its default retry_on")
    d = RetryPolicy()
    print(f"  defaults: max_attempts={d.max_attempts}, initial_interval={d.initial_interval}s, "
          f"backoff_factor={d.backoff_factor}, max_interval={d.max_interval}s, jitter={d.jitter}")
    rows = [("ConnectionError, default policy", ConnectionError, {}),
            ("ValueError, default policy", ValueError, {}),
            ("ValueError, retry_on=ValueError", ValueError, {"retry_on": ValueError})]
    for label, exc, policy in rows:
        outcome, n = attempts_until_ok(exc, **policy)
        print(f"  {label:<32} -> {outcome:<18} after {n} attempt(s)")


# ------------------------------------------------------------ part 5: durable execution
RAN: list[str] = []
DISK = {"full": True}


def download(state: Job):
    RAN.append("download")                                    # pretend this took 10 minutes
    return {"log": ["download"]}


def save(state: Job):
    RAN.append("save")
    if DISK["full"]:
        raise RuntimeError("disk full")                       # RuntimeError: not retried by default anyway
    return {"log": ["save"]}


def part5_durable():
    say("5. durable execution: crash, fix, resume")
    g = StateGraph(Job)
    g.add_node("download", download)
    g.add_node("save", save)
    g.add_edge(START, "download")
    g.add_edge("download", "save")
    g.add_edge("save", END)
    app = g.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "job-42"}}

    try:
        # durability="sync": write each checkpoint BEFORE the next step starts (safest, slowest).
        app.invoke({"log": []}, cfg, durability="sync")
    except RuntimeError as e:
        snap = app.get_state(cfg)
        print(f"  crashed: {e} | saved log = {snap.values['log']} | next = {snap.next}")

    DISK["full"] = False                                      # someone fixes the problem
    out = app.invoke(None, cfg)                               # input None = continue this thread
    print(f"  resumed: log = {out['log']} | nodes executed in total = {RAN}")
    print("  'download' ran once. 'save' ran twice, so whatever 'save' does must be safe to repeat.")


def main():
    part1_send()
    part2_subgraphs()
    part3_functional()
    part4_retry()
    part5_durable()


if __name__ == "__main__":
    main()
