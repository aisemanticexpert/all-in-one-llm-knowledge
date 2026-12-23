"""Chapter 28 - Handoffs, contracts and shared state.

What it teaches
  delegation   a call that returns: the caller keeps control and gets a result
  handoff      control moves: the receiver now owns the job, the sender is done
  contract     a pydantic model for what an agent must return (and what a
               handoff must carry); a reply that breaks it never travels on
  blackboard   one typed, shared state. Agents read what they need and write
               only the keys they own; every write carries the version it read
  failures     timeout -> retry with backoff -> fallback agent -> dead-letter
               queue -> a human; and idempotency keys so a retry cannot act twice

  Part 1  delegation vs handoff on the same two agents: who holds control
  Part 2  a handoff router: intake -> analyst -> writer, contracts checked at
          every hop, results on the blackboard, a broken reply repaired by one retry
  Part 3  blackboard write rules: wrong owner, wrong type, stale version (conflict)
  Part 4  failure handling with real timeouts
  Part 5  idempotency: the same write retried, with and without a key

Run:  python3 -m chapters.ch28_handoffs_contracts

What ran for real: the router, pydantic validation, the blackboard with its
version checks, thread timeouts, retries, the fallback, the dead-letter queue,
the idempotency store, the statistics on the seeded synthetic market.
What is scripted: the model (ScriptedLLM), including the analyst's first reply
with a missing field and the slow primary analyst in Part 4.

Experiment: add a field to AnalystOut and watch the old reply fail; let the
writer hand off to "analyst" and see the hop limit stop the ping-pong; raise
TIMEOUT_S above the slow agent's delay and Part 4 needs no fallback.
Education, not investment advice. The tickers are made up.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import re
import time
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator

from common.agent import Agent, ScriptedLLM, tool
from common.market import UNIVERSE, get_prices

PRICES = get_prices()
DISCLAIMER = "Education, not investment advice."
TIMEOUT_S, RETRIES, BACKOFF_S = 0.05, 2, 0.01      # tiny on purpose so the demo stays fast


# ------------------------------------------------------------ contracts
class Handoff(BaseModel):
    """The handoff message: everything the receiver gets from the sender."""
    to: Literal["intake", "analyst", "writer", "human"]
    reason: str = Field(min_length=5)               # why control is moving (goes into the log)
    task: str = Field(min_length=10)                # what the receiver must do, self-contained
    reads: list[str] = []                           # blackboard keys the receiver needs


class Stat(BaseModel):
    return_pct: float
    vol_pct: float = Field(ge=0)


class IntakeOut(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=5)
    handoff: Handoff

    @field_validator("tickers")
    @classmethod
    def known(cls, v):
        bad = [t for t in v if t not in UNIVERSE]
        if bad:
            raise ValueError(f"unknown tickers {bad}")
        return v


class AnalystOut(BaseModel):
    stats: dict[str, Stat]
    period_days: int = Field(gt=0)
    handoff: Handoff


class WriterOut(BaseModel):
    note: str = Field(min_length=40, max_length=400)
    handoff: Handoff | None = None                  # None = the job ends here

    @field_validator("note")
    @classmethod
    def safe(cls, v):
        if DISCLAIMER not in v:
            raise ValueError("note must contain the disclaimer line")
        if re.search(r"\bshould (buy|sell)\b", v):
            raise ValueError("note must not give advice")
        return v


CONTRACTS = {"intake": IntakeOut, "analyst": AnalystOut, "writer": WriterOut}


# ------------------------------------------------------------ blackboard
class Board(BaseModel):
    """The typed board. validate_assignment makes every write pass the type check."""
    model_config = {"validate_assignment": True}
    request: str = ""
    tickers: list[str] = []
    stats: dict[str, Stat] = {}
    period_days: int = 0
    note: str = ""


class WriteRefused(Exception):
    pass


class Conflict(Exception):
    pass


class Blackboard:
    OWNER = {"request": "router", "tickers": "intake", "stats": "analyst",
             "period_days": "analyst", "note": "writer"}

    def __init__(self):
        self.data = Board()
        self.version = {k: 0 for k in self.OWNER}
        self.log: list[str] = []

    def read(self, key: str) -> tuple[Any, int]:
        return getattr(self.data, key), self.version[key]

    def write(self, who: str, key: str, value: Any, read_version: int) -> int:
        if self.OWNER.get(key) != who:                       # rule 1: one owner per key
            raise WriteRefused(f"{who} may not write '{key}' (owner: {self.OWNER.get(key)})")
        if read_version != self.version[key]:                # rule 2: you must have seen the latest
            raise Conflict(f"'{key}' is at v{self.version[key]}, {who} read v{read_version}")
        try:
            setattr(self.data, key, value)                   # rule 3: the value must fit the type
        except ValidationError as e:
            raise WriteRefused(f"'{key}' rejected: {e.errors()[0]['msg']}") from None
        self.version[key] += 1
        self.log.append(f"{who} wrote {key} v{self.version[key]}")
        return self.version[key]

    def view(self, keys: list[str]) -> dict:
        """Only the keys a handoff names: the receiver does not get the whole board."""
        return {k: json.loads(self.data.model_dump_json(include={k}))[k] for k in keys}


# ------------------------------------------------------------ tools + scripted brains
@tool
def asset_stats(tickers: list) -> dict:
    """One-year return and annualised volatility (in %) for each ticker."""
    out = {}
    for t in tickers:
        c = PRICES.close[-253:, PRICES.tickers.index(t)]
        d = c[1:] / c[:-1] - 1
        out[t] = {"return_pct": round(float(c[-1] / c[0] - 1) * 100, 1),
                  "vol_pct": round(float(d.std(ddof=1)) * 252 ** 0.5 * 100, 1)}
    return out


def _payload(messages: list[dict]) -> dict:
    return json.loads(messages[1]["content"].split("HANDOFF:", 1)[1].split("\nFIX:")[0])


def intake_brain(messages):
    ask = _payload(messages)["task"]
    tickers = [t for t in re.findall(r"\b[A-Z]{4}\b", ask) if t in UNIVERSE]
    return json.dumps({"tickers": tickers, "handoff": {
        "to": "analyst", "reason": "request is complete, numbers are needed next",
        "task": "Measure one-year return and volatility for the tickers on the board.",
        "reads": ["tickers"]}})


def analyst_brain(forget_period: bool):
    def step(messages):
        obs = [m["content"] for m in messages if m["role"] == "tool"]
        if not obs:
            return {"tool": "asset_stats", "args": {"tickers": _payload(messages)["board"]["tickers"]}}
        out = {"stats": json.loads(obs[-1]), "period_days": 252, "handoff": {
            "to": "writer", "reason": "figures are measured, the note can be written",
            "task": "Write a note of at most 60 words comparing the tickers on the board.",
            "reads": ["request", "stats", "period_days"]}}
        if forget_period and "FIX:" not in messages[1]["content"]:
            del out["period_days"]                           # the slip the contract catches
        return json.dumps(out)
    return step


def writer_brain(messages):
    b = _payload(messages)["board"]
    parts = [f"{t} returned {s['return_pct']}% with volatility {s['vol_pct']}%" for t, s in b["stats"].items()]
    return json.dumps({"note": f"Over the last {b['period_days']} trading days, " + " and ".join(parts)
                               + f". Past figures only. {DISCLAIMER}", "handoff": None})


def make_agents(forget_period: bool = True) -> dict[str, Agent]:
    return {
        "intake": Agent("intake", "Turn the request into tickers, then hand off.", llm=ScriptedLLM([intake_brain])),
        "analyst": Agent("analyst", "Measure with tools, then hand off.", [asset_stats],
                         llm=ScriptedLLM([analyst_brain(forget_period)])),
        "writer": Agent("writer", "Write the note from the board. End the job.", llm=ScriptedLLM([writer_brain])),
    }


# ------------------------------------------------------------ the handoff router
def run_with_contract(agent: Agent, payload: dict, contract: type[BaseModel], log: Callable) -> BaseModel:
    """Run one agent and validate its reply. One repair attempt: the validation
    error is sent back as text, because the agent can usually fix what it is told."""
    msg = "HANDOFF:" + json.dumps(payload)
    for attempt in (1, 2):
        raw = agent.run(msg).output
        try:
            return contract.model_validate_json(raw)
        except ValidationError as e:
            err = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
            log(f"contract {contract.__name__} broken ({err})" + (", retry with the error" if attempt == 1 else ""))
            msg += f"\nFIX: your last reply failed validation: {err}"
    raise ValueError(f"{agent.name} broke its contract twice")


def route(request: str, agents: dict[str, Agent], board: Blackboard, max_hops: int = 6) -> list[str]:
    """Control starts at intake and moves wherever each agent's handoff says."""
    trace: list[str] = []
    log = lambda s: (trace.append(s), print("   ", s))
    board.write("router", "request", request, 0)
    msg = Handoff(to="intake", reason="new request from the user", task=request)
    for hop in range(1, max_hops + 1):
        holder = msg.to
        if holder == "human":
            log(f"hop {hop}: control -> human ({msg.reason})")
            return trace
        missing = [k for k in msg.reads if not board.read(k)[0]]     # input contract of the hop
        if missing:
            raise ValueError(f"handoff to {holder} names empty board keys {missing}")
        payload = {"task": msg.task, "board": board.view(msg.reads)}
        log(f"hop {hop}: control -> {holder:<7} carries {len(json.dumps(payload).split())} words "
            f"(task + board{msg.reads})")
        out = run_with_contract(agents[holder], payload, CONTRACTS[holder], log)
        for key, value in out.model_dump(exclude={"handoff"}).items():
            board.write(holder, key, value, board.read(key)[1])
        if out.handoff is None:
            log(f"       {holder} ended the job (no handoff)")
            return trace
        log(f"       {holder} hands off: {out.handoff.reason}")
        msg = out.handoff
    raise RuntimeError(f"hop limit {max_hops} reached: agents are passing the job in a circle")


# ------------------------------------------------------------ failure handling
DEAD_LETTERS: list[dict] = []


def call_with_policy(name: str, primary: Callable[[], Any], fallback: Callable[[], Any] | None,
                     job: dict) -> Any:
    """timeout -> retry with backoff -> fallback -> dead-letter + escalate."""
    pool = cf.ThreadPoolExecutor(max_workers=4)
    try:
        for label, fn, tries in (("primary", primary, 1 + RETRIES), ("fallback", fallback, 1)):
            if fn is None:
                continue
            for attempt in range(1, tries + 1):
                t0 = time.perf_counter()
                try:
                    result = pool.submit(fn).result(timeout=TIMEOUT_S)
                    print(f"    {name} {label} attempt {attempt}: ok in {(time.perf_counter() - t0) * 1e3:.0f} ms")
                    return result
                except cf.TimeoutError:
                    why = f"timeout after {TIMEOUT_S * 1e3:.0f} ms"
                except Exception as e:                       # a crash is handled like a timeout
                    why = f"{type(e).__name__}: {e}"
                wait = BACKOFF_S * 2 ** (attempt - 1)        # 10 ms, 20 ms, 40 ms ...
                print(f"    {name} {label} attempt {attempt}: {why}"
                      + (f", wait {wait * 1e3:.0f} ms" if attempt < tries else ", give up"))
                if attempt < tries:
                    time.sleep(wait)
        DEAD_LETTERS.append({**job, "failed_at": name, "last_error": why})
        print(f"    {name}: dead-lettered, escalated to a human with the full job attached")
        return None
    finally:
        pool.shutdown(wait=False)                            # a timed-out thread is abandoned, not killed


# ------------------------------------------------------------ idempotency
class Outbox:
    """A side-effecting tool with an idempotency store in front of it."""
    def __init__(self):
        self.sent: list[str] = []
        self.done: dict[str, str] = {}

    def send(self, text: str, key: str | None = None) -> str:
        if key and key in self.done:                         # seen before: replay the old receipt
            return self.done[key] + " (replayed, nothing sent)"
        self.sent.append(text)
        receipt = f"sent #{len(self.sent)}"
        if key:
            self.done[key] = receipt
        return receipt


def idem_key(run_id: str, step: str, payload: str) -> str:
    """Same run + same step + same content -> same key, on every retry."""
    return hashlib.sha256(f"{run_id}|{step}|{payload}".encode()).hexdigest()[:12]


# ------------------------------------------------------------ demo parts
def part1() -> None:
    print("PART 1  delegation vs handoff (who holds control)")
    analyst = Agent("analyst", "Measure.", [asset_stats], llm=ScriptedLLM(
        [{"tool": "asset_stats", "args": {"tickers": ["ALFA"]}},
         lambda m: "ALFA: " + next(x["content"] for x in reversed(m) if x["role"] == "tool")]))
    lead = Agent("lead", "Answer the user. Use the analyst for numbers.", [analyst.as_tool("Measures tickers.")],
                 llm=ScriptedLLM([{"tool": "analyst", "args": {"task": "ALFA one-year stats"}},
                                  lambda m: "Lead's answer, using -> " + m[-1]["content"]]))
    res = lead.run("How did ALFA do?")
    print("  delegation: lead -> analyst -> lead. The lead called, waited, and answered itself:")
    print("   ", res.output)
    print(f"    the lead's context holds {len(res.messages)} messages; the analyst's own "
          f"{len(analyst.llm.calls[-1])} stayed in the analyst")
    print("  handoff: see Part 2. The sender stops, the receiver answers. Nothing returns to the sender.")


def part2() -> Blackboard:
    print("\nPART 2  handoff router with contracts and a blackboard")
    board = Blackboard()
    route("Compare ALFA and BANK over the last year in one short note.", make_agents(), board)
    print("  board log :", "; ".join(board.log))
    print("  final note:", board.data.note)
    return board


def part3(board: Blackboard) -> None:
    print("\nPART 3  blackboard write rules")
    for who, key, value, label in (("writer", "stats", {}, "wrong owner"),
                                   ("analyst", "stats", {"ALFA": {"return_pct": "high"}}, "wrong type")):
        try:
            board.write(who, key, value, board.read(key)[1])
        except WriteRefused as e:
            print(f"  {label:<12}: refused. {e}")
    # two analyst workers read the same version, then both write
    stats, seen = board.read("stats")
    a = {**{k: v.model_dump() for k, v in stats.items()}, **asset_stats(tickers=["GOLD"])}
    b = {**{k: v.model_dump() for k, v in stats.items()}, **asset_stats(tickers=["BOND"])}
    print(f"  two workers read stats v{seen}; A adds GOLD, B adds BOND")
    print(f"  A writes with v{seen}: ok, stats is now v{board.write('analyst', 'stats', a, seen)}")
    try:
        board.write("analyst", "stats", b, seen)
    except Conflict as e:
        print(f"  B writes with v{seen}: conflict. {e}")
    fresh, now = board.read("stats")                         # B re-reads, merges, tries again
    merged = {**{k: v.model_dump() for k, v in fresh.items()}, **asset_stats(tickers=["BOND"])}
    v = board.write("analyst", "stats", merged, now)
    print(f"  B re-reads v{now}, merges, writes: ok, v{v} holds {sorted(merged)}")
    print("  without the version check B would have erased GOLD and nobody would have noticed")


def part4() -> None:
    print("\nPART 4  failure handling (timeout", f"{TIMEOUT_S * 1e3:.0f} ms, {RETRIES} retries, backoff x2)")
    calls = {"n": 0}

    def flaky():                                             # slow twice, then fine
        calls["n"] += 1
        time.sleep(0.2 if calls["n"] <= 2 else 0.0)
        return asset_stats(tickers=["ALFA"])

    def slow():
        time.sleep(0.2)
        return asset_stats(tickers=["ALFA"])

    def cheap():                                             # a simpler agent: return only, no volatility
        c = PRICES.close[-253:, PRICES.tickers.index("ALFA")]
        return {"ALFA": {"return_pct": round(float(c[-1] / c[0] - 1) * 100, 1), "vol_pct": None,
                         "degraded": "volatility not computed"}}

    def broken():
        raise ConnectionError("provider returned 503")

    job = {"run_id": "run-28", "step": "analyst", "task": "ALFA one-year stats"}
    print("  case 1, a slow spell that passes:")
    print("    result:", call_with_policy("analyst", flaky, cheap, job))
    print("  case 2, primary stays slow, fallback answers (and says it is degraded):")
    print("    result:", call_with_policy("analyst", slow, cheap, job))
    print("  case 3, primary slow and fallback down:")
    call_with_policy("analyst", slow, broken, job)
    print("    dead-letter queue:", json.dumps(DEAD_LETTERS[-1]))


def part5(note: str) -> None:
    print("\nPART 5  idempotency: the ack is lost, so the caller retries the send")
    plain, keyed = Outbox(), Outbox()
    plain.send(note), plain.send(note)                       # retry without a key
    key = idem_key("run-28", "send_note", note)
    r1, r2 = keyed.send(note, key), keyed.send(note, key)
    print(f"  no key  : 2 calls -> {len(plain.sent)} notes sent (the client gets it twice)")
    print(f"  key {key}: call 1 -> {r1}; call 2 -> {r2}; {len(keyed.sent)} note sent")
    print("  the key is built from run id + step + content, so a retry repeats it and a new note does not")


def main() -> None:
    part1()
    board = part2()
    part3(board)
    part4()
    part5(board.data.note)
    print(f"\n{DISCLAIMER} All tickers and prices are synthetic.")


if __name__ == "__main__":
    main()
