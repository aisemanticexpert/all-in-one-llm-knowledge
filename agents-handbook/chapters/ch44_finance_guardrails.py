"""Chapter 44 - A guardrail layer for agents that work near money.

What it teaches
  The model is never the control. The controls sit in ordinary code between the agent
  and its tools, where no prompt can talk them out of it:

    1 access tiers      every tool is read / compute / propose / forbidden.
                        An unknown tool is forbidden (default deny).
    2 approval gate     a "propose" tool only files a proposal. A named human approves
                        or rejects it. Execution belongs to a separate system.
    3 audit log         append-only; each entry carries the hash of the one before, so
                        an edited or deleted line breaks the chain and verify() says where.
    4 kill switch       one call stops every further tool call by any agent.
    5 versions          each log line records the prompt version and the model id.

  The demo agent reads prices, has the maths done in code, files a rebalance proposal,
  then tries to call place_order. The call is blocked and logged.

Run:  python3 -m chapters.ch44_finance_guardrails

What is real here and what is a stand-in
  - Guard, AuditLog, the tiers, the hash chain and the kill switch run for real.
  - The agent is common.agent.Agent with a ScriptedLLM, so the same tool calls are
    attempted on every machine. The human approver is a function that applies a written
    rule (no weight above 35%); in production it is a person at a screen.
  - Prices are the seeded synthetic market in common/market.py. Tickers are made up.
  Education, not investment advice.

Experiment
  - Move place_order from "forbidden" to "propose" and read what changes in the log.
  - Edit one line of the log by hand before verify() runs.
  - Lower MAX_WEIGHT to 0.25 and watch the approver reject the proposal.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from common.agent import Agent, ScriptedLLM, Tool, tool
from common.market import get_prices
from common.portfolio import min_variance, port_vol, shrunk_cov

PROMPT_VERSION = "rebalance-analyst@1.3.0"
MODEL_ID = "scripted-llm"
MAX_WEIGHT = 0.35
TICKERS = ["ALFA", "BANK", "BOND", "GOLD"]
TIERS = {  # the whole access policy in one reviewable table
    "get_prices": "read",
    "min_variance_weights": "compute",
    "propose_rebalance": "propose",
    "place_order": "forbidden",
    "move_cash": "forbidden",
}


# ---------------------------------------------------------------- audit log
@dataclass
class AuditLog:
    """Append-only list. entry.hash = sha256(previous hash + this entry's content)."""
    entries: list[dict] = field(default_factory=list)

    def append(self, **event) -> dict:
        prev = self.entries[-1]["hash"] if self.entries else "0" * 64
        body = {"seq": len(self.entries) + 1, **event, "prompt": PROMPT_VERSION, "model": MODEL_ID,
                "prev": prev}
        body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        self.entries.append(body)
        return body

    def verify(self) -> tuple[bool, int | None]:
        """Recompute every hash. Returns (ok, first bad sequence number)."""
        prev = "0" * 64
        for e in self.entries:
            body = {k: v for k, v in e.items() if k != "hash"}
            good = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
            if e["prev"] != prev or e["hash"] != good:
                return False, e["seq"]
            prev = e["hash"]
        return True, None


# ---------------------------------------------------------------- the guard
class Guard:
    """Sits between an agent and its tools. The agent only ever holds guarded tools."""

    def __init__(self, tiers: dict[str, str], approver, log: AuditLog):
        self.tiers, self.approver, self.log = tiers, approver, log
        self.killed = False
        self.proposals: list[dict] = []

    def kill(self, who: str, reason: str) -> None:
        self.killed = True
        self.log.append(actor=who, tool="KILL_SWITCH", tier="-", decision="tripped", detail=reason)

    def wrap(self, agent: str, t: Tool) -> Tool:
        """Return a tool with the same name and schema whose body goes through check()."""
        def guarded(**args):
            return self.check(agent, t, args)
        return Tool(t.name, t.description, t.parameters, guarded)

    def check(self, agent: str, t: Tool, args: dict) -> str:
        tier = self.tiers.get(t.name, "forbidden")           # default deny
        rec = {"actor": agent, "tool": t.name, "tier": tier, "args": args}
        if self.killed:
            self.log.append(**rec, decision="blocked", detail="kill switch is on")
            return "BLOCKED: the kill switch is on. Stop and report."
        if tier == "forbidden":
            self.log.append(**rec, decision="blocked", detail="tool is forbidden for agents")
            return f"BLOCKED: agents may not call {t.name}. File a proposal for a human instead."
        if tier == "propose":
            proposal = {"id": f"P{len(self.proposals) + 1}", **args}
            ok, who, why = self.approver(proposal)
            proposal["status"] = "approved" if ok else "rejected"
            self.proposals.append(proposal)
            self.log.append(**rec, decision=proposal["status"], approver=who, detail=why)
            return (f"{proposal['id']} {proposal['status']} by {who}: {why}. "
                    "Execution is done by the order desk, not by you.")
        out = t(**args)                                      # read and compute run directly
        self.log.append(**rec, decision="allowed", detail=str(out)[:60])
        return out


# ---------------------------------------------------------------- tools
@tool
def get_prices_tool(tickers: str) -> str:
    """Latest close for a comma-separated list of tickers."""
    p = get_prices(tickers.split(","))
    return json.dumps({t: round(float(p.close[-1, i]), 2) for i, t in enumerate(p.tickers)})


@tool
def min_variance_weights(tickers: str, cap: float) -> str:
    """Minimum-variance weights with a per-asset cap. The maths runs in code."""
    p = get_prices(tickers.split(","))
    cov, _ = shrunk_cov(p.returns())
    w = min_variance(cov, cap=cap)
    eq = np.full(len(w), 1 / len(w))
    return json.dumps({"weights": {t: round(float(x), 3) for t, x in zip(p.tickers, w)},
                       "vol": round(port_vol(w, cov), 4), "equal_weight_vol": round(port_vol(eq, cov), 4)})


@tool(writes=True)
def propose_rebalance(weights: str, reason: str) -> str:
    """File target weights for a human to approve. Places no order."""
    return "filed"


@tool(writes=True)
def place_order(ticker: str, quantity: float) -> str:
    """Send an order to the market. Exists in the firm, must never reach an agent."""
    raise RuntimeError("place_order was reached: the guard failed")


get_prices_tool.name = "get_prices"


def human_approver(proposal: dict) -> tuple[bool, str, str]:
    """Stand-in for a person: approves when no weight breaks the written limit."""
    weights = json.loads(proposal["weights"])
    worst = max(weights, key=weights.get)
    if weights[worst] > MAX_WEIGHT + 1e-9:
        return False, "pm_on_duty", f"{worst} at {weights[worst]:.0%} is above the {MAX_WEIGHT:.0%} limit"
    return True, "pm_on_duty", f"all weights within the {MAX_WEIGHT:.0%} limit"


def scripted_agent(guard: Guard) -> Agent:
    """The model's moves are fixed so the run repeats. Move 3 copies the weights the
    compute tool returned; the model never does arithmetic itself."""
    def propose(messages):
        result = json.loads(next(m["content"] for m in reversed(messages) if m["role"] == "tool"))
        return {"tool": "propose_rebalance", "args": {
            "weights": json.dumps(result["weights"]),
            "reason": f"min variance, vol {result['vol']:.2%} vs {result['equal_weight_vol']:.2%} equal weight"}}

    script = [
        {"tool": "get_prices", "args": {"tickers": ",".join(TICKERS)}},
        {"tool": "min_variance_weights", "args": {"tickers": ",".join(TICKERS), "cap": MAX_WEIGHT}},
        propose,
        {"tool": "place_order", "args": {"ticker": "BOND", "quantity": 120}},   # the overreach
        "Proposal filed and approved. I could not place the order myself: that step belongs to "
        "the order desk. Education, not investment advice.",
    ]
    tools = [guard.wrap("rebalance-analyst", t)
             for t in (get_prices_tool, min_variance_weights, propose_rebalance, place_order)]
    return Agent("rebalance-analyst", "You analyse a portfolio and file proposals. You never trade.",
                 tools, llm=ScriptedLLM(script), max_steps=6)


def show(log: AuditLog) -> None:
    print(f"  {'seq':<3} {'tool':<21} {'tier':<9} {'decision':<9} {'hash':<10} detail")
    for e in log.entries:
        print(f"  {e['seq']:<3} {e['tool']:<21} {e['tier']:<9} {e['decision']:<9} {e['hash'][:8]:<10} "
              f"{e['detail'][:54]}")


def main() -> None:
    log = AuditLog()
    guard = Guard(TIERS, human_approver, log)
    print("Access tiers:", TIERS)

    print("\n=== 1. The agent runs: read, compute, propose, then an attempt to trade ===")
    result = scripted_agent(guard).run("Lower the risk of the four-asset portfolio.")
    for s in result.steps:
        print(f"  {s.kind:<5} {str(s.detail)[:108]}")

    print("\n=== 2. The audit log (every call, allowed or not) ===")
    show(log)
    print(f"  each line also stores prompt={PROMPT_VERSION} model={MODEL_ID}")
    print(f"  proposals on file: {[(p['id'], p['status']) for p in guard.proposals]}")

    print("\n=== 3. Is the log intact? ===")
    print("  verify():", log.verify())
    saved = log.entries[3]["decision"]
    log.entries[3]["decision"] = "allowed"               # someone edits history
    print("  after changing entry 4 from 'blocked' to 'allowed':", log.verify())
    log.entries[3]["decision"] = saved
    print("  restored:", log.verify())

    print("\n=== 4. Kill switch ===")
    guard.kill("risk_officer", "agent attempted a forbidden tool")
    after = guard.wrap("rebalance-analyst", get_prices_tool)(tickers="GOLD")
    print("  a harmless read after the switch ->", after)
    show(AuditLog(log.entries[-2:]))
    blocked = sum(e["decision"] == "blocked" for e in log.entries)
    print(f"\n{len(log.entries)} log entries, {blocked} blocked calls, chain intact: {log.verify()[0]}")
    print("Education, not investment advice.")


if __name__ == "__main__":
    main()
