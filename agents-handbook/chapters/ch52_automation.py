"""Chapter 52. Automation: schedules, approvals, audit trail, kill switch.

What it teaches
  1. Three triggers: a schedule (weekdays 07:30), an event (the market fund
     moved more than 2% in a day) and a human ("run it now").
  2. A morning pipeline of seven stub agents:
     scan -> research -> proposal -> risk -> compliance -> approval -> report.
  3. Idempotent runs: the run id is pipeline + date, so a second trigger on the
     same day does nothing.
  4. Retries with backoff for a step that fails, and an alert when it gives up.
  5. State between runs in one small JSON file.
  6. An approvals queue file. A proposal waits there until a named human
     approves or rejects it. Approval changes a status. It never sends an order:
     this file has no order function at all.
  7. An append-only audit log where every line carries the hash of the line
     before it, plus a verify() that finds an edited line.
  8. A kill switch (a file) checked before every step, and a token budget.

Run
    cd agents-handbook && python3 -m chapters.ch52_automation

Experiment
  * Set TOKEN_BUDGET = 150 and watch the run stop at the research step.
  * Add "GOLD" to RESTRICTED and see compliance remove it from the proposal.
  * Set FLAKY_FAILS = 5 so the data step fails more times than MAX_RETRIES.

Everything is written to a fresh temporary folder (or AUTOMATION_DIR if set).
The market is synthetic and the clock is simulated, so the run takes a second.
Education only. Not investment advice.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from common.agent import Agent, ScriptedLLM, tool
from common.market import get_prices, sector_of
from common.scanner import scan

PIPELINE = "morning"
RUN_AT = "07:30"             # local time, weekdays
EVENT_MOVE = 0.02            # event trigger: MKT moved more than 2% in a day
MAX_RETRIES = 3
FLAKY_FAILS = 2              # the data step fails this many times, then works
TOKEN_BUDGET = 1500          # per run; the research agent is the only spender
MAX_WATCH = 6                # research at most this many charts, most traded first
MAX_WEIGHT = 0.10            # risk rule: no position above 10%
MAX_SECTOR = 0.25            # risk rule: no sector above 25%
MAX_VOL = 0.40               # risk rule: skip charts with annual vol above 40%
RESTRICTED = {"AUTO"}        # compliance rule: never propose these
GENESIS = "0" * 64

PX = get_prices()


# ------------------------------------------------------------------ files
class AuditLog:
    """One JSON line per action. Opened in append mode only."""

    def __init__(self, path: Path):
        self.path = path
        lines = path.read_text().splitlines() if path.exists() else []
        self.prev = hashlib.sha256(lines[-1].encode()).hexdigest() if lines else GENESIS
        self.seq = len(lines)

    def record(self, ts: datetime, run_id: str, actor: str, action: str, detail: dict) -> None:
        self.seq += 1
        line = json.dumps({"seq": self.seq, "ts": ts.isoformat(timespec="minutes"), "run_id": run_id,
                           "actor": actor, "action": action, "detail": detail, "prev": self.prev},
                          sort_keys=True, default=str)
        with self.path.open("a") as f:          # "a": earlier lines are never rewritten
            f.write(line + "\n")
        self.prev = hashlib.sha256(line.encode()).hexdigest()


def verify(path: Path) -> tuple[bool, str]:
    """Walk the hash chain. An edited or deleted line breaks it."""
    prev, lines = GENESIS, path.read_text().splitlines()
    for n, line in enumerate(lines, 1):
        if json.loads(line)["prev"] != prev:
            return False, f"chain broken at line {n}"
        prev = hashlib.sha256(line.encode()).hexdigest()
    return True, f"{len(lines)} lines, chain intact"


def load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")              # write then rename: a crash never leaves half a file
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


@dataclass
class Box:
    """Everything the scheduler keeps on disk."""
    root: Path
    alerts: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "state.json"
        self.queue_path = self.root / "approvals.json"
        self.kill_path = self.root / "KILL"
        self.audit = AuditLog(self.root / "audit.jsonl")

    def alert(self, ts: datetime, msg: str) -> None:
        # A real system pages a person here (chat, e-mail, pager). We keep a list.
        self.alerts.append(f"{ts:%a %H:%M} {msg}")
        print(f"      ALERT: {msg}")


# ------------------------------------------------------------------ triggers
def schedule_due(now: datetime, state: dict) -> bool:
    """Weekdays at RUN_AT or later, once per date."""
    return now.weekday() < 5 and f"{now:%H:%M}" >= RUN_AT and state.get("last_date") != f"{now:%Y-%m-%d}"


def event_fired(day: int) -> float | None:
    """The market fund moved more than EVENT_MOVE on this session."""
    mkt = PX.col("MKT")
    move = float(mkt[day - 1] / mkt[day - 2] - 1)
    return move if abs(move) > EVENT_MOVE else None


# ------------------------------------------------------------------ the seven steps
class StepFailed(Exception):
    pass


_flaky = {"left": FLAKY_FAILS}


def step_scan(ctx: dict) -> dict:
    """Code, not a model: the five chart rules over every chart, as of ctx['day']."""
    if _flaky["left"] > 0:                       # stands in for a data vendor timing out
        _flaky["left"] -= 1
        raise StepFailed("price feed timed out")
    res = scan(PX.window(0, ctx["day"]))
    return {"as_of": res["as_of"], "scanned": res["scanned"],
            "hits": [{"symbol": h["symbol"], "setups": h["setups"]} for h in res["hits"]]}


def step_research(ctx: dict) -> dict:
    """The one LLM step. A scripted model stands in; with a real one, set LLM_PROVIDER."""
    hits = ctx["scan"]["hits"][:MAX_WATCH]

    @tool
    def chart_facts(symbol: str) -> dict:
        """60-day return and annualised volatility for one symbol, computed in code."""
        c = PX.col(symbol)[: ctx["day"]]
        r = c[1:] / c[:-1] - 1
        return {"symbol": symbol, "ret_60d": round(float(c[-1] / c[-61] - 1), 4),
                "vol_ann": round(float(r[-60:].std(ddof=1) * np.sqrt(252)), 4), "sector": sector_of(symbol)}

    script = [{"tool": "chart_facts", "args": {"symbol": h["symbol"]}} for h in hits]
    script.append(lambda msgs: "Facts gathered for " + ", ".join(h["symbol"] for h in hits)
                  + ". These charts match a rule. A match is not a forecast.")
    agent = Agent("researcher", "Gather chart facts with the tool. Describe, do not recommend.",
                  [chart_facts], llm=ScriptedLLM(script), max_steps=len(hits) + 2)
    run = agent.run("Collect facts for: " + ", ".join(h["symbol"] for h in hits))
    ctx["tokens"] += run.tokens
    if ctx["tokens"] > TOKEN_BUDGET:
        raise StepFailed(f"token budget exceeded ({ctx['tokens']} > {TOKEN_BUDGET})")
    facts = [json.loads(m["content"]) for m in run.messages if m["role"] == "tool"]
    return {"facts": facts, "summary": run.output, "tokens": run.tokens}


def step_proposal(ctx: dict) -> dict:
    """Equal weights over the watchlist, cut to the position cap. A proposal is a document."""
    facts = ctx["research"]["facts"]
    w = min(MAX_WEIGHT, 1.0 / max(len(facts), 1))
    return {"lines": [{"symbol": f["symbol"], "weight": round(w, 4), "sector": f["sector"],
                       "vol_ann": f["vol_ann"]} for f in facts]}


def step_risk(ctx: dict) -> dict:
    """Deterministic limits the model cannot argue with."""
    kept, dropped, by_sector = [], [], {}
    for ln in ctx["proposal"]["lines"]:
        sec = by_sector.get(ln["sector"], 0.0)
        if ln["vol_ann"] > MAX_VOL:
            dropped.append(f"{ln['symbol']}: vol {ln['vol_ann']:.0%} above {MAX_VOL:.0%}")
        elif sec + ln["weight"] > MAX_SECTOR + 1e-9:
            dropped.append(f"{ln['symbol']}: sector {ln['sector']} would pass {MAX_SECTOR:.0%}")
        else:
            by_sector[ln["sector"]] = sec + ln["weight"]
            kept.append(ln)
    return {"lines": kept, "dropped": dropped}


def step_compliance(ctx: dict) -> dict:
    kept = [ln for ln in ctx["risk"]["lines"] if ln["symbol"] not in RESTRICTED]
    blocked = [ln["symbol"] for ln in ctx["risk"]["lines"] if ln["symbol"] in RESTRICTED]
    return {"lines": kept, "blocked": blocked}


def step_approval(ctx: dict) -> dict:
    """Park the proposal in the queue. Nothing downstream of this step can trade."""
    box: Box = ctx["box"]
    queue = load_json(box.queue_path, [])
    item = {"id": ctx["run_id"], "created": ctx["now"].isoformat(timespec="minutes"), "status": "pending",
            "lines": ctx["compliance"]["lines"], "decided_by": None, "note": None}
    queue.append(item)
    save_json(box.queue_path, queue)
    return {"queued": item["id"], "lines": len(item["lines"])}


def step_report(ctx: dict) -> dict:
    lines = ctx["compliance"]["lines"]
    text = (f"Morning report {ctx['run_id']} (as of {ctx['scan']['as_of']}): scanned {ctx['scan']['scanned']} "
            f"charts, {len(ctx['scan']['hits'])} matched a rule, {len(lines)} lines wait for a human in the "
            f"approvals queue, {len(ctx['risk']['dropped'])} dropped by risk, "
            f"{len(ctx['compliance']['blocked'])} blocked by compliance. No order was placed.")
    (ctx["box"].root / f"report_{ctx['run_id']}.txt").write_text(text + "\n")
    return {"text": text}


STEPS = [("scan", step_scan), ("research", step_research), ("proposal", step_proposal), ("risk", step_risk),
         ("compliance", step_compliance), ("approval", step_approval), ("report", step_report)]


# ------------------------------------------------------------------ the runner
def run_pipeline(box: Box, now: datetime, day: int, trigger: str) -> str:
    """One run. Returns done | skipped | killed | failed."""
    state = load_json(box.state_path, {"done": [], "last_date": None})
    run_id = f"{PIPELINE}-{now:%Y-%m-%d}"           # same day -> same id -> runs once
    print(f"  {now:%a %Y-%m-%d %H:%M}  trigger={trigger:<8} run_id={run_id}")
    if run_id in state["done"]:
        box.audit.record(now, run_id, "scheduler", "skip", {"reason": "already done", "trigger": trigger})
        print("      skipped: this run id is already done (idempotent)")
        return "skipped"
    ctx = {"box": box, "now": now, "day": day, "run_id": run_id, "tokens": 0}
    box.audit.record(now, run_id, "scheduler", "start", {"trigger": trigger})
    for name, fn in STEPS:
        if box.kill_path.exists():                  # checked before EVERY step, not once per run
            box.audit.record(now, run_id, "scheduler", "killed", {"before_step": name})
            box.alert(now, f"kill switch is on: stopped before '{name}'")
            return "killed"
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                ctx[name] = fn(ctx)
                break
            except StepFailed as e:
                wait = 2 ** attempt                 # 2 s, 4 s, 8 s on a real clock; simulated here
                box.audit.record(now, run_id, name, "error", {"attempt": attempt, "error": str(e)})
                print(f"      {name:<10} attempt {attempt} failed: {e} (would wait {wait}s)")
                if "budget" in str(e) or attempt == MAX_RETRIES:   # a spent budget is not retried
                    box.alert(now, f"run {run_id} failed at '{name}': {e}")
                    box.audit.record(now, run_id, "scheduler", "failed", {"step": name})
                    return "failed"
        out = {k: v for k, v in ctx[name].items() if k not in ("facts",)}
        box.audit.record(now, run_id, name, "ok", out)
        print(f"      {name:<10} ok   {brief(out)[:86]}")
    state["done"].append(run_id)
    state["last_date"] = f"{now:%Y-%m-%d}"
    state["last_tokens"] = ctx["tokens"]
    save_json(box.state_path, state)
    box.audit.record(now, run_id, "scheduler", "done", {"tokens": ctx["tokens"]})
    return "done"


def brief(out: dict) -> str:
    """One line for the console: lists of lines shrink to their symbols."""
    small = {k: ([x["symbol"] for x in v] if isinstance(v, list) and v and isinstance(v[0], dict) else v)
             for k, v in out.items()}
    return json.dumps(small, default=str)


def decide(box: Box, now: datetime, item_id: str, who: str, approve: bool, note: str) -> None:
    """A human works the queue. The decision is recorded; nothing is sent anywhere."""
    queue = load_json(box.queue_path, [])
    for item in queue:
        if item["id"] == item_id and item["status"] == "pending":
            item.update(status="approved" if approve else "rejected", decided_by=who, note=note)
            box.audit.record(now, item_id, f"human:{who}", item["status"], {"note": note})
            print(f"  {now:%a %Y-%m-%d %H:%M}  {who} {item['status']} {item_id}: {note}")
    save_json(box.queue_path, queue)


# ------------------------------------------------------------------ demo
def main():
    root = Path(os.environ.get("AUTOMATION_DIR") or tempfile.mkdtemp(prefix="ch52_"))
    box = Box(root)
    print(f"Chapter 52. State, queue and audit log live in {root}\n")
    last = len(PX.dates)
    t0 = datetime(2026, 12, 14, 7, 30)               # a Monday

    print("1. Monday 07:30. The schedule fires. The data step fails twice, then works.")
    state = load_json(box.state_path, {})
    assert schedule_due(t0, state)
    run_pipeline(box, t0, last - 4, "schedule")

    print("\n2. Monday 07:45. Someone presses 'run now'. Same date, same run id.")
    run_pipeline(box, t0 + timedelta(minutes=15), last - 4, "human")
    print("   schedule_due at 09:00 the same day:",
          schedule_due(t0.replace(hour=9, minute=0), load_json(box.state_path, {})))

    print("\n3. Monday 10:05. A portfolio manager works the approvals queue.")
    decide(box, t0.replace(hour=10, minute=5), f"{PIPELINE}-2026-12-14", "pm.lee", False,
           "watchlist noted; no change to the book today")

    print("\n4. Tuesday 07:30. Schedule again. Was there also an event?")
    t1 = t0 + timedelta(days=1)
    move = event_fired(last - 3)
    print(f"   MKT one-day move {float(PX.col('MKT')[last - 4] / PX.col('MKT')[last - 5] - 1):+.2%}: "
          f"event trigger {'fired' if move else 'did not fire'} (threshold {EVENT_MOVE:.0%})")
    run_pipeline(box, t1, last - 3, "schedule")
    decide(box, t1.replace(hour=9, minute=40), f"{PIPELINE}-2026-12-15", "pm.lee", True,
           "approved for the trader's review list")
    print("   'approved' is a status in a file. A human trader acts on it, or does not.")

    print("\n5. Wednesday 07:10. Risk officer turns the kill switch on (creates the KILL file).")
    box.kill_path.write_text("risk.officer 2026-12-16 07:10 vendor data under review\n")
    t2 = t0 + timedelta(days=2)
    run_pipeline(box, t2, last - 2, "schedule")
    box.kill_path.unlink()
    print("   07:50 switch off again (file removed). The 07:30 run is still owed:")
    run_pipeline(box, t2.replace(hour=7, minute=50), last - 2, "schedule")

    print("\n6. What is on disk")
    queue = load_json(box.queue_path, [])
    for item in queue:
        syms = ", ".join(f"{ln['symbol']} {ln['weight']:.0%}" for ln in item["lines"]) or "(none)"
        print(f"   queue  {item['id']}  {item['status']:<8} by {item['decided_by'] or '-':<7} {syms}")
    ok, msg = verify(box.audit.path)
    print(f"   audit  {msg}")
    lines = box.audit.path.read_text().splitlines()
    tampered = json.loads(lines[3]); tampered["detail"] = {"edited": True}
    lines[3] = json.dumps(tampered, sort_keys=True)
    bad = root / "audit_tampered.jsonl"
    bad.write_text("\n".join(lines) + "\n")
    print(f"   audit  after someone edits line 4 of a copy: {verify(bad)[1]}")
    print(f"   state  {json.dumps(load_json(box.state_path, {}))}")
    print(f"   alerts {len(box.alerts)}: " + " | ".join(box.alerts))
    print(f"   report {(root / f'report_{PIPELINE}-2026-12-16.txt').read_text().strip()}")
    print("\nOrders placed by this program: 0. It has no function that could place one.")
    print("Education only. Not investment advice.")


if __name__ == "__main__":
    main()
