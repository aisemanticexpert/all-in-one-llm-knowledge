"""Coordinator: runs the team, loops on a compliance FAIL, stops for a human.

The order of work is known in advance, so the control flow is ordinary Python,
not a model deciding what to do next (Chapter 1: use a workflow when the path
is fixed). The coordinator:

  1. intake -> scanner -> research
  2. LOOP up to HOUSE["max_rounds"]: optimiser -> risk -> compliance
        PASS  -> leave the loop
        FAIL  -> turn the failed rule into ONE change and send the optimiser back
        no fix known, or rounds used up -> escalate to a human, no order list
  3. coworker reviewer -> reporter
  4. approval gate: draft a PAPER order list and stop at AWAITING_HUMAN_APPROVAL

It reads verdicts from the typed records in the workspace, never from an
agent's prose. There is no tool anywhere in this package that can place an order.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

from portfolio_app import tools as T
from portfolio_app.agents import compliance, intake, optimiser, reporter, research, reviewer, risk, scanner
from portfolio_app.agents._runtime import AgentRun
from portfolio_app.models import HOUSE

PROMPT_VERSION = "coordinator/1.0.0"
PROMPT = """(The coordinator is code. If you replace it with a model, this is its brief.)
You coordinate a portfolio team. Call the agents in this order: intake, scanner, research, then
optimiser, risk, compliance. On FAIL send the optimiser back with the one change named for the
failed rule, at most three rounds. Then reviewer and reporter. Stop at the approval gate.
You never write weights, never judge compliance yourself and never place an order."""


@dataclass
class RunSummary:
    status: str                              # AWAITING_HUMAN_APPROVAL | ESCALATED | NEEDS_INPUT
    steps: list[AgentRun] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)


def plan_fix(ws: T.Workspace) -> dict | None:
    """Turn a compliance failure into one change for the optimiser, or None if a human must decide."""
    codes = {c.code for c in ws.compliance.failures()}
    if not codes or not codes <= {"VOL_BUDGET", "STRESS"}:
        return None                          # a cap, exclusion or sum failure is a bug or a conflict: no auto-fix
    p, k, lvl = ws.proposal, ws.risk, ws.ips.risk_tolerance
    over = max(k.volatility / HOUSE["vol_budget"][lvl], k.stress_market_shock / HOUSE["stress_limit"][lvl])
    if "VOL_BUDGET" in codes:
        what = f"volatility {k.volatility:.2%} is above the {HOUSE['vol_budget'][lvl]:.0%} limit"
    else:
        what = f"stress loss {k.stress_market_shock:.2%} is worse than the {HOUSE['stress_limit'][lvl]:.0%} limit"
    if p.method == "target_vol":
        current = p.vol_target or HOUSE["vol_budget"][lvl]
        target = math.floor(1000 * current / over * 0.99) / 1000        # aim a little under the limit
        return {"reason": f"{what}; lower the volatility target to {target:.1%}",
                "args": {"vol_target_pct": round(100 * target, 1)}}
    sleeve = (1 - p.bond_share) / over * 0.99
    bond = math.ceil((1 - sleeve) * 20) / 20                            # round up to the next 5 points
    if bond > 0.9:
        return None
    return {"reason": f"{what}; raise the bond sleeve from {p.bond_share:.0%} to {bond:.0%}",
            "args": {"bond_share_pct": round(100 * bond, 1)}}


def run(request: str, answers: dict | None = None, say: Callable[[str, AgentRun | None], None] | None = None) -> RunSummary:
    ws = T.current()
    out = RunSummary("NEEDS_INPUT")

    def step(run: AgentRun) -> AgentRun:
        out.steps.append(run)
        if say:
            say(run.agent, run)
        return run

    def log(action: str, outputs: dict):
        if ws.audit:
            ws.audit.record("coordinator", action, {"request": request}, outputs, "code", PROMPT_VERSION)
        if say:
            say(f"coordinator: {action}", None)

    step(intake.run(request, answers))
    if ws.ips is None:                       # intake asked a question: stop and wait for the investor
        out.questions = ws.intake["questions"]
        log("stopped: intake needs answers", {"questions": out.questions})
        return out
    step(scanner.run())
    step(research.run())

    feedback = None
    for round_no in range(1, HOUSE["max_rounds"] + 1):
        ws.round = round_no
        step(optimiser.run(feedback))
        step(risk.run())
        step(compliance.run())
        c = ws.compliance                    # the typed record decides, not the agent's sentence
        entry = {"round": ws.round, "verdict": "PASS" if c.passed else "FAIL",
                 "failed": "; ".join(f"{x.rule}: {x.detail}" for x in c.failures()), "fix": ""}
        ws.history.append(entry)
        if c.passed:
            break
        feedback = plan_fix(ws)
        if feedback is None or ws.round == HOUSE["max_rounds"]:
            feedback = None
            break
        entry["fix"] = feedback["reason"]
        log(f"compliance FAIL in round {ws.round}, back to the optimiser: {feedback['reason']}", entry)

    step(reviewer.run())
    if ws.compliance.passed:
        gate = T.draft_paper_orders.fn()     # code calls the tool: the gate is not a model's decision
        out.status = gate["status"]
        step(reporter.run())
        concerns = sum(c.severity == "concern" for c in ws.review.challenges)
        log(f"approval gate: paper order list drafted, waiting for a human "
            f"(peer review: {ws.review.verdict}, {concerns} concern(s) to read first)", gate)
    else:
        out.status = "ESCALATED"
        step(reporter.run())
        log("escalated: compliance still fails and no automatic fix applies; a human must decide",
            ws.history[-1])
    return out
