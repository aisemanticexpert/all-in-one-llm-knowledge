"""Portfolio construction app: a nine-agent team, end to end, offline.

    python3 -m portfolio_app.app "I am 35, want growth, can take medium risk, no energy stocks, at most 10% in one stock"
    python3 -m portfolio_app.app --ask "I want income"      # answer the intake questions yourself
    python3 -m portfolio_app.app --out my_run --value 250000 "..."

What happens: intake -> scanner -> research -> [optimiser -> risk -> compliance]
(repeated when compliance fails) -> coworker reviewer -> reporter -> approval
gate. The run prints every agent's step and writes report.md, audit.jsonl,
paper_orders.json and approval.json into the output folder (default ./outputs).

Offline (the default) a scripted model plays every agent, so the run is free and
gives the same numbers on any machine. With LLM_PROVIDER and LLM_MODEL set, the
same agents use the real model for intake and narration; the maths stays in code.

No order is ever placed. The last line is "awaiting human approval".
Education only. Not investment advice.
"""
from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from common.llm import MockLLM, get_llm
from common.market import UNIVERSE, sector_of
from portfolio_app import tools as T
from portfolio_app.agents import coordinator
from portfolio_app.agents._runtime import AgentRun
from portfolio_app.audit import AuditLog, verify

DEFAULT_REQUEST = "I am 35, want growth, can take medium risk, no energy stocks, at most 10% in one stock"
FIELD_TYPES = {"objective": str, "risk_tolerance": int, "horizon_years": int}


def printer(agent: str, run: AgentRun | None) -> None:
    """Print one step: the tool calls with their results, then the agent's note."""
    if run is None:
        print(f"\n  >> {agent}")
        return
    print(f"\n[{run.agent}]  model: {run.mode}")
    for line in run.tool_lines():
        print("   tool:", line if len(line) <= 230 else line[:227] + "...")
    print("   says:", run.note)


def run_pipeline(request: str, out_dir: str | Path = "outputs", value: float = 100_000.0, ask: bool = False,
                 llm=None, quiet: bool = False) -> tuple[T.Workspace, coordinator.RunSummary]:
    """Run the whole team once. Returns the workspace (all records) and the run summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / ".gitignore").write_text("*\n")           # run outputs never belong in Git
    if llm is None:
        real = get_llm()
        llm = None if isinstance(real, MockLLM) else real    # MockLLM cannot drive tools: script instead
    run_id = uuid.uuid4().hex[:12]
    ws = T.new_workspace(audit=AuditLog(out / "audit.jsonl", run_id), llm=llm, portfolio_value=value)
    say = None if quiet else printer
    summary = coordinator.run(request, None, say)
    if summary.status == "NEEDS_INPUT" and ws.intake["status"] == "incomplete":
        answers = {}
        if ask:                                       # interactive: put the questions to the person
            for name, q in zip(ws.intake["missing"], summary.questions):
                answers[name] = FIELD_TYPES[name](input(f"   intake asks: {q} ").strip())
        else:                                         # batch: house defaults, each one recorded as assumed
            answers = {"accept_defaults": True}
            if not quiet:
                print("   (no one to ask in batch mode: using house defaults, marked as assumed. Use --ask to answer.)")
        summary = coordinator.run(request, answers, say)
    if ws.report_md:
        (out / "report.md").write_text(ws.report_md)
        (out / "paper_orders.json").write_text(json.dumps([o.model_dump() for o in ws.orders or []], indent=1))
        (out / "approval.json").write_text(json.dumps(
            {"run_id": run_id, "status": summary.status, "approved_by": None, "approved_at": None,
             "note": "A person fills this in. No code in this package reads it to place an order."}, indent=1))
    return ws, summary


def weights_table(ws: T.Workspace) -> str:
    k = ws.risk
    lines = [f"{'ticker':6} {'name':22} {'sector':12} {'weight':>7} {'risk':>6}"]
    for t, w in sorted(ws.proposal.weights.items(), key=lambda kv: -kv[1]):
        lines.append(f"{t:6} {UNIVERSE[t][0]:22} {sector_of(t):12} {w:7.1%} {k.risk_share.get(t, 0):6.1%}")
    lines.append(f"{'total':42} {sum(ws.proposal.weights.values()):7.1%} {sum(k.risk_share.values()):6.1%}")
    return "\n".join(lines)


def print_results(ws: T.Workspace, summary: coordinator.RunSummary, out_dir: str | Path) -> None:
    p, k, c = ws.proposal, ws.risk, ws.compliance
    print(f"\n{'=' * 22} FINAL WEIGHTS ({p.method}, round {p.round}) {'=' * 22}")
    print(weights_table(ws))
    print(f"\n{'=' * 22} RISK REPORT (in-sample) {'=' * 22}")
    for label, val in [("estimated return (history)", f"{p.expected_return:.1%}"), ("volatility", f"{k.volatility:.1%}"),
                       ("worst drawdown", f"{k.max_drawdown:.1%}"), ("VaR 95% one day", f"{k.var95:.2%}"),
                       ("CVaR 95% one day", f"{k.cvar95:.2%}"), ("beta to MKT", f"{k.beta:.2f}"),
                       ("effective holdings 1/HHI", f"{k.effective_n:.1f} of {k.holdings}"),
                       ("top 5 weight", f"{k.top5_weight:.1%}"),
                       ("bonds: weight / risk share", f"{k.bond_weight:.1%} / {k.bond_risk_share:.1%}"),
                       ("stress: market -20%", f"{k.stress_market_shock:.1%}"),
                       ("stress: worst 63 days", f"{k.stress_worst_quarter:.1%}")]:
        print(f"  {label:28} {val:>14}")
    print(f"\n{'=' * 22} COMPLIANCE: {'PASS' if c.passed else 'FAIL'} (round {c.round}) {'=' * 22}")
    for x in c.checks:
        print(f"  {'pass' if x.passed else 'FAIL'}  {x.rule:58} {x.detail}")
    print(f"\n{'=' * 22} PEER REVIEW: {ws.review.verdict} {'=' * 22}")
    for ch in ws.review.challenges:
        print(f"  [{ch.severity}] {ch.topic}: {ch.text}")
    if ws.orders:
        spent = sum(o.value for o in ws.orders)
        print(f"\n{'=' * 22} PAPER ORDER LIST (${ws.portfolio_value:,.0f}, nothing is sent) {'=' * 22}")
        for o in ws.orders[:6]:
            print(f"  {o.side} {o.quantity:>5} {o.ticker:5} @ {o.price:>8.2f} = {o.value:>10,.2f}")
        print(f"  ... {len(ws.orders)} paper orders, invested ${spent:,.2f}, cash left ${ws.portfolio_value - spent:,.2f}")
    ok, msg = verify(Path(out_dir) / "audit.jsonl")
    print(f"\nwrote {out_dir}/report.md, audit.jsonl ({msg}), paper_orders.json, approval.json")
    print(f"STATUS: {summary.status.replace('_', ' ')}. No order has been placed; this app cannot place one.")
    print(T.DISCLAIMER)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Multi-agent portfolio construction (education only).")
    ap.add_argument("request", nargs="?", default=DEFAULT_REQUEST, help="what the investor wants, in plain English")
    ap.add_argument("--out", default="outputs", help="output folder (default ./outputs)")
    ap.add_argument("--value", type=float, default=100_000.0, help="portfolio value for the paper order list")
    ap.add_argument("--ask", action="store_true", help="answer the intake questions at the keyboard")
    a = ap.parse_args(argv)
    print(f"REQUEST: {a.request}")
    ws, summary = run_pipeline(a.request, a.out, a.value, a.ask)
    if summary.status == "NEEDS_INPUT":               # intake could not write a policy: nothing to show
        raise SystemExit("STOPPED at intake: " + " ".join(summary.questions))
    print_results(ws, summary, a.out)


if __name__ == "__main__":
    main()
