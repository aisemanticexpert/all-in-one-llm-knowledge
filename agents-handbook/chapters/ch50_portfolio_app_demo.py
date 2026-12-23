"""Chapter 50 - The portfolio app, agent by agent, for two different investors.

What it teaches
  The same nine agents and the same code give two different portfolios, because
  the investment policy statement (IPS) is different. Nothing else changes.
    1. each agent's step for investor A (who called which tool, what it said)
    2. the coordinator's loop: compliance FAIL -> one fix -> optimiser again
    3. a side-by-side comparison of A and B
    4. the audit trail: who, what, inputs hash, model, prompt version

Run:  python3 -m chapters.ch50_portfolio_app_demo
      FAST=1 python3 -m chapters.ch50_portfolio_app_demo     (comparison only)

Everything runs offline: a scripted model plays each agent and the tools do the
maths on the synthetic market in common/market.py. With LLM_PROVIDER and
LLM_MODEL set, the agents use the real model for intake and narration.

To experiment: edit REQUESTS below (try "at least 60% in bonds", "no tech",
"risk level 5"), or change HOUSE in portfolio_app/models.py and watch which
rule fails first.

Education only. Not investment advice. Synthetic prices prove nothing about real markets.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from portfolio_app.app import run_pipeline
from portfolio_app.audit import verify

REQUESTS = {
    "A (35, growth)": "I am 35, want growth, can take medium risk, no energy stocks, at most 10% in one stock",
    "B (62, income)": ("I am 62 and retire in 4 years. I want income with low risk, no single stock above 5%, "
                       "avoid AUTO and GENE, at most 20% in one sector, rebalance when drift exceeds 5%"),
}


def say(title: str):
    print(f"\n{'=' * 8} {title} {'=' * max(4, 66 - len(title))}")


def show_steps(summary) -> None:
    """One line per tool call and one per note, so the order of work is visible."""
    for n, run in enumerate(summary.steps, 1):
        calls = [str(s.detail).split(" -> ")[0] for s in run.result.steps if s.kind == "tool"]
        print(f"{n:>2}. {run.agent:10} tools: {', '.join(calls):45} [{run.mode}]")
        print(f"      {run.note[:150]}{'...' if len(run.note) > 150 else ''}")


def compare(runs: dict) -> None:
    names = list(runs)
    rows = [
        ("objective", lambda w: w.ips.objective),
        ("risk level (1-5)", lambda w: str(w.ips.risk_tolerance)),
        ("horizon, years", lambda w: str(w.ips.horizon_years)),
        ("max holding / sector", lambda w: f"{w.ips.max_weight:.0%} / {w.ips.sector_cap:.0%}"),
        ("excluded", lambda w: ", ".join(w.ips.excluded_sectors + w.ips.excluded_tickers) or "none"),
        ("rebalancing", lambda w: w.ips.rebalance.kind + (f" {w.ips.rebalance.band:.0%} band" if w.ips.rebalance.band else "")),
        ("method chosen", lambda w: w.proposal.method),
        ("rounds to PASS", lambda w: " -> ".join(h["verdict"] for h in w.history)),
        ("bond sleeve", lambda w: f"{w.proposal.bond_share:.0%}"),
        ("holdings", lambda w: str(w.risk.holdings)),
        ("largest stock", lambda w: "{} {:.1%}".format(*max(((t, x) for t, x in w.proposal.weights.items()
                                                             if t not in ("BOND", "TIPS")), key=lambda kv: kv[1]))),
        ("est. return (history)", lambda w: f"{w.proposal.expected_return:.1%}"),
        ("volatility / budget", lambda w: f"{w.risk.volatility:.1%} / {w.facts['vol_budget_pct']:.0f}%"),
        ("worst drawdown", lambda w: f"{w.risk.max_drawdown:.1%}"),
        ("CVaR 95%, one day", lambda w: f"{w.risk.cvar95:.2%}"),
        ("beta to MKT", lambda w: f"{w.risk.beta:.2f}"),
        ("stress: market -20%", lambda w: f"{w.risk.stress_market_shock:.1%}"),
        ("top risk contributor", lambda w: "{} {:.0%}".format(*max(w.risk.risk_share.items(), key=lambda kv: kv[1]))),
        ("compliance", lambda w: "PASS" if w.compliance.passed else "FAIL"),
        ("peer review", lambda w: w.review.verdict),
        ("paper orders", lambda w: str(len(w.orders or []))),
    ]
    print(f"{'':24}" + "".join(f"{n:>22}" for n in names))
    for label, fn in rows:
        print(f"{label:24}" + "".join(f"{fn(runs[n][0]):>22}" for n in names))


def show_weights(runs: dict) -> None:
    tickers = sorted({t for ws, _ in runs.values() for t in ws.proposal.weights},
                     key=lambda t: -max(ws.proposal.weights.get(t, 0) for ws, _ in runs.values()))
    print(f"{'ticker':8}" + "".join(f"{n:>18}" for n in runs))
    for t in tickers:
        print(f"{t:8}" + "".join(f"{ws.proposal.weights.get(t, 0):>18.1%}" if t in ws.proposal.weights else f"{'-':>18}"
                                 for ws, _ in runs.values()))


def show_audit(path: Path, n: int = 6) -> None:
    lines = path.read_text().splitlines()
    for line in lines[:n]:
        e = json.loads(line)
        print(f"  #{e['seq']:<2} {e['agent']:11} {e['prompt_version']:18} model={e['model']:9} "
              f"in={e['inputs_hash'][:10]} prev={e['prev_hash'][:8]}  {e['action'][:38]}")
    print(f"  ... {verify(path)[1]}")


def main():
    fast = os.environ.get("FAST") == "1"
    runs = {}
    with tempfile.TemporaryDirectory() as tmp:        # a demo should not leave files behind
        for name, request in REQUESTS.items():
            out = Path(tmp) / name[0]
            runs[name] = run_pipeline(request, out, quiet=True)
            if name.startswith("A") and not fast:
                say("1. INVESTOR A: every agent's step")
                print("request:", request)
                show_steps(runs[name][1])
                say("2. THE COORDINATOR'S LOOP FOR A")
                for h in runs[name][0].history:
                    print(f"round {h['round']}: {h['verdict']}" + (f"  | failed: {h['failed']}" if h["failed"] else ""))
                    if h["fix"]:
                        print(f"         fix sent to the optimiser: {h['fix']}")
                say("3. AUDIT TRAIL FOR A (first lines of audit.jsonl)")
                show_audit(out / "audit.jsonl")
        say("4. TWO INVESTORS, ONE TEAM: THE COMPARISON")
        compare(runs)
        say("5. WEIGHTS SIDE BY SIDE")
        show_weights(runs)
    print("\nBoth runs stop at AWAITING_HUMAN_APPROVAL. The only difference between A and B is the IPS.")
    print("Education, not investment advice. Synthetic prices prove nothing about real markets.")


if __name__ == "__main__":
    main()
