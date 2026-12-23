"""Optimiser agent: picks the method the IPS calls for and runs it.

The agent chooses and explains. The weights come from tools.optimise, which
calls common/portfolio.py. On a retry the coordinator passes `feedback`: what
compliance rejected and the one change to make.
"""
from __future__ import annotations

from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "optimiser/1.1.0"
PROMPT = """You are the optimiser agent. Choose ONE method from the IPS and call optimise once.
Method rule (first match wins):
1. objective preservation, or risk level 1  -> min_variance
2. objective income                         -> risk_parity
3. objective balanced                       -> hrp
4. objective growth, risk level 1-2         -> max_sharpe
5. objective growth, risk level 3-5         -> target_vol
If the task carries FEEDBACK from compliance, keep the method and apply exactly the change it names
(bond_share_pct or vol_target_pct). Do not change anything else.
Never write weights yourself and never do arithmetic: the tool applies caps and exclusions.
Finish with two sentences: the method, why the IPS calls for it, and the headline numbers the tool
returned. Education, not investment advice."""
TOOLS = [T.optimise]


def run(feedback: dict | None = None) -> AgentRun:
    """feedback: {"reason": str, "args": {...}} from the coordinator after a compliance FAIL."""
    ws = T.current()
    method, why = T.choose_method(ws.ips)
    args = {"method": method, **((feedback or {}).get("args", {}))}

    def final(_messages) -> str:
        p = ws.proposal
        top = sorted(p.weights.items(), key=lambda kv: -kv[1])[:3]
        change = f" Retry after compliance: {feedback['reason']}." if feedback else ""
        return (f"Method {p.method}: {why}.{change} {len(p.weights)} holdings, bond sleeve {p.bond_share:.0%}, "
                f"largest {', '.join(f'{t} {w:.1%}' for t, w in top)}. Estimated return {p.expected_return:.1%} "
                f"and volatility {p.volatility:.1%} over the sample (an estimate, not a forecast).")

    i = ws.ips
    task = (f"IPS: objective {i.objective}, risk level {i.risk_tolerance}, bond floor {i.min_bond_share:.0%}, "
            f"max holding {i.max_weight:.0%}, sector cap {i.sector_cap:.0%}.")
    if feedback:
        task += f"\nFEEDBACK: {feedback['reason']}. Apply: {feedback['args']}"
    return run_agent("optimiser", PROMPT, PROMPT_VERSION, TOOLS, task,
                     [{"tool": "optimise", "args": args}, final], required=("proposal",))
