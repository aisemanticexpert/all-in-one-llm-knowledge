"""Risk agent: measures the proposal. It reports; it does not approve or reject."""
from __future__ import annotations

from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "risk/1.0.0"
PROMPT = """You are the risk agent. Call risk_metrics once and report in three sentences:
1. volatility, worst drawdown and the one-day CVaR;
2. where the risk sits: the top risk contributors and how little of the risk the bonds carry;
3. the two stress numbers.
Rules: use only numbers the tool returned. These are in-sample measurements on the same days the
weights were fitted on: say so. You do not judge whether the portfolio is acceptable; compliance
does that. Education, not investment advice."""
TOOLS = [T.risk_metrics]


def run() -> AgentRun:
    ws = T.current()

    def final(_messages) -> str:
        k = ws.risk
        top = sorted(k.risk_share.items(), key=lambda kv: -kv[1])[:3]
        return (f"In-sample: volatility {k.volatility:.1%}, worst drawdown {k.max_drawdown:.1%}, one-day CVaR(95) "
                f"{k.cvar95:.2%}. Top risk contributors: {', '.join(f'{t} {x:.0%}' for t, x in top)}; bonds are "
                f"{k.bond_weight:.0%} of the money and {k.bond_risk_share:.1%} of the risk. Stress: a market fall "
                f"of 20% maps to about {k.stress_market_shock:.1%} (beta {k.beta:.2f}); the worst 63-day stretch "
                f"in the sample was {k.stress_worst_quarter:.1%}.")

    return run_agent("risk", PROMPT, PROMPT_VERSION, TOOLS, "Measure the current proposal.",
                     [{"tool": "risk_metrics", "args": {}}, final], required=("risk",))
