"""Reporter agent: the client-ready Markdown report.

Split of work: the tables are rendered by code from the workspace records
(render_report). The agent writes one thing, the plain-language rationale, from
the rounded facts that report_facts returns. Before a model-written rationale
is accepted, every number in it must appear in those facts (numbers_grounded);
if one does not, the scripted rationale is used instead.
"""
from __future__ import annotations

import re

from common.market import UNIVERSE, sector_of
from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "reporter/1.1.0"
PROMPT = """You are the reporter agent. Call report_facts once, then write the rationale for the
client: one paragraph, 80 to 130 words, plain language, no jargon without a short explanation.
Cover: what the investor asked for, which method was used and why, what the main risk numbers mean
in everyday terms, and that a person must approve before anything is bought.
Rules: every number you write must be one of the facts, unchanged. No promises, no forecasts, no
"will". Do not add the disclaimer; the template adds it once."""
TOOLS = [T.report_facts]
METHOD_NAMES = {"min_variance": "minimum variance", "risk_parity": "risk parity", "max_sharpe": "maximum Sharpe ratio",
                "hrp": "hierarchical risk parity", "target_vol": "target volatility"}


def scripted_rationale(f: dict) -> str:
    excl = f" It holds nothing from: {', '.join(f['excluded'])}." if f["excluded"] else ""
    retry = (f" The first draft broke a limit, so the optimiser ran {f['rounds']} times before the rule check passed."
             if f["rounds"] > 1 else "")
    return (f"You asked for {f['objective']} at risk level {f['risk_level']} of 5 over {f['horizon_years']} years. "
            f"The portfolio was built with the {METHOD_NAMES[f['method']]} method ({f['why_method']}). "
            f"It spreads the money over {f['holdings']} holdings, keeps {f['bond_share_pct']}% in bond funds as a "
            f"cushion, and lets no single holding pass {f['max_weight_pct']}%.{excl}{retry} "
            f"Over the sample its value moved about {f['volatility_pct']}% a year, against a limit of "
            f"{f['vol_budget_pct']}% for your risk level, and its worst fall from a peak was {f['max_drawdown_pct']}%. "
            f"If the whole market fell 20%, the estimate for this mix is {f['stress_market_minus20_pct']}%. "
            f"These numbers describe the past sample; they are not a forecast. "
            f"Nothing is bought until a person reviews and approves the order list.")


def numbers_grounded(text: str, facts: dict) -> bool:
    """True if every number in the text is one of the facts (sign and trailing zeros ignored)."""
    def norm(x) -> str:
        return f"{abs(float(x)):.4f}".rstrip("0").rstrip(".")
    allowed = {norm(v) for v in facts.values() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    allowed |= {"5", "20", "95"}                      # "level 3 of 5", the 20% scenario, CVaR 95
    return all(norm(n) in allowed for n in re.findall(r"\d+(?:\.\d+)?", text))


def render_report(ws: T.Workspace, rationale: str) -> str:
    """Markdown from the records. No model text in the tables."""
    i, p, k, c, f = ws.ips, ws.proposal, ws.risk, ws.compliance, ws.facts
    L = ["# Portfolio proposal", "", f"*{T.DISCLAIMER}*", "",
         f"As of {ws.research['as_of']} | data: {ws.prices.source} | status: **{'AWAITING HUMAN APPROVAL' if c.passed else 'ESCALATED TO A HUMAN: no order list'}**",
         "", "## 1. What you asked for", "", f"> {ws.request}", "",
         "| Policy field | Value |", "|---|---|",
         f"| Objective | {i.objective} |", f"| Risk tolerance | {i.risk_tolerance} of 5 |",
         f"| Horizon | {i.horizon_years} years |", f"| Max single holding | {i.max_weight:.0%} |",
         f"| Max sector | {i.sector_cap:.0%} |", f"| Min bonds | {i.min_bond_share:.0%} |",
         f"| Excluded | {', '.join(i.excluded_sectors + i.excluded_tickers) or 'none'} |",
         f"| Rebalancing | {i.rebalance.describe()} |", ""]
    if i.assumed:
        L += ["Assumed, because the request did not say (please confirm):", ""] + [f"- {a}" for a in i.assumed] + [""]
    L += ["## 2. Why this portfolio", "", rationale, "", "## 3. Weights", "",
          "| Ticker | Name | Sector | Weight | Share of risk |", "|---|---|---|---:|---:|"]
    for t, w in sorted(p.weights.items(), key=lambda kv: -kv[1]):
        L.append(f"| {t} | {UNIVERSE[t][0]} | {sector_of(t)} | {w:.1%} | {k.risk_share.get(t, 0):.1%} |")
    L += ["", "By sector: " + ", ".join(f"{s} {w:.1%}" for s, w in k.sector_weights.items()), "",
          "## 4. Risk (measured on the sample the weights were fitted on)", "",
          "| Measure | Value |", "|---|---:|",
          f"| Estimated return, annual (history, not a forecast) | {p.expected_return:.1%} |",
          f"| Volatility, annual | {k.volatility:.1%} |", f"| Worst drawdown | {k.max_drawdown:.1%} |",
          f"| One-day VaR 95% | {k.var95:.2%} |", f"| One-day CVaR 95% | {k.cvar95:.2%} |",
          f"| Beta to the market fund | {k.beta:.2f} |",
          f"| Effective number of holdings (1/HHI) | {k.effective_n:.1f} |",
          f"| Top 5 holdings | {k.top5_weight:.1%} |",
          f"| Stress: market falls 20% | {k.stress_market_shock:.1%} |",
          f"| Stress: worst 63 days in the sample | {k.stress_worst_quarter:.1%} |", "",
          f"## 5. Rule checks: {'PASS' if c.passed else 'FAIL'} (round {c.round})", "",
          "| Rule | Result | Measured |", "|---|---|---|"]
    L += [f"| {x.rule} | {'pass' if x.passed else 'FAIL'} | {x.detail} |" for x in c.checks]
    if len(ws.history) > 1:
        L += ["", "Earlier rounds: " + " ".join(
            f"round {h['round']} {h['verdict']}" + (f" ({h['failed']}; fix: {h['fix']})." if h["failed"] else ".")
            for h in ws.history)]
    L += ["", f"## 6. Peer review: {ws.review.verdict}", ""]
    L += [f"- **{x.topic}** ({x.severity}): {x.text}" for x in ws.review.challenges]
    L += ["", "## 7. Scanner watchlist (charts that match a rule; not a buy list)", ""]
    L += [f"- {h['symbol']}: chart matches {', '.join(h['setups'])}" for h in ws.watchlist["hits"]] or ["- no matches today"]
    L += ["", "## 8. Paper order list", ""]
    if ws.orders:
        L += [f"For a portfolio of ${ws.portfolio_value:,.0f}, starting from cash. Paper only: nothing has been sent.", "",
              "| Side | Ticker | Shares | Last close | Value |", "|---|---|---:|---:|---:|"]
        L += [f"| {o.side} | {o.ticker} | {o.quantity} | {o.price:,.2f} | {o.value:,.2f} |" for o in ws.orders]
        spent = sum(o.value for o in ws.orders)
        L += ["", f"Invested ${spent:,.2f}, cash left ${ws.portfolio_value - spent:,.2f}. "
                  "**A person must approve this list before any order exists.**"]
    else:
        L += ["No order list was drafted because the rule checks did not pass."]
    L += ["", "## 9. Provenance", "", f"- Run id: {ws.audit.run_id if ws.audit else '-'}; audit trail: audit.jsonl",
          f"- Method: {p.method}, covariance shrinkage {p.shrinkage:.3f}, {f['sample_days']} daily returns",
          "- Every number above was computed by code in portfolio_app/tools.py; the language model wrote section 2 only.", ""]
    return "\n".join(L)


def run() -> AgentRun:
    ws = T.current()
    out = run_agent("reporter", PROMPT, PROMPT_VERSION, TOOLS, "Write the rationale for the client report.",
                    [{"tool": "report_facts", "args": {}}, lambda _m: scripted_rationale(ws.facts)],
                    required=("facts",))
    if not numbers_grounded(out.note, ws.facts):
        out.note, out.mode = scripted_rationale(ws.facts), out.mode + " -> number check failed, scripted rationale"
        if ws.audit:
            ws.audit.record("reporter", "number check failed: rationale replaced", {"facts": ws.facts},
                            {"note": out.note}, "code", PROMPT_VERSION)
    ws.report_md = render_report(ws, out.note)
    return out
