"""Coworker reviewer: a peer that challenges the proposal.

"Coworker" is this book's term (Chapter 27): a peer with its own speciality,
consulted as an equal. It does not take orders from the optimiser and cannot
overrule it. It runs its own checks, writes its challenges into the record, and
the human approver reads them next to the proposal. Compliance asks "is it
allowed?". The reviewer asks "is it a good idea, and how sure are we?".
"""
from __future__ import annotations

import json

from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "reviewer/1.0.0"
PROMPT = """You are a senior portfolio reviewer, a peer of the optimiser, not its manager.
Challenge the proposal. Call stability_check and compare_alternative, then save_review with:
- verdict: accept | accept with notes | challenge
- challenges: each {topic, severity: note or concern, text} with the number that supports it.
Look for: weights that change a lot between the two halves of the sample (over 40% turnover is a
concern), one holding carrying far more risk than its weight, a return estimate that rests on a
short sample, a mix that does not fit the stated objective.
Be specific and brief. You cannot change the weights. Education, not investment advice."""
TOOLS = [T.stability_check, T.compare_alternative, T.save_review]
DEFENSIVE = ("Staples", "Utilities", "Bonds", "Commodities")


def _challenges(messages: list[dict]) -> dict:
    """The scripted reviewer: plain rules over the two tool results and the workspace."""
    ws = T.current()
    stab, alt = (json.loads(m["content"]) for m in messages if m["role"] == "tool")
    p, k, out = ws.proposal, ws.risk, []
    turn = stab["turnover_between_halves_pct"]
    out.append({"topic": "stability", "severity": "concern" if turn > 40 else "note",
                "text": f"Refitting on each half of the sample changes {turn:.0f}% of the portfolio "
                        f"({stab['names_in_both']} names appear in both halves). "
                        + ("The weights depend on the window." if turn > 40 else "The weights are fairly stable.")})
    t, share = max(k.risk_share.items(), key=lambda kv: kv[1])
    ratio = share / p.weights[t]
    out.append({"topic": "risk concentration", "severity": "concern" if ratio > 2.5 else "note",
                "text": f"{t} is {p.weights[t]:.1%} of the money and {share:.1%} of the risk ({ratio:.1f}x)."})
    gap_r = alt["proposal"]["return_pct"] - alt["min_variance"]["return_pct"]
    gap_v = alt["proposal"]["vol_pct"] - alt["min_variance"]["vol_pct"]
    if p.method != "min_variance":
        out.append({"topic": "return estimate", "severity": "note",
                    "text": f"Against a minimum-variance mix under the same caps, this adds {gap_v:.1f} points of "
                            f"volatility for {gap_r:.1f} points of estimated return. The volatility is measured; "
                            f"the return rests on {ws.research['days']} days of history."})
    defensive = sum(w for s, w in k.sector_weights.items() if s in DEFENSIVE)
    if ws.ips.objective == "growth" and defensive > 0.5:
        out.append({"topic": "fit to objective", "severity": "concern",
                    "text": f"The objective is growth, yet {defensive:.0%} sits in bonds, gold, staples and utilities."})
    on_watch = sum(p.weights.get(h["symbol"], 0.0) for h in ws.watchlist["hits"])
    out.append({"topic": "scanner", "severity": "note",
                "text": f"{on_watch:.1%} of the portfolio is in charts on today's watchlist. "
                        f"The tilt touched {len(p.tilt)} expected return(s) by {T.TILT:.1%}; treat it as noise-sized."})
    concerns = sum(c["severity"] == "concern" for c in out)
    verdict = "challenge" if concerns >= 2 else "accept with notes"
    return {"tool": "save_review", "args": {"verdict": verdict, "challenges": out}}


def run() -> AgentRun:
    ws = T.current()

    def final(_messages) -> str:
        r = ws.review
        concerns = [c for c in r.challenges if c.severity == "concern"]
        lead = concerns[0].text if concerns else r.challenges[0].text
        return (f"Verdict: {r.verdict}. {len(r.challenges)} points, {len(concerns)} of them concerns. "
                f"First: {lead}")

    return run_agent("reviewer", PROMPT, PROMPT_VERSION, TOOLS,
                     "Review the current proposal as a peer. The human approver will read your challenges.",
                     [{"tool": "stability_check", "args": {}}, {"tool": "compare_alternative", "args": {}},
                      _challenges, final], required=("review",), max_steps=8)
