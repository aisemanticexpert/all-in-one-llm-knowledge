"""Intake agent: a plain-English request in, a validated IPS out.

It extracts only what the investor said. A missing required field becomes a
question, never a guess. Offline the extraction is regex + rules (parse_request
below); online the model fills the same save_ips arguments. Either way the
tool validates them, so both paths end in the same typed IPS.
"""
from __future__ import annotations

import re

from common.market import SECTORS, UNIVERSE
from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "intake/1.2.0"
PROMPT = """You are the intake agent of a portfolio construction team.
Job: turn the investor's request into an investment policy statement by calling save_ips.
Rules:
- Pass only what the investor stated. Leave a field out when it was not stated. Never guess.
- Risk words to levels: very low or conservative = 1, low = 2, medium or moderate = 3, high = 4,
  very high or aggressive = 5.
- Sectors: Technology, Financials, Health Care, Staples, Utilities, Energy, Industrials, Consumer,
  Commodities. Percentages go in as numbers (10% = 10).
- If save_ips answers 'incomplete' or 'rejected', reply with its questions, word for word, and stop.
- You give no opinion on what the investor should want. Education, not investment advice."""
TOOLS = [T.save_ips]

RISK_WORDS = [(r"very low|conservative|cautious", 1), (r"very high|aggressive", 5), (r"\blow", 2),
              (r"medium|moderate|average", 3), (r"\bhigh", 4)]
OBJECTIVES = [("preservation", r"preserv|protect|\bsafe|not lose"),
              ("income", r"income|dividend|payout"), ("balanced", r"balanced|balance of"),
              ("growth", r"grow")]
SECTOR_WORDS = {"energy": "Energy", "oil": "Energy", "tech": "Technology", "financ": "Financials",
                "bank": "Financials", "health": "Health Care", "pharma": "Health Care", "staples": "Staples",
                "utilit": "Utilities", "industrial": "Industrials", "consumer": "Consumer", "retail": "Consumer",
                "commodit": "Commodities", "gold": "Commodities", "bond": "Bonds"}
NEGATION = r"\b(?:no|not|exclude|excluding|avoid|without|never)\b(?! more)"
assert set(SECTOR_WORDS.values()) <= set(SECTORS)


def parse_request(text: str) -> dict:
    """Regex + rules. Returns only the fields found, in save_ips argument names."""
    low, out = text.lower(), {}
    if m := re.search(r"(?:i am|i'm|aged?)\s+(\d{2})\b|\b(\d{2})\s*(?:years old|yo\b)", low):
        out["age"] = int(m.group(1) or m.group(2))
    for name, pat in OBJECTIVES:
        if re.search(pat, low):
            out["objective"] = name
            break
    if m := re.search(r"risk (?:level |tolerance )?(?:of )?(\d+)\b", low):
        out["risk_tolerance"] = int(m.group(1))
    else:                                    # a risk word in the same clause as the word "risk"
        for clause in re.split(r"[,.;]", low):
            level = next((v for pat, v in RISK_WORDS if re.search(pat, clause)), 0) if "risk" in clause else 0
            if level:
                out["risk_tolerance"] = level
                break
    if m := re.search(r"(?:in|for|within|horizon of|over)\s+(?:the next\s+)?(\d{1,2})\s*years?\b(?! old)", low):
        out["horizon_years"] = int(m.group(1))
    elif m := re.search(r"\b(\d{1,2})[- ]years?\b(?! old)", low):
        out["horizon_years"] = int(m.group(1))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:in|per|of the portfolio in)?\s*(?:any |one |a |each )?(?:single |one )?"
                      r"(?:stock|position|name|holding|company)", low):
        out["max_weight_pct"] = float(m.group(1))
    elif m := re.search(r"(?:stock|position|name|holding|company)\s+(?:above|over|beyond|more than)\s+(\d+(?:\.\d+)?)\s*%", low):
        out["max_weight_pct"] = float(m.group(1))
    if m := re.search(r"(\d+(?:\.\d+)?)\s*%\s*(?:in|per)?\s*(?:any |one |a |each )?(?:single )?sector", low):
        out["sector_cap_pct"] = float(m.group(1))
    if m := re.search(r"at least (\d+(?:\.\d+)?)\s*%\s*(?:in |of it in )?bonds?", low):
        out["min_bond_pct"] = float(m.group(1))
    if m := re.search(r"rebalanc\w*\s+(?:every\s+)?(monthly|month|quarterly|quarter|yearly|year|annually)", low):
        out["rebalance"] = {"month": "monthly", "quarter": "quarterly", "year": "yearly",
                            "annually": "yearly"}.get(m.group(1), m.group(1))
    if m := re.search(r"(?:drift\w*|band)[^,.;]*?(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s*%\s*(?:drift|band)", low):
        out["drift_band_pct"] = float(m.group(1) or m.group(2))
    sectors, tickers = set(), set()
    for clause in re.split(r"[,.;]| and (?=no |avoid|exclud|without)", text):
        if not re.search(NEGATION, clause.lower()) or "%" in clause:
            continue
        sectors |= {s for word, s in SECTOR_WORDS.items() if word in clause.lower()}
        tickers |= {t for t in re.findall(r"\b[A-Z]{4}\b", clause) if t in UNIVERSE}
    if sectors:
        out["excluded_sectors"] = sorted(sectors)
    if tickers:
        out["excluded_tickers"] = sorted(tickers)
    return out


def run(request: str, answers: dict | None = None) -> AgentRun:
    """answers: replies to the intake questions (field -> value), or {"accept_defaults": True}."""
    ws = T.current()
    ws.request = request
    args = {**parse_request(request), **(answers or {})}

    def final(_messages) -> str:
        if ws.ips is None:
            lead = "I cannot write the policy yet. " if ws.intake["status"] == "rejected" else \
                "I need a little more before I can write the policy: "
            return lead + " ".join(ws.intake["questions"])
        i = ws.ips
        return (f"IPS saved: {i.objective}, risk level {i.risk_tolerance} of 5, {i.horizon_years}-year horizon, "
                f"max {i.max_weight:.0%} per holding, max {i.sector_cap:.0%} per sector, bonds at least "
                f"{i.min_bond_share:.0%}, excluded: {', '.join(i.excluded_sectors + i.excluded_tickers) or 'nothing'}. "
                f"{len(i.assumed)} field(s) came from a default and are marked as assumed.")

    task = f"Investor request: {request}"
    if answers:
        task += f"\nAnswers to your questions: {answers}"
    return run_agent("intake", PROMPT, PROMPT_VERSION, TOOLS, task,
                     [{"tool": "save_ips", "args": args}, final], required=("intake",))
