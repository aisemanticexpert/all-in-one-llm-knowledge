#!/usr/bin/env python3
"""Validate the answers collected for an investment policy statement (IPS).

    python scripts/validate_ips.py answers.json

Prints which fields are missing (with the question to ask), which answers are
out of range, and which answers contradict each other. When nothing is wrong it
prints the normalised IPS as JSON, ready for the next agent.
Exit code 0 = check printed, 2 = the file could not be used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# field -> (question to ask when it is missing, validator)
CHOICES = {
    "objective": ["growth", "income", "balanced", "preservation"],
    "risk_tolerance": ["low", "medium", "high"],
    "rebalance": ["monthly", "quarterly", "annual"],
}
RANGES = {                      # inclusive bounds, in the unit named by the field
    "horizon_years": (1, 50),
    "max_drawdown_pct": (1, 80),
    "liquidity_need_pct": (0, 100),
    "max_position_pct": (1, 100),
}
QUESTIONS = {
    "objective": "What is the money for: growth, income, balanced, or preservation?",
    "horizon_years": "In how many years will you need most of this money?",
    "risk_tolerance": "How would you describe your risk tolerance: low, medium or high?",
    "max_drawdown_pct": "What is the largest fall from a peak, in percent, you could sit through?",
    "liquidity_need_pct": "What percent of the portfolio must stay in cash for the next 12 months?",
    "max_position_pct": "What is the largest share, in percent, any single holding may have?",
    "rebalance": "How often should the portfolio be rebalanced: monthly, quarterly or annual?",
    "restricted": "Are there tickers or sectors that must not be held? (an empty list is a valid answer)",
}
# A drawdown limit tighter than this is hard to square with the stated tolerance.
MIN_DRAWDOWN_FOR = {"medium": 10, "high": 20}
SHORT_HORIZON_YEARS = 3


def fail(msg: str):
    print(f"validate_ips: {msg}", file=sys.stderr)
    sys.exit(2)


def check(a: dict) -> tuple[list[str], list[str], list[str]]:
    missing, invalid, conflicts = [], [], []
    for field in QUESTIONS:
        if a.get(field) in (None, ""):
            missing.append(field)
    for field, allowed in CHOICES.items():
        v = a.get(field)
        if v not in (None, "") and str(v).lower() not in allowed:
            invalid.append(f'{field} is "{v}"; use one of: {", ".join(allowed)}')
    for field, (lo, hi) in RANGES.items():
        v = a.get(field)
        if v in (None, ""):
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            invalid.append(f'{field} is "{v}"; it must be a number between {lo} and {hi}')
        elif not lo <= v <= hi:
            invalid.append(f"{field} is {v}; it must be between {lo} and {hi}")
    if "restricted" in a and not isinstance(a["restricted"], list):
        invalid.append("restricted must be a list, e.g. [] or [\"OILX\"]")

    tol, dd, hz = a.get("risk_tolerance"), a.get("max_drawdown_pct"), a.get("horizon_years")
    obj, liq, pos = a.get("objective"), a.get("liquidity_need_pct"), a.get("max_position_pct")
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    if tol in MIN_DRAWDOWN_FOR and num(dd) and dd < MIN_DRAWDOWN_FOR[tol]:
        conflicts.append(f"risk_tolerance is {tol} but max_drawdown_pct is {dd}: "
                         f"a {tol} tolerance usually accepts at least {MIN_DRAWDOWN_FOR[tol]}%")
    if obj == "growth" and num(hz) and hz < SHORT_HORIZON_YEARS:
        conflicts.append(f"objective is growth but horizon_years is {hz}: money needed within "
                         f"{SHORT_HORIZON_YEARS} years is usually not invested for growth")
    if obj == "preservation" and tol == "high":
        conflicts.append("objective is preservation but risk_tolerance is high: ask which one wins")
    if num(liq) and num(pos) and liq + pos > 100:
        conflicts.append(f"liquidity_need_pct ({liq}) plus max_position_pct ({pos}) is over 100")
    return missing, invalid, conflicts


def main():
    if len(sys.argv) != 2:
        fail("usage: python scripts/validate_ips.py answers.json")
    try:
        answers = json.loads(Path(sys.argv[1]).read_text())
    except FileNotFoundError:
        fail(f"no such file: {sys.argv[1]}")
    except json.JSONDecodeError as e:
        fail(f"{sys.argv[1]} is not valid JSON ({e.msg}, line {e.lineno})")
    if not isinstance(answers, dict):
        fail("the file must hold one JSON object of answers")

    missing, invalid, conflicts = check(answers)
    done = not (missing or invalid or conflicts)
    print(f"IPS INTAKE CHECK: {'COMPLETE' if done else 'INCOMPLETE'}")
    print(f"missing: {len(missing)}  invalid: {len(invalid)}  conflicts: {len(conflicts)}")
    if missing:
        print("\n## Ask the client")
        for f in missing:
            print(f"- {f}: {QUESTIONS[f]}")
    if invalid:
        print("\n## Fix these answers")
        for line in invalid:
            print(f"- {line}")
    if conflicts:
        print("\n## Conflicts to resolve with the client")
        for line in conflicts:
            print(f"- {line}")
    if done:
        ips = {f: answers[f] for f in QUESTIONS}
        ips["restricted"] = sorted(str(t).upper() for t in answers["restricted"])
        print("\n## Investment policy statement")
        print(json.dumps(ips, indent=2))
    print("\nThe client decides every answer. Do not fill a gap with a guess. "
          "Education, not investment advice.")


if __name__ == "__main__":
    main()
