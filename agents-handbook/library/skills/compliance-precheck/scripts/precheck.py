#!/usr/bin/env python3
"""Check a proposed portfolio against the limits in an investment policy.

    python scripts/precheck.py ips.json proposal.json

ips.json       {"max_position_pct": 25, "max_sector_pct": 40, "liquidity_need_pct": 5,
                "restricted": ["OILX"], "max_turnover_pct": 30}
proposal.json  {"holdings": [{"ticker": "ALFA", "sector": "Technology", "weight": 0.20}, ...],
                "current": {"ALFA": 0.10, ...}}          ("current" is optional)

Cash is a holding with ticker CASH. Each rule prints PASS or BLOCK with the
numbers that decided it. Exit code 0 = check printed (read the verdict line),
2 = the input could not be used. A rule whose limit is absent from the IPS is
reported as SKIP, never as PASS, so a missing limit cannot look like approval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

WEIGHT_TOLERANCE = 0.005   # hand-typed weights: 0.995 to 1.005 counts as fully invested


def fail(msg: str):
    print(f"precheck: {msg}", file=sys.stderr)
    sys.exit(2)


def load(path: str) -> dict:
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        fail(f"no such file: {path}")
    except json.JSONDecodeError as e:
        fail(f"{path} is not valid JSON ({e.msg}, line {e.lineno})")
    if not isinstance(data, dict):
        fail(f"{path} must hold one JSON object")
    return data


def run_rules(ips: dict, proposal: dict) -> list[tuple[str, str, str]]:
    holdings = proposal.get("holdings")
    if not isinstance(holdings, list) or not holdings:
        fail('proposal needs "holdings": [{"ticker": ..., "sector": ..., "weight": ...}]')
    for h in holdings:
        if not {"ticker", "weight"} <= set(h):
            fail(f"holding {h} needs a ticker and a weight")
    w = {h["ticker"].upper(): float(h["weight"]) for h in holdings}
    sector = {h["ticker"].upper(): h.get("sector", "Unknown") for h in holdings}
    out = []

    total = sum(w.values())
    ok = abs(total - 1.0) <= WEIGHT_TOLERANCE
    out.append(("R1 fully allocated", "PASS" if ok else "BLOCK", f"weights sum to {total:.3f}"))

    cap = ips.get("max_position_pct")
    if cap is None:
        out.append(("R2 position limit", "SKIP", "IPS has no max_position_pct"))
    else:
        over = [f"{t} {x:.1%}" for t, x in w.items() if t != "CASH" and x * 100 > cap + 1e-9]
        out.append(("R2 position limit", "BLOCK" if over else "PASS",
                    f"over {cap}%: {', '.join(over)}" if over else f"largest holding within {cap}%"))

    cap = ips.get("max_sector_pct")
    if cap is None:
        out.append(("R3 sector limit", "SKIP", "IPS has no max_sector_pct"))
    else:
        by_sector: dict[str, float] = {}
        for t, x in w.items():
            if t != "CASH":
                by_sector[sector[t]] = by_sector.get(sector[t], 0.0) + x
        over = [f"{s} {x:.1%}" for s, x in by_sector.items() if x * 100 > cap + 1e-9]
        out.append(("R3 sector limit", "BLOCK" if over else "PASS",
                    f"over {cap}%: {', '.join(over)}" if over else f"every sector within {cap}%"))

    banned = {str(t).upper() for t in ips.get("restricted", [])}
    held = sorted(t for t, x in w.items() if x > 0 and (t in banned or sector[t].upper() in banned))
    out.append(("R4 restricted list", "BLOCK" if held else "PASS",
                f"restricted and held: {', '.join(held)}" if held else "no restricted holding"))

    need = ips.get("liquidity_need_pct")
    if need is None:
        out.append(("R5 cash reserve", "SKIP", "IPS has no liquidity_need_pct"))
    else:
        cash = w.get("CASH", 0.0) * 100
        out.append(("R5 cash reserve", "PASS" if cash + 1e-9 >= need else "BLOCK",
                    f"cash {cash:.1f}% against a need of {need}%"))

    cap, current = ips.get("max_turnover_pct"), proposal.get("current")
    if cap is None or not isinstance(current, dict):
        out.append(("R6 turnover", "SKIP", "needs max_turnover_pct in the IPS and current weights"))
    else:
        cur = {k.upper(): float(v) for k, v in current.items()}
        turnover = sum(abs(w.get(t, 0.0) - cur.get(t, 0.0)) for t in set(w) | set(cur)) / 2 * 100
        out.append(("R6 turnover", "PASS" if turnover <= cap + 1e-9 else "BLOCK",
                    f"one-way turnover {turnover:.1f}% against a limit of {cap}%"))
    return out


def main():
    if len(sys.argv) != 3:
        fail("usage: python scripts/precheck.py ips.json proposal.json")
    results = run_rules(load(sys.argv[1]), load(sys.argv[2]))
    blocks = [r for r in results if r[1] == "BLOCK"]
    print("# Compliance pre-check")
    print("| Rule | Result | Detail |")
    print("|---|---|---|")
    for rule, verdict, detail in results:
        print(f"| {rule} | {verdict} | {detail} |")
    if blocks:
        print(f"\nVERDICT: BLOCK ({len(blocks)} rule(s): {', '.join(r[0].split()[0] for r in blocks)})")
    else:
        skipped = sum(r[1] == "SKIP" for r in results)
        print(f"\nVERDICT: PASS ({skipped} rule(s) skipped)")
    print("This is a pre-check against written limits. A human compliance officer "
          "makes the final decision. Education, not investment advice.")


if __name__ == "__main__":
    main()
