#!/usr/bin/env python3
"""Daily chart scan: which charts matched one of the five rules.

    python scripts/scan.py              # the handbook's offline market
    python scripts/scan.py closes.csv   # your own daily closes

closes.csv has a header row: date, then one column per symbol; one row per
session, oldest first, at least 22 rows.

The rules are the ones in common/scanner.py (the script imports them, it does
not copy them, so the skill and the handbook can never disagree).
Exit code 0 = scan printed, 2 = the input could not be used.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

MIN_ROWS = 22   # breakout_20d needs 20 earlier closes plus today, RSI needs one more

RULES = {
    "breakout_20d": "last close above every close of the 20 sessions before it",
    "bull_flag": "up more than 10% over 10 sessions, then 5 closes inside a 5% range",
    "reclaim_ma20": "closed back above its 20-day average after a close below it",
    "oversold": "RSI 14 under 30",
    "oversold_bounce": "RSI 14 under 30 yesterday and a higher close today",
}


def fail(msg: str):
    print(f"scan: {msg}", file=sys.stderr)
    sys.exit(2)


def load_common():
    try:
        import common.scanner  # noqa: F401
    except ModuleNotFoundError:
        for parent in Path(__file__).resolve().parents:
            if (parent / "common" / "scanner.py").exists():
                sys.path.insert(0, str(parent))
                break
        else:
            fail("cannot find the handbook's common/ package. Run inside a checkout "
                 "of agents-handbook or put its root on PYTHONPATH.")
    from common import market, scanner
    return market, scanner


def scan_csv(path: str, scanner) -> dict:
    try:
        rows = list(csv.reader(Path(path).read_text().splitlines()))
    except FileNotFoundError:
        fail(f"no such file: {path}")
    if len(rows) < MIN_ROWS + 1:
        fail(f"{path} has {max(len(rows) - 1, 0)} sessions; the rules need at least {MIN_ROWS}")
    symbols = [s.strip().upper() for s in rows[0][1:]]
    hits = []
    for j, sym in enumerate(symbols, start=1):
        try:
            closes = [float(r[j]) for r in rows[1:]]
        except (ValueError, IndexError):
            fail(f"column {sym} has a missing or non-numeric close")
        found = scanner.setups(closes)
        if found:
            hits.append({"symbol": sym, "close": closes[-1], "setups": found})
    return {"as_of": rows[-1][0], "source": Path(path).name, "scanned": len(symbols),
            "universe": len(symbols), "hits": hits}


def main():
    if len(sys.argv) > 2:
        fail("usage: python scripts/scan.py [closes.csv]")
    market, scanner = load_common()
    res = scan_csv(sys.argv[1], scanner) if len(sys.argv) == 2 else scanner.scan(market.get_prices())
    hits = res["hits"]

    print("# Daily chart scan")
    print(f"As of {res['as_of']} ({res['source']}). Scanned {res['scanned']} of "
          f"{res['universe']} charts. {len(hits)} matched a rule.")
    if hits:
        print("\n| Symbol | Close | Matched a rule |")
        print("|---|---|---|")
        for h in hits:
            print(f"| {h['symbol']} | {h['close']:.2f} | {', '.join(h['setups'])} |")
        print("\n## What each rule means")
        for name in sorted({s for h in hits for s in h["setups"]}):
            print(f"- {name}: {RULES[name]}")
    else:
        print("\nNo chart matched a rule today. That is a normal result.")
    print("\nA scan lists charts that matched a rule. A match describes past closes; "
          "it says nothing about the next move.")
    print("Education, not investment advice.")


if __name__ == "__main__":
    main()
