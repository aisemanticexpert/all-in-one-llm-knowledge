#!/usr/bin/env python3
"""Risk report for a set of portfolio weights.

    python scripts/risk_report.py holdings.json

holdings.json:
    {"weights": {"ALFA": 0.30, "BANK": 0.20, "BOND": 0.40, "CASH": 0.10},
     "limits":  {"max_position": 0.25, "max_sector": 0.40, "max_vol": 0.12}}

"limits" is optional. CASH is allowed and is treated as an asset that never moves.
Every number in the report is computed here, so the model never does the
arithmetic. Exit code 0 = report printed, 2 = the input could not be used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

WEIGHT_TOLERANCE = 0.005   # weights are typed by people: 0.995 to 1.005 counts as 1


def fail(msg: str):
    print(f"risk_report: {msg}", file=sys.stderr)
    sys.exit(2)


def load_common():
    """The maths lives in the handbook's common/ package; find it from here."""
    try:
        import common.market  # noqa: F401  (already on the path)
    except ModuleNotFoundError:
        for parent in Path(__file__).resolve().parents:
            if (parent / "common" / "market.py").exists():
                sys.path.insert(0, str(parent))
                break
        else:
            fail("cannot find the handbook's common/ package. Run inside a checkout "
                 "of agents-handbook or put its root on PYTHONPATH.")
    import numpy as np
    from common import market, portfolio
    return np, market, portfolio


def read_holdings(path: str) -> tuple[dict, dict]:
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError:
        fail(f"no such file: {path}")
    except json.JSONDecodeError as e:
        fail(f"{path} is not valid JSON ({e.msg}, line {e.lineno})")
    weights = data.get("weights")
    if not isinstance(weights, dict) or not weights:
        fail('the file needs a "weights" object, e.g. {"weights": {"ALFA": 0.6, "BOND": 0.4}}')
    return {k.upper(): float(v) for k, v in weights.items()}, data.get("limits", {})


def main():
    if len(sys.argv) != 2:
        fail("usage: python scripts/risk_report.py holdings.json")
    weights, limits = read_holdings(sys.argv[1])
    np, market, portfolio = load_common()

    unknown = [t for t in weights if t != "CASH" and t not in market.UNIVERSE]
    if unknown:
        fail(f"unknown ticker(s): {', '.join(unknown)}. Known: {', '.join(market.UNIVERSE)}, CASH")
    if min(weights.values()) < 0:
        fail("negative weights (shorts) are not supported by this report")
    total = sum(weights.values())
    if abs(total - 1.0) > WEIGHT_TOLERANCE:
        fail(f"weights sum to {total:.2f}; they must sum to 1.00 (add CASH or rescale)")

    risky = [t for t in weights if t != "CASH"]
    prices = market.get_prices(risky)
    rets = prices.returns()
    w = np.array([weights[t] for t in risky])
    daily = rets @ w                                   # CASH adds 0 return and 0 risk
    cov = portfolio.sample_cov(rets)
    vol = float(np.sqrt(w @ cov @ w))
    var, cvar = portfolio.var_cvar(daily)
    mdd = portfolio.max_drawdown(np.cumprod(1 + daily))
    share = portfolio.risk_contributions(w, cov) if vol > 0 else np.zeros(len(w))

    sectors: dict[str, float] = {}
    for t, x in weights.items():
        s = "Cash" if t == "CASH" else market.sector_of(t)
        sectors[s] = sectors.get(s, 0.0) + x

    flags = []
    max_pos, max_sec, max_vol = (limits.get(k) for k in ("max_position", "max_sector", "max_vol"))
    for t, x in weights.items():
        if max_pos is not None and t != "CASH" and x > max_pos + 1e-9:
            flags.append(f"{t} is {x:.1%} of the portfolio, over the {max_pos:.1%} position limit")
    for s, x in sectors.items():
        if max_sec is not None and s != "Cash" and x > max_sec + 1e-9:
            flags.append(f"{s} is {x:.1%} of the portfolio, over the {max_sec:.1%} sector limit")
    if max_vol is not None and vol > max_vol:
        flags.append(f"annual volatility {vol:.1%} is over the {max_vol:.1%} limit")
    top = int(np.argmax(share)) if len(share) else None
    if top is not None and share[top] > 2 * w[top] and share[top] > 0.25:
        flags.append(f"{risky[top]} carries {share[top]:.0%} of the risk with {w[top]:.0%} of the weight")

    print("# Portfolio risk report")
    print(f"As of {prices.dates[-1]}, {prices.source} prices, {len(daily)} daily returns.")
    print("\n## Summary")
    print(f"- Annual volatility: {vol:.1%}")
    print(f"- 1-day VaR 95%: {var:.2%} (historical)")
    print(f"- 1-day CVaR 95%: {cvar:.2%}")
    print(f"- Max drawdown: {mdd:.1%}")
    print("\n## Holdings")
    print("| Ticker | Sector | Weight | Risk share |")
    print("|---|---|---|---|")
    for t, x, s in sorted(zip(risky, w, share), key=lambda r: -r[2]):
        print(f"| {t} | {market.sector_of(t)} | {x:.1%} | {s:.1%} |")
    if "CASH" in weights:
        print(f"| CASH | Cash | {weights['CASH']:.1%} | 0.0% |")
    print("\n## Sector weights")
    for s, x in sorted(sectors.items(), key=lambda r: -r[1]):
        print(f"- {s}: {x:.1%}")
    print("\n## Flags")
    for f in flags or ["none"]:
        print(f"- {f}")
    print("\nThese are measurements of past prices, not a forecast. "
          "Education, not investment advice.")


if __name__ == "__main__":
    main()
