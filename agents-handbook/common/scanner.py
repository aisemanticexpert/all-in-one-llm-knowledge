"""Chart scanner rules on daily closes.

The five rules are the ones the trader-scanner skill applies before the open,
re-implemented on a plain array of closes so they run on the offline market:

    breakout_20d     last close above every close of the 20 sessions before it
    bull_flag        up more than 10% over the 10 sessions before the last 5,
                     then the last 5 closes inside a 5% range
    reclaim_ma20     previous close under its 20-day average, last close above it
    oversold         RSI 14 (Wilder) under 30
    oversold_bounce  RSI 14 under 30 yesterday and today closed up

A scan is a list of charts that match a rule. It is not a list of stocks to
buy, and a setup on a chart is not a prediction.
"""
from __future__ import annotations

import numpy as np

from common.market import Prices


def rsi_wilder(closes: np.ndarray, period: int = 14) -> np.ndarray:
    d = np.diff(closes)
    gain, loss = np.clip(d, 0, None), np.clip(-d, 0, None)
    out = np.full(len(closes), np.nan)
    if len(d) < period:
        return out
    ag, al = gain[:period].mean(), loss[:period].mean()
    out[period] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    for i in range(period, len(d)):
        ag = (ag * (period - 1) + gain[i]) / period
        al = (al * (period - 1) + loss[i]) / period
        out[i + 1] = 100.0 if al == 0 else 100 - 100 / (1 + ag / al)
    return out


def setups(closes: np.ndarray) -> list[str]:
    c = np.asarray(closes, dtype=float)
    found: list[str] = []
    if len(c) < 22:
        return found
    if c[-1] > c[-21:-1].max():
        found.append("breakout_20d")
    if len(c) >= 16 and c[-6] / c[-16] - 1 > 0.10 and c[-5:].max() / c[-5:].min() - 1 < 0.05:
        found.append("bull_flag")
    if c[-2] < c[-21:-1].mean() and c[-1] > c[-20:].mean():
        found.append("reclaim_ma20")
    rsi = rsi_wilder(c)
    if rsi[-1] < 30:
        found.append("oversold")
    if rsi[-2] < 30 and c[-1] > c[-2]:
        found.append("oversold_bounce")
    return found


def scan(prices: Prices, min_price: float = 5.0, min_volume: float = 1_000_000) -> dict:
    """Run every rule over every chart. Returns counts and hits, most traded first."""
    hits, liquid = [], 0
    for j, t in enumerate(prices.tickers):
        close, vol = prices.close[:, j], prices.volume[:, j]
        if close[-1] < min_price or vol[-1] < min_volume:
            continue
        liquid += 1
        found = setups(close)
        if found:
            hits.append({"symbol": t, "close": float(close[-1]), "setups": found,
                         "dollar_volume": float(close[-1] * vol[-1])})
    hits.sort(key=lambda h: -h["dollar_volume"])
    return {"mode": "daily", "as_of": str(prices.dates[-1]), "source": prices.source,
            "universe": len(prices.tickers), "liquid": liquid, "scanned": liquid, "hits": hits}


if __name__ == "__main__":
    from common.market import get_prices
    res = scan(get_prices())
    print(f"scanned {res['scanned']} of {res['universe']} charts, as of {res['as_of']} ({res['source']})")
    for h in res["hits"]:
        print(f"  {h['symbol']:5} ${h['close']:8.2f}  matched: {', '.join(h['setups'])}")
    print("A scan is a list of charts that match a rule, not a list of stocks to buy.")
