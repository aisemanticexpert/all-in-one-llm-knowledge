"""Chapter 46. The scanner agent: charts that match a rule.

What it teaches
  1. RSI 14 (Wilder) worked by hand on six closes with period 3, checked
     against common/scanner.py.
  2. The five chart rules in common/scanner.py, shown on one chart.
  3. A ScannerAgent whose only tool is the scan. Code runs the rules; the
     model words the result. A wording check rejects any report that turns a
     match into a recommendation.
  4. The watchlist the scanner hands to the next agent.
  5. An honest test: on this synthetic market, what happened after a match?

Run
    cd agents-handbook && python3 -m chapters.ch46_scanner_agent

Experiment
  * Raise MIN_VOLUME to 5_000_000 and watch the liquid count drop.
  * Change AS_OF_DAY to replay the scan on an earlier session.

On a real machine the same five rules run on real daily closes. The market
here is synthetic. A scan is a list of charts that match a rule. It is not a
list of stocks to buy, and a setup is not a prediction.
Education only. Not investment advice.
"""
from __future__ import annotations

import json
import re

import numpy as np

from common.agent import Agent, ScriptedLLM, tool
from common.market import get_prices
from common.scanner import rsi_wilder, scan, setups

MIN_PRICE = 5.0
MIN_VOLUME = 1_000_000
AS_OF_DAY = 708            # replay: use only the first 708 sessions (None = latest)

PX = get_prices()

RULES = {
    "breakout_20d": "last close above every close of the 20 sessions before it",
    "bull_flag": "up more than 10% over the 10 sessions before the last 5, then 5 closes inside a 5% range",
    "reclaim_ma20": "previous close under its 20-day average, last close above it",
    "oversold": "RSI 14 (Wilder) under 30",
    "oversold_bounce": "RSI 14 under 30 on the previous close, and the last close is up",
}

# Words that turn a description of a chart into advice or a forecast.
BANNED = re.compile(r"\b(buy|sell|should|will|going to|guarantee\w*|recommend\w*|target|undervalued|cheap)\b", re.I)


# ---------- 1. RSI by hand ----------------------------------------------------
def rsi_by_hand() -> None:
    closes = np.array([10.0, 11.0, 10.5, 11.5, 12.0, 11.0])
    period = 3
    d = np.diff(closes)
    gain, loss = np.clip(d, 0, None), np.clip(-d, 0, None)
    print("1) RSI by hand, period 3 (the scanner uses 14; the steps are the same)")
    print(f"   closes  {closes.tolist()}")
    print(f"   change  {d.tolist()}")
    print(f"   gain    {gain.tolist()}")
    print(f"   loss    {loss.tolist()}")
    ag, al = gain[:period].mean(), loss[:period].mean()
    print(f"   seed    avg gain {ag:.4f}, avg loss {al:.4f}, RS {ag / al:.2f}, RSI {100 - 100 / (1 + ag / al):.1f}")
    for i in range(period, len(d)):
        # Wilder smoothing: keep (period-1)/period of the old average, add 1/period of the new value
        ag = (ag * (period - 1) + gain[i]) / period
        al = (al * (period - 1) + loss[i]) / period
        print(f"   next    avg gain {ag:.4f}, avg loss {al:.4f}, RS {ag / al:.2f}, RSI {100 - 100 / (1 + ag / al):.1f}")
    print(f"   common.scanner.rsi_wilder -> {np.round(rsi_wilder(closes, period), 1).tolist()}")


# ---------- 2. the rules on one chart ----------------------------------------
def rules_on_one_chart(px, ticker: str) -> None:
    c = px.col(ticker)
    rsi = rsi_wilder(c)
    print(f"2) The five rules on {ticker}, as of {px.dates[-1]}")
    print(f"   last close {c[-1]:.2f}   highest of the 20 closes before it {c[-21:-1].max():.2f}"
          f"   -> breakout_20d {c[-1] > c[-21:-1].max()}")
    print(f"   run-up over c[-16]..c[-6] {c[-6] / c[-16] - 1:+.1%} (needs > +10%), "
          f"last-5 range {c[-5:].max() / c[-5:].min() - 1:.1%} (needs < 5%) -> bull_flag "
          f"{c[-6] / c[-16] - 1 > 0.10 and c[-5:].max() / c[-5:].min() - 1 < 0.05}")
    print(f"   prev close {c[-2]:.2f} vs its 20-day avg {c[-21:-1].mean():.2f}; "
          f"last {c[-1]:.2f} vs 20-day avg {c[-20:].mean():.2f} -> reclaim_ma20 "
          f"{c[-2] < c[-21:-1].mean() and c[-1] > c[-20:].mean()}")
    print(f"   RSI 14 yesterday {rsi[-2]:.1f}, today {rsi[-1]:.1f} -> oversold {rsi[-1] < 30}, "
          f"oversold_bounce {rsi[-2] < 30 and c[-1] > c[-2]}")
    print(f"   common.scanner.setups -> {setups(c)}")


# ---------- 3. the agent ------------------------------------------------------
def make_scan_tool(px):
    @tool
    def run_scan(min_price: float = MIN_PRICE, min_volume: float = MIN_VOLUME) -> dict:
        """Run the five chart rules on every chart. Returns counts and the charts that matched a rule."""
        return scan(px, min_price=min_price, min_volume=min_volume)
    return run_scan


INSTRUCTIONS = (
    "You are a chart scanner. Call run_scan once, then report: how many charts were in the "
    "universe, how many passed the liquidity filter, how many matched a rule, and each match "
    "with the rule name. Say 'matched a rule'. Never say a stock is a buy or a sell, never "
    "forecast a price. End with: A scan is a list of charts that match a rule, not a list of "
    "stocks to buy. Education, not investment advice.")


def report(res: dict) -> str:
    """The wording a careful model produces from the tool result. Kept as code
    so the example is the same on every machine."""
    lines = [f"Scan as of {res['as_of']} ({res['source']} data): {res['universe']} charts in the universe, "
             f"{res['liquid']} passed the liquidity filter, {len(res['hits'])} matched a rule."]
    for h in res["hits"]:
        lines.append(f"- {h['symbol']} closed at {h['close']:.2f} and matched: {', '.join(h['setups'])}")
    lines.append("A scan is a list of charts that match a rule, not a list of stocks to buy. "
                 "A setup is not a prediction. Education, not investment advice.")
    return "\n".join(lines)


def wording_ok(text: str) -> list[str]:
    """Words in the report that are not allowed. 'not a list of stocks to buy' is the one allowed use."""
    cleaned = text.replace("not a list of stocks to buy", "")
    return sorted({m.group(0).lower() for m in BANNED.finditer(cleaned)})


def run_scanner_agent(px) -> dict:
    print("3) ScannerAgent: one tool call, then a report")
    llm = ScriptedLLM([{"tool": "run_scan", "args": {}},
                       lambda messages: report(json.loads(messages[-1]["content"]))])
    agent = Agent("scanner", INSTRUCTIONS, [make_scan_tool(px)], llm=llm, max_steps=3)
    res = agent.run("Scan the market and tell me what matched.")
    for line in res.output.splitlines():
        print("   " + line)
    print(f"   wording check on the report: banned words found = {wording_ok(res.output)}")
    bad = "AUTO is a strong buy, it will break out to 400."
    print(f"   wording check on \"{bad}\": banned words found = {wording_ok(bad)}")
    return json.loads(res.messages[-2]["content"])       # the raw tool result


def watchlist(res: dict, top: int = 5) -> dict:
    """What the next agent receives: symbols and the rule each matched, nothing else."""
    return {"as_of": res["as_of"], "source": res["source"],
            "counts": {"universe": res["universe"], "liquid": res["liquid"], "hits": len(res["hits"])},
            "items": [{"symbol": h["symbol"], "matched": h["setups"]} for h in res["hits"][:top]],
            "note": "charts that matched a rule; not recommendations"}


# ---------- 5. what happened after a match -----------------------------------
def after_a_match(px, horizon: int = 5) -> None:
    """Forward return after every match vs after every day. Daily moves in the
    synthetic market are independent random draws (plus one scripted rough
    patch), so no rule can predict here. That is the point: a clean chart
    pattern can appear in pure noise."""
    print(f"5) What happened in the {horizon} sessions after a match (all charts, all days)?")
    fwd: dict[str, list[float]] = {k: [] for k in RULES}
    base: list[float] = []
    for j in range(len(px.tickers)):
        c = px.close[:, j]
        for end in range(60, len(c) - horizon):
            f = c[end - 1 + horizon] / c[end - 1] - 1
            base.append(f)
            for s in setups(c[:end]):            # only closes up to that day: no look-ahead
                fwd[s].append(f)
    print(f"   {'rule':16} {'matches':>7} {'avg 5-day':>10} {'share up':>9}")
    print(f"   {'any day':16} {len(base):7d} {np.mean(base):10.2%} {np.mean(np.array(base) > 0):9.0%}")
    for k, v in fwd.items():
        print(f"   {k:16} {len(v):7d} {np.mean(v):10.2%} {np.mean(np.array(v) > 0):9.0%}")
    print("   Matches come in runs of consecutive days, so 388 matches are far fewer independent events.")
    print("   These gaps are inside the noise. Test a rule on real point-in-time data, with costs, first.")


def main() -> None:
    rsi_by_hand()
    px = PX if AS_OF_DAY is None else PX.window(0, AS_OF_DAY)
    rules_on_one_chart(px, "AUTO")
    res = run_scanner_agent(px)
    print("4) Watchlist handed to the next agent")
    print("   " + json.dumps(watchlist(res)))
    strict = scan(px, min_price=MIN_PRICE, min_volume=5_000_000)
    print(f"   stricter filter (volume >= 5,000,000): {strict['liquid']} of {strict['universe']} liquid, "
          f"{len(strict['hits'])} hits")
    latest = scan(PX)
    print(f"   latest session {latest['as_of']}: {latest['liquid']} liquid, hits "
          f"{[(h['symbol'], h['setups']) for h in latest['hits']]}")
    after_a_match(PX)


if __name__ == "__main__":
    main()
