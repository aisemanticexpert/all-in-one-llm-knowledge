"""Chapter 51 - Backtest and rebalancing: walk-forward, costs, and four ways to fool yourself.

What it teaches
  1. WALK-FORWARD  at each rebalance date fit on the past 252 days only, then
                   hold. The app's strategy vs equal weight vs 60/40.
  2. REBALANCING   calendar (monthly, quarterly, yearly) vs threshold (trade
                   only when a weight has drifted past a band).
  3. COSTS         the same strategy at 0, 5, 25, 50 and 100 basis points.
  4. LOOK-AHEAD    fit the weights on the test period itself and "backtest"
                   them on it: the Sharpe ratio inflates.
  5. SURVIVORSHIP  build the universe from the stocks you already know did well.
  6. OVERFITTING   try 200 random strategies, keep the best, then look at it on
                   fresh data; the deflated Sharpe ratio idea.

Run:  python3 -m chapters.ch51_backtest_rebalance
      FAST=1 python3 -m chapters.ch51_backtest_rebalance      (parts 1, 2 and 4)

All of it uses common.portfolio.backtest and the strategy function of the
portfolio app (portfolio_app.tools.strategy), so the thing tested is the thing
the app proposes.

Read this before you read the numbers: the market here is synthetic. Its
returns were drawn from fixed drifts with a fixed seed, so strategies that use
past means look better than they would on real prices. These tables show how a
backtest is built and how it lies. They prove nothing about real markets.
Education only. Not investment advice.

To experiment: change LOOKBACK, COST_BPS or the IPS below; set BAND to 0.02.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.stats import kurtosis, norm, skew

from common import portfolio as pf
from common.market import get_prices, sector_of
from portfolio_app import tools as T
from portfolio_app.models import IPS

LOOKBACK = 252          # days of history each fit may see
COST_BPS = 10.0         # cost per unit traded: 10 basis points = 0.10%
IPS_A = IPS(objective="growth", risk_tolerance=3, horizon_years=30, max_weight=0.10, sector_cap=0.30,
            excluded_sectors=["Energy"], min_bond_share=0.20)


def say(title: str):
    print(f"\n{'=' * 8} {title} {'=' * max(4, 70 - len(title))}")


def embed(fn, cols: list[int], n: int):
    """Wrap a weight function that works on a subset of columns so it returns
    weights for all n columns. Results are cached by the window's content: the
    same past gives the same weights, whatever the cost or schedule being tested."""
    cache: dict[bytes, np.ndarray] = {}

    def weight_fn(past: np.ndarray) -> np.ndarray:
        key = past[[0, -1]].tobytes() + bytes(str(past.shape), "ascii")
        if key not in cache:
            w = np.zeros(n)
            w[cols] = fn(past[:, cols])
            cache[key] = w
        return cache[key]
    return weight_fn


def row(name: str, bt: dict) -> str:
    return (f"{name:30} {bt['cagr']:7.1%} {bt['vol']:7.1%} {bt['sharpe']:7.2f} {bt['max_drawdown']:8.1%} "
            f"{bt['turnover']:9.2f} {bt['rebalances']:6d}")


HEAD = f"{'strategy':30} {'CAGR':>7} {'vol':>7} {'Sharpe':>7} {'max DD':>8} {'turnover':>9} {'trades':>6}"


def deflated_sharpe(daily: np.ndarray, sr0: float) -> float:
    """Bailey & Lopez de Prado (2014): the probability that the true Sharpe ratio is above sr0,
    given the length of the track record and its skew and kurtosis. sr0 and the Sharpe ratio
    inside are per day, not annualised."""
    sr = daily.mean() / daily.std(ddof=1)
    t, g3, g4 = len(daily), skew(daily), kurtosis(daily, fisher=False)
    return float(norm.cdf((sr - sr0) * np.sqrt(t - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)))


def expected_max_sharpe(trial_sharpes: np.ndarray) -> float:
    """The best Sharpe ratio you should expect from N trials of pure luck (same paper)."""
    n, gamma = len(trial_sharpes), 0.5772156649
    return float(trial_sharpes.std(ddof=1) * ((1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (n * np.e))))


def main():
    fast = os.environ.get("FAST") == "1"
    px = get_prices()
    r = px.returns()
    n = len(px.tickers)
    inv = [px.tickers.index(t) for t in T.investable(IPS_A, px.tickers)]
    names = [px.tickers[i] for i in inv]
    mkt, bond = px.tickers.index("MKT"), px.tickers.index("BOND")
    method, why = T.choose_method(IPS_A)

    app = embed(T.strategy(IPS_A, names), inv, n)                 # the app's own strategy
    equal = embed(lambda past: pf.equal_weight(past.shape[1]), inv, n)
    sixty = np.zeros(n)
    sixty[[mkt, bond]] = 0.6, 0.4

    say("1. WALK-FORWARD: fit on the past 252 days, hold, repeat")
    days = len(r) - LOOKBACK
    print(f"data: {px.source}, {len(r)} daily returns; first {LOOKBACK} days are history only, "
          f"so {days} days ({days / 252:.1f} years) are tested")
    print(f"app strategy: {method} ({why})")
    print(f"quarterly rebalance, cost {COST_BPS:.0f} bps per unit traded\n")
    print(HEAD)
    base = {"app strategy (" + method + ")": pf.backtest(r, app, LOOKBACK, 63, COST_BPS),
            "equal weight, 21 assets": pf.backtest(r, equal, LOOKBACK, 63, COST_BPS),
            "60/40 (MKT / BOND)": pf.backtest(r, lambda past: sixty, LOOKBACK, 63, COST_BPS)}
    for name, bt in base.items():
        print(row(name, bt))
    print("turnover = sum of |trade| as a fraction of the portfolio, the first purchase included (1.00)")

    say("2. REBALANCING POLICY: calendar vs threshold (app strategy)")
    print(HEAD)
    policies = [("calendar: monthly (21 d)", 21, None), ("calendar: quarterly (63 d)", 63, None),
                ("calendar: yearly (252 d)", 252, None), ("threshold: 5% band, check 21 d", 21, 0.05),
                ("threshold: 2% band, check 21 d", 21, 0.02)]
    for name, every, band in policies:
        print(row(name, pf.backtest(r, app, LOOKBACK, every, COST_BPS, band)))
    print(row("60/40, calendar: monthly", pf.backtest(r, lambda past: sixty, LOOKBACK, 21, COST_BPS)))
    print(row("60/40, threshold: 5% band", pf.backtest(r, lambda past: sixty, LOOKBACK, 21, COST_BPS, 0.05)))
    print("threshold = look every 21 days, trade only if some weight is further than the band from target.")
    print("The band saves few trades for the app strategy because its target is refitted at every check and")
    print("moves more than 5 points. For a fixed target such as 60/40 the band skips most of the trades.")

    if not fast:
        say("3. COST SENSITIVITY: the same weights, five cost levels")
        print(f"{'cost (bps)':>10} {'monthly CAGR':>13} {'Sharpe':>7} {'quarterly CAGR':>15} {'Sharpe':>7} {'5% band CAGR':>13} {'Sharpe':>7}")
        for bps in (0, 5, 25, 50, 100):
            m, q, b = (pf.backtest(r, app, LOOKBACK, e, bps, band) for e, band in ((21, None), (63, None), (21, 0.05)))
            print(f"{bps:>10} {m['cagr']:>13.2%} {m['sharpe']:>7.2f} {q['cagr']:>15.2%} {q['sharpe']:>7.2f} "
                  f"{b['cagr']:>13.2%} {b['sharpe']:>7.2f}")
        print("costs scale with turnover: the policy that trades most loses most as costs rise")

    say("4. LOOK-AHEAD BIAS: an in-sample 'backtest' vs the honest one")
    test = r[LOOKBACK:]
    cheat_w = np.zeros(n)                                         # fitted ON the test period: the future is known
    cheat_w[inv] = T.build_weights(test[:, inv], names, IPS_A, "max_sharpe", IPS_A.min_bond_share)
    cheat = pf.backtest(r, lambda past: cheat_w, LOOKBACK, 63, COST_BPS)
    honest = pf.backtest(r, embed(T.strategy(IPS_A, names, "max_sharpe"), inv, n), LOOKBACK, 63, COST_BPS)
    print(HEAD)
    print(row("max-Sharpe, fitted on the test", cheat))
    print(row("max-Sharpe, walk-forward", honest))
    print(f"Same method, same caps, same days. Knowing the test period in advance is worth "
          f"{cheat['sharpe'] - honest['sharpe']:+.2f} Sharpe and {cheat['cagr'] - honest['cagr']:+.1%} a year here.")
    print("The first row is not a backtest. It is a description of the past with the answers visible.")

    if not fast:
        say("5. SURVIVORSHIP: choosing the universe with hindsight")
        stocks = [i for i in inv if sector_of(px.tickers[i]) not in ("Bonds", "Commodities")]
        total = px.close[-1, stocks] / px.close[0, stocks] - 1
        keep = [stocks[i] for i in np.argsort(total)[5:]]         # drop the 5 worst: they 'left the index'
        all_bt = pf.backtest(r, embed(lambda p: pf.equal_weight(p.shape[1]), stocks, n), LOOKBACK, 63, COST_BPS)
        surv_bt = pf.backtest(r, embed(lambda p: pf.equal_weight(p.shape[1]), keep, n), LOOKBACK, 63, COST_BPS)
        print(HEAD)
        print(row(f"equal weight, all {len(stocks)} stocks", all_bt))
        print(row(f"equal weight, {len(keep)} 'survivors'", surv_bt))
        dropped = ", ".join(px.tickers[stocks[i]] for i in np.argsort(total)[:5])
        print(f"dropped with hindsight: {dropped}. Gain from that alone: {surv_bt['cagr'] - all_bt['cagr']:+.1%} a year.")
        print("A real test needs the list of names as it stood on each date, delisted companies included.")

        say("6. OVERFITTING: keep the best of 200 random strategies")
        rng = np.random.default_rng(3)
        half = len(test) // 2
        first, second = test[:half, inv], test[half:, inv]
        trials = rng.dirichlet(np.full(len(inv), 0.3), size=200)  # 200 random long-only portfolios
        d1, d2 = first @ trials.T, second @ trials.T
        s1 = d1.mean(axis=0) / d1.std(axis=0, ddof=1)             # daily Sharpe (no risk-free), per trial
        s2 = d2.mean(axis=0) / d2.std(axis=0, ddof=1)
        best = int(np.argmax(s1))
        ann = np.sqrt(252)
        sr0 = expected_max_sharpe(s1)
        print(f"200 random portfolios, scored on the first {half} test days (annualised Sharpe, no risk-free):")
        print(f"  median trial                 {np.median(s1) * ann:5.2f}")
        print(f"  best trial (the one you would publish) {s1[best] * ann:5.2f}")
        print(f"  same portfolio on the next {len(second)} days   {s2[best] * ann:5.2f}   (median trial there: {np.median(s2) * ann:5.2f})")
        print(f"  rank of that portfolio in the second half: {int((s2 > s2[best]).sum()) + 1} of 200")
        print(f"spread of the 200 Sharpe ratios: {s1.std(ddof=1) * ann:.2f}; luck alone lifts the best of 200 by "
              f"about {sr0 * ann:.2f} above the average trial")
        print(f"deflated Sharpe ratio of the best trial (benchmark = average trial + that luck): "
              f"{deflated_sharpe(d1[:, best], s1.mean() + sr0):.2f}  (a probability; you want it near 1)")
        print(f"same test without counting the 199 other trials (benchmark = average trial):          "
              f"{deflated_sharpe(d1[:, best], s1.mean()):.2f}")

    say("WHAT TO TAKE AWAY")
    print("- A backtest is honest only if every decision uses data from before the day it is made.")
    print("- Report costs, turnover and drawdown next to the return, and say how many variants you tried.")
    print("- The synthetic market has constant drifts and no delisted names. These numbers are a worked")
    print("  example of the method. They prove nothing about real markets.")
    print("Education, not investment advice.")


if __name__ == "__main__":
    main()
