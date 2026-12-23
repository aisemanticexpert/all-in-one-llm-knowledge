"""Chapter 48. Portfolio theory II: risk parity, HRP and Black-Litterman.

What it teaches
  1. Risk contributions: an equal-weight portfolio is not equal in risk.
     Equal risk contribution (risk parity) fixes that without any return forecast.
  2. Hierarchical Risk Parity in three steps: cluster, order, split.
  3. Black-Litterman on eight assets with one view: implied returns, P and Q,
     posterior returns, and how the weights tilt.
  4. A comparison of every method: fitted on the first two years, then held
     through the third year that none of them saw.

Run
    cd agents-handbook && python3 -m chapters.ch48_risk_based_methods

Experiment
  * Change VIEW_Q (the view: ALFA beats BANK by this much a year).
  * Change FIT_DAYS to move the split between fitting and testing.

All maths comes from common/portfolio.py. The market is synthetic and one
test year is one sample, so the table shows how the methods behave, not which
one is best. Education only. Not investment advice.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from common.market import get_prices
from common.portfolio import (annual_mean, black_litterman, equal_weight, hrp, max_sharpe, min_variance,
                              port_vol, risk_contributions, risk_parity, sample_cov, sharpe, shrunk_cov)

RF = 0.03
CAP = 0.15
VIEW_Q = 0.05
FIT_DAYS = 504

_ALL = get_prices()
TICKERS = [t for t in _ALL.tickers if t != "MKT"]      # MKT is the benchmark, not a holding
R = _ALL.subset(TICKERS).returns()


def top(w: np.ndarray, k: int = 4, names: list[str] | None = None) -> str:
    names = names or TICKERS
    return ", ".join(f"{names[i]} {w[i]:.1%}" for i in np.argsort(-w)[:k])


def risk_contribution_demo() -> None:
    cov, _ = shrunk_cov(R)
    n = len(TICKERS)
    ew = equal_weight(n)
    rc = risk_contributions(ew, cov)
    print(f"1) Risk contributions: RC_i = w_i * (cov @ w)_i / (w @ cov @ w), and they sum to 1")
    print(f"   equal weight ({1 / n:.1%} each): share of risk  {top(rc)}  ...  "
          f"{', '.join(f'{TICKERS[i]} {rc[i]:.1%}' for i in np.argsort(rc)[:2])}")
    stocks = sum(rc[i] for i, t in enumerate(TICKERS) if t not in ("BOND", "TIPS", "GOLD"))
    print(f"   the 20 stocks hold {20 / n:.0%} of the money and {stocks:.0%} of the risk")
    rp = risk_parity(cov)
    rc2 = risk_contributions(rp, cov)
    print(f"   risk parity weights: {top(rp, 5)}  ...  smallest {TICKERS[int(np.argmin(rp))]} {rp.min():.1%}")
    print(f"   every asset now carries {rc2.min():.1%} to {rc2.max():.1%} of the risk (target 1/{n} = {1 / n:.1%})")
    print(f"   vol: equal weight {port_vol(ew, cov):.1%}, risk parity {port_vol(rp, cov):.1%}, "
          f"min-variance (cap {CAP:.0%}) {port_vol(min_variance(cov, cap=CAP), cov):.1%}")


def hrp_steps() -> None:
    print("2) HRP in three steps")
    corr = np.corrcoef(R, rowvar=False)
    dist = np.sqrt(np.clip((1 - corr) / 2.0, 0, None))
    np.fill_diagonal(dist, 0.0)
    a, b, c = TICKERS.index("ALFA"), TICKERS.index("BYTE"), TICKERS.index("BOND")
    print(f"   step 1 distance d = sqrt((1 - corr)/2): ALFA-BYTE corr {corr[a, b]:.2f} -> d {dist[a, b]:.2f}; "
          f"ALFA-BOND corr {corr[a, c]:.2f} -> d {dist[a, c]:.2f}")
    # the same two calls hrp() makes, repeated here only to show the leaf order
    order = list(leaves_list(linkage(squareform(dist, checks=False), method="single")))
    print(f"   step 2 order from the cluster tree: {' '.join(TICKERS[i] for i in order)}")
    w = hrp(R)
    left, right = order[: len(order) // 2], order[len(order) // 2:]
    print(f"   step 3 first split: left half ({TICKERS[left[0]]}..{TICKERS[left[-1]]}) gets {w[left].sum():.1%}, "
          f"right half ({TICKERS[right[0]]}..{TICKERS[right[-1]]}) gets {w[right].sum():.1%}")
    print(f"   final HRP weights: {top(w, 6)}")


def black_litterman_demo() -> None:
    names = ["ALFA", "BANK", "MEDI", "FOOD", "VOLT", "OILX", "BOND", "GOLD"]
    idx = [TICKERS.index(t) for t in names]
    cov = shrunk_cov(R)[0][np.ix_(idx, idx)]
    # The synthetic market has no market caps, so these reference weights are an
    # assumption made for the example. With real data use market-cap weights.
    market_w = np.array([0.20, 0.12, 0.10, 0.08, 0.06, 0.06, 0.30, 0.08])
    P = np.zeros(len(names))
    P[names.index("ALFA")], P[names.index("BANK")] = 1.0, -1.0     # relative view: ALFA minus BANK
    pi, post = black_litterman(cov, market_w, P, [VIEW_Q])
    print(f"3) Black-Litterman, one view: ALFA beats BANK by {VIEW_Q:.0%} a year")
    print(f"   {'':10}" + "".join(f"{t:>7}" for t in names))
    print(f"   {'market w':10}" + "".join(f"{x:7.1%}" for x in market_w))
    print(f"   {'implied':10}" + "".join(f"{x:7.2%}" for x in pi))
    print(f"   {'P':10}" + "".join(f"{x:+7.0f}" for x in P) + f"    Q = {VIEW_Q:.2%}")
    print(f"   {'posterior':10}" + "".join(f"{x:7.2%}" for x in post))
    print(f"   ALFA minus BANK: implied {pi[0] - pi[1]:.2%}, view {VIEW_Q:.2%}, posterior {post[0] - post[1]:.2%}")
    # implied and posterior returns are excess returns, so the risk-free rate here is 0
    w0 = max_sharpe(pi, cov, rf=0.0)
    w1 = max_sharpe(post, cov, rf=0.0)
    print(f"   {'w, no view':10}" + "".join(f"{x:7.1%}" for x in w0) + "   (the market weights come back)")
    print(f"   {'w, view':10}" + "".join(f"{x:7.1%}" for x in w1))
    _, post_sure = black_litterman(cov, market_w, P, [VIEW_Q], view_conf=[0.9])
    print(f"   same view at 90% confidence: posterior ALFA minus BANK {post_sure[0] - post_sure[1]:.2%}")


def reference_weights() -> np.ndarray:
    """A made-up neutral portfolio for Black-Litterman on all 23 assets:
    70% spread over the 20 stocks, 15% BOND, 10% TIPS, 5% GOLD."""
    w = np.full(len(TICKERS), 0.70 / 20)
    for t, x in (("BOND", 0.15), ("TIPS", 0.10), ("GOLD", 0.05)):
        w[TICKERS.index(t)] = x
    return w


def compare() -> None:
    fit, test = R[:FIT_DAYS], R[FIT_DAYS:]
    mu, (cov, _) = annual_mean(fit), shrunk_cov(fit)
    n = len(TICKERS)
    P = np.zeros(n)
    P[TICKERS.index("ALFA")], P[TICKERS.index("BANK")] = 1.0, -1.0
    _, post = black_litterman(cov, reference_weights(), P, [VIEW_Q])
    iv = 1.0 / np.sqrt(np.diag(cov))
    methods = [
        ("equal weight", "nothing", equal_weight(n)),
        ("inverse volatility", "vols", iv / iv.sum()),
        (f"min-variance, cap {CAP:.0%}", "cov", min_variance(cov, cap=CAP)),
        (f"max-Sharpe, cap {CAP:.0%}", "mu + cov", max_sharpe(mu, cov, RF, cap=CAP)),
        ("risk parity (ERC)", "cov", risk_parity(cov)),
        ("HRP", "cov", hrp(fit)),
        ("Black-Litterman, 1 view", "cov + views", max_sharpe(post, cov, rf=0.0, cap=CAP)),
    ]
    mu_t, cov_t = annual_mean(test), sample_cov(test)
    print(f"4) All methods: fitted on days 1-{FIT_DAYS}, then held for the next {len(test)} days (cap {CAP:.0%} where shown)")
    print(f"   {'method':24} {'needs':12} {'max w':>6} {'eff.N':>5} {'fit vol':>8} {'test vol':>8} {'test ret':>8} {'test Sharpe':>11}")
    for name, needs, w in methods:
        print(f"   {name:24} {needs:12} {w.max():6.1%} {1 / np.sum(w ** 2):5.1f} {port_vol(w, cov):8.1%} "
              f"{port_vol(w, cov_t):8.1%} {float(w @ mu_t):8.1%} {sharpe(w, mu_t, cov_t, RF):11.2f}")
    print("   eff.N = 1 / sum(w^2): how many equal positions the portfolio behaves like.")
    print("   Weights, eff.N and the vol ranking belong to the method. The test Sharpe is one draw on made-up data.")


def main() -> None:
    risk_contribution_demo()
    hrp_steps()
    black_litterman_demo()
    compare()


if __name__ == "__main__":
    main()
