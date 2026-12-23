"""Chapter 47. Portfolio theory I: returns, covariance, shrinkage, mean-variance.

What it teaches
  1. Expected return, variance, covariance and correlation of two assets, with
     every step printed so you can redo it on paper.
  2. Diversification: portfolio volatility falls as holdings are added, down to
     a floor set by what the holdings share.
  3. Why the sample covariance matrix is a weak input when history is short,
     and what Ledoit-Wolf shrinkage changes.
  4. Mean-variance optimisation without constraints: extreme weights, and how
     far they move when the estimation window moves (error maximisation).
  5. The same optimiser with constraints (long-only, weight cap, sector cap):
     minimum-variance and maximum-Sharpe portfolios, and the efficient frontier.

Run
    cd agents-handbook && python3 -m chapters.ch47_portfolio_theory

Experiment
  * Change CAP (largest single weight) or SECTOR_CAP and rerun.
  * Change RF, the risk-free rate used in the Sharpe ratio.

All maths comes from common/portfolio.py. The market is synthetic, so the
numbers teach the method and say nothing about real securities.
Education only. Not investment advice.
"""
from __future__ import annotations

import os

import numpy as np

from common.market import get_prices, sector_of
from common.portfolio import (annual_mean, efficient_frontier, equal_weight, max_sharpe, min_variance,
                              port_return, port_vol, sample_cov, sharpe, shrunk_cov)

RF = 0.03
CAP = 0.15
SECTOR_CAP = 0.20
FAST = os.environ.get("FAST") == "1"

# Load the whole market, then drop the index fund: MKT is the benchmark, and an
# optimiser given both a fund and its own ingredients learns nothing new.
_ALL = get_prices()
TICKERS = [t for t in _ALL.tickers if t != "MKT"]
PX = _ALL.subset(TICKERS)
R = PX.returns()
SECTORS = [sector_of(t) for t in TICKERS]


def top(w: np.ndarray, k: int = 5) -> str:
    order = np.argsort(-np.abs(w))[:k]
    return ", ".join(f"{TICKERS[i]} {w[i]:+.0%}" for i in order)


def two_assets(a: str = "ALFA", b: str = "BOND", wa: float = 0.6) -> None:
    ia, ib = TICKERS.index(a), TICKERS.index(b)
    ra, rb = R[:, ia], R[:, ib]
    mu_a, mu_b = ra.mean() * 252, rb.mean() * 252
    var_a, var_b = ra.var(ddof=1) * 252, rb.var(ddof=1) * 252
    cov = np.cov(ra, rb, ddof=1)[0, 1] * 252
    sa, sb = np.sqrt(var_a), np.sqrt(var_b)
    rho = cov / (sa * sb)
    wb = 1 - wa
    print(f"1) Two assets by hand: {a} and {b} ({len(ra)} daily returns, annualised)")
    print(f"   expected return  mu_{a} = {mu_a:.4f}   mu_{b} = {mu_b:.4f}")
    print(f"   variance         var_{a} = {var_a:.5f}  var_{b} = {var_b:.5f}")
    print(f"   volatility       sd_{a} = {sa:.4f}    sd_{b} = {sb:.4f}")
    print(f"   covariance       cov = {cov:.5f}")
    print(f"   correlation      rho = cov/(sd_a*sd_b) = {cov:.5f}/({sa:.4f}*{sb:.4f}) = {rho:.3f}")
    mu_p = wa * mu_a + wb * mu_b
    var_p = wa ** 2 * var_a + wb ** 2 * var_b + 2 * wa * wb * cov
    print(f"   portfolio {wa:.0%} {a} / {wb:.0%} {b}:")
    print(f"     return   = {wa}*{mu_a:.4f} + {wb:.1f}*{mu_b:.4f} = {mu_p:.4f}")
    print(f"     variance = {wa}^2*{var_a:.5f} + {wb:.1f}^2*{var_b:.5f} + 2*{wa}*{wb:.1f}*{cov:.5f} = {var_p:.5f}")
    print(f"     vol      = sqrt({var_p:.5f}) = {np.sqrt(var_p):.4f}")
    print(f"     weighted average of the two vols = {wa * sa + wb * sb:.4f}  (what you would get if rho were 1)")
    # the same answer from the library, so the hand maths and the code agree
    w = np.array([wa, wb])
    c2 = sample_cov(R[:, [ia, ib]])
    print(f"     common.portfolio.port_vol -> {port_vol(w, c2):.4f}")
    for rho_x in (1.0, 0.5, 0.0, -0.5):
        v = np.sqrt(wa ** 2 * var_a + wb ** 2 * var_b + 2 * wa * wb * rho_x * sa * sb)
        print(f"     if rho were {rho_x:+.1f}: vol {v:.4f}")


def diversification() -> None:
    print("2) Diversification: equal weight in the first k stocks (bond and gold funds left out)")
    stocks = [i for i, s in enumerate(SECTORS) if s not in ("Bonds", "Commodities")]
    cov = sample_cov(R)
    avg_vol = float(np.sqrt(np.diag(cov))[stocks].mean())
    for k in (1, 2, 5, 10, 20):
        idx = stocks[:k]
        print(f"   k={k:2d}  portfolio vol {port_vol(equal_weight(k), cov[np.ix_(idx, idx)]):.1%}")
    print(f"   average single-stock vol {avg_vol:.1%}. The floor is the market risk every stock shares.")


def covariance_quality() -> None:
    n = len(TICKERS)
    print(f"3) Sample covariance vs Ledoit-Wolf shrinkage ({n} assets, {n * (n + 1) // 2} numbers to estimate)")
    print(f"   {'days':>5} {'cond(sample)':>13} {'delta':>6} {'cond(shrunk)':>13}")
    for days in (30, 60, 126, len(R)):
        window = R[-days:]
        s = sample_cov(window)
        sh, delta = shrunk_cov(window)
        print(f"   {days:5d} {np.linalg.cond(s):13.0f} {delta:6.3f} {np.linalg.cond(sh):13.0f}")
    print("   cond = largest eigenvalue / smallest. A big number means the inverse magnifies estimation error.")


def unconstrained() -> None:
    lam = 2.5
    print(f"4) Mean-variance with no constraints: w = inv(cov) @ (mu - rf) / lambda, lambda = {lam}")
    half = len(R) // 2
    out = []
    for name, window in (("first half ", R[:half]), ("second half", R[half:]), ("all days   ", R)):
        mu, cov = annual_mean(window), sample_cov(window)
        # closed form of: maximise w@mu - (lambda/2) w@cov@w. Legal only because
        # nothing is constrained; what is not invested sits in (or is borrowed as) cash.
        w = np.linalg.solve(cov, mu - RF) / lam
        out.append(w)
        print(f"   {name}: {top(w)}; gross {np.abs(w).sum():.0%}")
    print(f"   BOND flips from {out[0][TICKERS.index('BOND')]:+.0%} to {out[1][TICKERS.index('BOND')]:+.0%} "
          f"between the halves. Nothing about the fund changed, only the sample.")


def constrained() -> None:
    mu = annual_mean(R)
    cov, delta = shrunk_cov(R)
    print(f"5) The same problem with constraints (shrunk covariance, delta {delta:.3f}, rf {RF:.0%})")
    rows = [
        ("equal weight", equal_weight(len(mu))),
        ("min-var, long-only", min_variance(cov)),
        (f"min-var, cap {CAP:.0%}", min_variance(cov, cap=CAP)),
        (f"min-var, cap + sector {SECTOR_CAP:.0%}", min_variance(cov, cap=CAP, groups=SECTORS,
                                                             group_cap=SECTOR_CAP)),
        ("max-Sharpe, long-only", max_sharpe(mu, cov, RF)),
        (f"max-Sharpe, cap {CAP:.0%}", max_sharpe(mu, cov, RF, cap=CAP)),
    ]
    print(f"   {'portfolio':30} {'ret':>6} {'vol':>6} {'Sharpe':>6} {'held':>4} {'max w':>6}  biggest")
    for name, w in rows:
        print(f"   {name:30} {port_return(w, mu):6.1%} {port_vol(w, cov):6.1%} {sharpe(w, mu, cov, RF):6.2f} "
              f"{int((w > 0.005).sum()):4d} {w.max():6.1%}  {top(w, 3)}")
    for label, w in (rows[2], rows[3]):
        by_sector: dict[str, float] = {}
        for sec, x in zip(SECTORS, w):
            by_sector[sec] = by_sector.get(sec, 0.0) + float(x)
        print(f"   sectors, {label}: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(
            by_sector.items(), key=lambda kv: -kv[1]) if v > 0.005))
    # error maximisation again, now with the constraints on
    half = len(R) // 2
    w1 = max_sharpe(annual_mean(R[:half]), shrunk_cov(R[:half])[0], RF, cap=CAP)
    w2 = max_sharpe(annual_mean(R[half:]), shrunk_cov(R[half:])[0], RF, cap=CAP)
    print(f"   capped max-Sharpe, first half vs second half: sum |w1 - w2| = {np.abs(w1 - w2).sum():.0%}")
    mu2, cov2 = annual_mean(R[half:]), sample_cov(R[half:])
    print(f"   Sharpe earned in the second half: weights fitted on that same half (hindsight) "
          f"{sharpe(w2, mu2, cov2, RF):.2f};")
    print(f"   max-Sharpe weights fitted on the first half {sharpe(w1, mu2, cov2, RF):.2f}; "
          f"equal weight {sharpe(equal_weight(len(mu)), mu2, cov2, RF):.2f}; "
          f"first-half min-var {sharpe(min_variance(shrunk_cov(R[:half])[0], cap=CAP), mu2, cov2, RF):.2f}")


def frontier() -> None:
    mu = annual_mean(R)
    cov, _ = shrunk_cov(R)
    pts = efficient_frontier(mu, cov, points=4 if FAST else 7)
    print("6) Efficient frontier, long-only: the highest return at each level of volatility")
    print(f"   {'vol':>6} {'ret':>6} {'Sharpe':>6}  biggest")
    for vol, ret, w in pts:
        print(f"   {vol:6.1%} {ret:6.1%} {(ret - RF) / vol:6.2f}  {top(w, 3)}")
    print("   First row = minimum variance. Last row = everything in the single highest-return asset.")


def main() -> None:
    two_assets()
    diversification()
    covariance_quality()
    unconstrained()
    constrained()
    frontier()


if __name__ == "__main__":
    main()
