"""Portfolio maths used by the finance chapters and the portfolio app.

Plain numpy + scipy, written to be read. Every function takes daily simple
returns (rows = days, columns = assets) or a covariance matrix and returns
weights that sum to 1. Education only; not investment advice.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform

TRADING_DAYS = 252


# ---------- estimates ---------------------------------------------------------
def annual_mean(returns: np.ndarray) -> np.ndarray:
    return returns.mean(axis=0) * TRADING_DAYS


def sample_cov(returns: np.ndarray) -> np.ndarray:
    return np.cov(returns, rowvar=False, ddof=1) * TRADING_DAYS


def shrunk_cov(returns: np.ndarray, delta: float | None = None) -> tuple[np.ndarray, float]:
    """Ledoit-Wolf style shrinkage toward a scaled identity.

    cov = (1 - delta) * sample + delta * (average variance) * I
    delta is estimated from the data when not given (Ledoit & Wolf 2004,
    'A well-conditioned estimator for large-dimensional covariance matrices').
    """
    x = returns - returns.mean(axis=0)
    t, n = x.shape
    s = x.T @ x / t
    mu = np.trace(s) / n
    if delta is None:
        d2 = np.sum((s - mu * np.eye(n)) ** 2) / n
        b2 = min(sum(np.sum((np.outer(r, r) - s) ** 2) for r in x) / (t ** 2) / n, d2)
        delta = float(b2 / d2) if d2 > 0 else 0.0
    cov = (1 - delta) * s + delta * mu * np.eye(n)
    return cov * TRADING_DAYS, float(delta)


# ---------- portfolio statistics ---------------------------------------------
def port_return(w, mu) -> float:
    return float(w @ mu)


def port_vol(w, cov) -> float:
    return float(np.sqrt(w @ cov @ w))


def sharpe(w, mu, cov, rf: float = 0.03) -> float:
    v = port_vol(w, cov)
    return (port_return(w, mu) - rf) / v if v > 0 else 0.0


def risk_contributions(w, cov) -> np.ndarray:
    """Share of total variance coming from each asset; sums to 1."""
    m = cov @ w
    return w * m / float(w @ m)


# ---------- optimisers --------------------------------------------------------
def _solve(obj, n, cap, groups=None, group_cap=None, w0=None, extra=None):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if groups is not None and group_cap is not None:
        for g in sorted(set(groups)):
            idx = np.array([i for i, x in enumerate(groups) if x == g])
            cons.append({"type": "ineq", "fun": lambda w, idx=idx: group_cap - w[idx].sum()})
    cons += extra or []
    w0 = np.full(n, 1.0 / n) if w0 is None else w0
    r = minimize(obj, w0, method="SLSQP", bounds=[(0.0, cap)] * n, constraints=cons,
                 options={"maxiter": 500, "ftol": 1e-10})
    w = np.clip(r.x, 0, None)
    return w / w.sum()


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def min_variance(cov, cap=1.0, groups=None, group_cap=None) -> np.ndarray:
    return _solve(lambda w: w @ cov @ w, len(cov), cap, groups, group_cap)


def max_sharpe(mu, cov, rf=0.03, cap=1.0, groups=None, group_cap=None) -> np.ndarray:
    return _solve(lambda w: -sharpe(w, mu, cov, rf), len(cov), cap, groups, group_cap)


def target_vol(mu, cov, vol_target, cap=1.0, groups=None, group_cap=None) -> np.ndarray:
    """Highest expected return whose volatility stays at or under the target."""
    extra = [{"type": "ineq", "fun": lambda w: vol_target ** 2 - w @ cov @ w}]
    return _solve(lambda w: -(w @ mu), len(cov), cap, groups, group_cap,
                  w0=min_variance(cov, cap, groups, group_cap), extra=extra)


def efficient_frontier(mu, cov, points=12, cap=1.0) -> list[tuple[float, float, np.ndarray]]:
    lo = port_vol(min_variance(cov, cap), cov)
    hi = float(np.sqrt(np.max(np.diag(cov))))
    out = []
    for v in np.linspace(lo, hi, points):
        w = target_vol(mu, cov, v, cap)
        out.append((port_vol(w, cov), port_return(w, mu), w))
    return out


def risk_parity(cov, cap=1.0) -> np.ndarray:
    """Equal risk contribution (Maillard, Roncalli & Teiletche 2010)."""
    n = len(cov)

    def obj(w):
        rc = risk_contributions(w, cov)
        return float(np.sum((rc - 1.0 / n) ** 2)) * 1e4
    iv = 1.0 / np.sqrt(np.diag(cov))
    return _solve(obj, n, cap, w0=iv / iv.sum())


def hrp(returns: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity (Lopez de Prado 2016): cluster, order, split."""
    cov = sample_cov(returns)
    corr = np.corrcoef(returns, rowvar=False)
    dist = np.sqrt(np.clip((1 - corr) / 2.0, 0, None))
    np.fill_diagonal(dist, 0.0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), method="single")))
    w = np.ones(len(cov))

    def cluster_var(items):
        sub = cov[np.ix_(items, items)]
        iv = 1.0 / np.diag(sub)
        iv /= iv.sum()
        return float(iv @ sub @ iv)

    stack = [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        left, right = items[: len(items) // 2], items[len(items) // 2:]
        vl, vr = cluster_var(left), cluster_var(right)
        alpha = 1.0 - vl / (vl + vr)          # less risky half gets more weight
        w[left] *= alpha
        w[right] *= 1.0 - alpha
        stack += [left, right]
    return w / w.sum()


def black_litterman(cov, market_w, P, Q, tau=0.05, risk_aversion=2.5, view_conf=None):
    """Posterior expected returns (Black & Litterman 1992; He & Litterman 1999).

    pi  = risk_aversion * cov @ market_w                       (what the market implies)
    mu  = inv(inv(tau*cov) + P' inv(Omega) P) @ (inv(tau*cov) pi + P' inv(Omega) Q)
    P: views x assets, Q: view returns. Omega defaults to diag(P tau cov P').
    """
    P, Q = np.atleast_2d(P).astype(float), np.asarray(Q, dtype=float)
    pi = risk_aversion * cov @ market_w
    ts = tau * cov
    omega = np.diag(np.diag(P @ ts @ P.T)) if view_conf is None else np.diag(
        np.diag(P @ ts @ P.T) * (1.0 / np.asarray(view_conf) - 1.0 + 1e-9))
    a = np.linalg.inv(ts)
    oi = np.linalg.inv(omega)
    post = np.linalg.solve(a + P.T @ oi @ P, a @ pi + P.T @ oi @ Q)
    return pi, post


# ---------- risk and performance ---------------------------------------------
def max_drawdown(values: np.ndarray) -> float:
    peak = np.maximum.accumulate(values)
    return float(np.min(values / peak - 1.0))


def var_cvar(daily_returns: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Historical one-day value at risk and expected shortfall, as positive losses."""
    q = np.quantile(daily_returns, 1 - level)
    tail = daily_returns[daily_returns <= q]
    return float(-q), float(-tail.mean()) if len(tail) else float(-q)


def performance(daily_returns: np.ndarray, rf: float = 0.03) -> dict:
    values = np.cumprod(1.0 + daily_returns)
    years = len(daily_returns) / TRADING_DAYS
    cagr = values[-1] ** (1 / years) - 1
    vol = daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS)
    down = daily_returns[daily_returns < 0].std(ddof=1) * np.sqrt(TRADING_DAYS)
    var, cvar = var_cvar(daily_returns)
    return {"cagr": float(cagr), "vol": float(vol), "sharpe": float((cagr - rf) / vol) if vol else 0.0,
            "sortino": float((cagr - rf) / down) if down else 0.0, "max_drawdown": max_drawdown(values),
            "var95": var, "cvar95": cvar}


def backtest(returns: np.ndarray, weight_fn, lookback=252, rebalance=21, cost_bps=5.0,
             band: float | None = None) -> dict:
    """Walk forward: at each rebalance date fit on the PAST `lookback` days only,
    then hold. Costs are charged on turnover. `band` = only trade when any weight
    has drifted more than this from target (threshold rebalancing)."""
    t, n = returns.shape
    w = np.zeros(n)
    target = None
    daily, turnover, trades = [], 0.0, 0
    for day in range(lookback, t):
        if (day - lookback) % rebalance == 0:
            target = weight_fn(returns[day - lookback:day])      # no look-ahead: data strictly before `day`
            drift = np.abs(w - target).max() if w.sum() > 0 else 1.0
            if band is None or drift > band:
                traded = np.abs(target - w).sum()
                turnover += traded
                trades += 1
                cost = traded * cost_bps / 1e4
                w = target.copy()
            else:
                cost = 0.0
        else:
            cost = 0.0
        r = float(w @ returns[day]) - cost
        daily.append(r)
        w = w * (1 + returns[day])
        w = w / w.sum()
    daily = np.array(daily)
    out = performance(daily)
    out.update({"turnover": float(turnover), "rebalances": trades, "daily": daily})
    return out


if __name__ == "__main__":
    from common.market import get_prices
    px = get_prices()
    r = px.returns()
    mu = annual_mean(r)
    cov, delta = shrunk_cov(r)
    print(f"shrinkage delta = {delta:.3f}")
    for name, w in [("equal", equal_weight(len(mu))), ("min-var", min_variance(cov, cap=0.15)),
                    ("max-sharpe", max_sharpe(mu, cov, cap=0.15)), ("risk-parity", risk_parity(cov)),
                    ("hrp", hrp(r))]:
        print(f"{name:11} ret {port_return(w, mu):6.1%} vol {port_vol(w, cov):6.1%} "
              f"sharpe {sharpe(w, mu, cov):5.2f} max w {w.max():5.1%}")
    bt = backtest(r, lambda past: risk_parity(shrunk_cov(past)[0]))
    print({k: round(v, 3) for k, v in bt.items() if k != "daily"})
