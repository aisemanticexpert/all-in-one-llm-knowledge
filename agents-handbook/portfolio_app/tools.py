"""Tools for the portfolio app. Every number is computed here, in Python.

Two layers:
  1. plain functions (build_weights, measure_risk, check_rules ...) that take
     arrays and typed records. The backtest in Chapter 51 calls these directly.
  2. @tool wrappers the agents can call. A wrapper takes a few small arguments,
     reads the large data from the Workspace, writes its result back to the
     Workspace and returns a short summary to the model.

Why the Workspace: weights, covariances and risk numbers never travel through
the model's text. The model chooses and explains; it never copies a number
from one tool into another, so it cannot mistype one.

All the maths comes from common/portfolio.py, common/market.py and
common/scanner.py. Education only. Not investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import ValidationError

from common import portfolio as pf
from common.agent import tool
from common.market import UNIVERSE, Prices, get_prices, sector_of
from common.scanner import scan
from portfolio_app.models import (HOUSE, IPS, Challenge, ComplianceResult, PaperOrder, Proposal,
                                  RebalancePolicy, Review, RiskReport, RuleCheck)

BENCHMARK = "MKT"            # the market fund is the yardstick, not a holding
BONDS = "Bonds"
RF = 0.03                    # risk-free rate used in Sharpe ratios
MU_SHRINK = 0.5              # pull each historical mean halfway to the average: means are noisy
TILT = 0.005                 # a chart on the watchlist adds 0.5 points of expected return, no more
TILT_RULES = ("breakout_20d", "reclaim_ma20")
BOND_SPLIT_CAP = 0.6         # no bond fund above 60% of the bond sleeve
DUST = 0.002                 # weights under 0.2% are dropped: not worth an order
METHODS = ("min_variance", "risk_parity", "hrp", "max_sharpe", "target_vol")
DISCLAIMER = "Education, not investment advice. Prices here are synthetic."


# ---------------------------------------------------------------- workspace
@dataclass
class Workspace:
    """The shared state of one run (a blackboard). Agents see it only through tools."""
    prices: Prices
    audit: Any = None
    llm: Any = None                      # None = offline, the scripted model plays every agent
    portfolio_value: float = 100_000.0
    request: str = ""
    ips: IPS | None = None
    intake: dict | None = None           # last save_ips result (missing fields, questions)
    watchlist: dict | None = None
    research: dict | None = None
    proposal: Proposal | None = None
    risk: RiskReport | None = None
    compliance: ComplianceResult | None = None
    review: Review | None = None
    facts: dict | None = None
    report_md: str | None = None
    orders: list[PaperOrder] | None = None
    round: int = 0
    history: list[dict] = field(default_factory=list)   # one line per optimiser round


_WS: Workspace | None = None


def bind(ws: Workspace) -> Workspace:
    """Point the tools at one run's workspace."""
    global _WS
    _WS = ws
    return ws


def current() -> Workspace:
    if _WS is None:
        raise RuntimeError("no workspace bound: call tools.bind(Workspace(...)) first")
    return _WS


def new_workspace(**kw) -> Workspace:
    return bind(Workspace(prices=get_prices(), **kw))


# ---------------------------------------------------------------- plain maths
def investable(ips: IPS, all_tickers: list[str]) -> list[str]:
    """Universe minus the benchmark minus everything the IPS excludes."""
    return [t for t in all_tickers if t != BENCHMARK and t not in ips.excluded_tickers
            and sector_of(t) not in ips.excluded_sectors]


def choose_method(ips: IPS) -> tuple[str, str]:
    """The house rule that maps an IPS to an optimiser, with the reason."""
    if ips.objective == "preservation" or ips.risk_tolerance == 1:
        return "min_variance", "capital preservation comes first, so take the lowest-volatility mix"
    if ips.objective == "income":
        return "risk_parity", "an income investor should not depend on one holding, so spread risk equally"
    if ips.objective == "balanced":
        return "hrp", "a balanced mandate needs no return forecast: split risk across clusters of similar assets"
    if ips.risk_tolerance <= 2:
        return "max_sharpe", "cautious growth: the best return per unit of risk, inside the caps"
    return "target_vol", "growth with room for risk: the most expected return under the volatility ceiling"


def enforce_caps(w: np.ndarray, cap: float, groups: list[str], group_cap: float) -> np.ndarray:
    """Clip names and sectors to their caps and hand the excess to holdings with room.

    The solvers in common/portfolio.py respect caps up to a tolerance; risk
    parity and HRP do not know about sector caps at all. This makes the result
    exact for all five methods."""
    w = np.clip(np.asarray(w, dtype=float), 0, None)
    w = w / w.sum()
    garr = np.array(groups)
    for _ in range(200):
        w = np.minimum(w, cap)
        for g in set(groups):
            idx = garr == g
            s = w[idx].sum()
            if s > group_cap:
                w[idx] *= group_cap / s
        deficit = 1.0 - w.sum()
        if deficit < 1e-12:
            break
        full = {g for g in set(groups) if w[garr == g].sum() >= group_cap - 1e-12}
        free = np.array([w[i] < cap - 1e-12 and groups[i] not in full for i in range(len(w))])
        if not free.any():
            raise ValueError("caps cannot be met: not enough holdings or sectors for these limits")
        held = free & (w > 0)                    # give the excess to names already held, in proportion;
        base = np.where(held, w, 0.0) if held.any() else free.astype(float)   # open new names only if forced
        w = w + deficit * base / base.sum()
    return w


def check_feasible(ips: IPS, tickers: list[str], bond_share: float) -> None:
    risky = [t for t in tickers if sector_of(t) != BONDS]
    sleeve = 1.0 - bond_share
    by_sector: dict[str, int] = {}
    for t in risky:
        by_sector[sector_of(t)] = by_sector.get(sector_of(t), 0) + 1
    room = sum(min(ips.sector_cap, n * ips.max_weight) for n in by_sector.values())
    if room < sleeve - 1e-9:
        raise ValueError(f"infeasible: caps leave room for {room:.0%} but the risky sleeve is {sleeve:.0%}; "
                         "raise max_weight or sector_cap, or exclude less")


def estimate(returns: np.ndarray, tilt: np.ndarray | None = None):
    """Expected returns (shrunk toward their average) and a shrunk covariance."""
    mu = pf.annual_mean(returns)
    mu = MU_SHRINK * mu.mean() + (1 - MU_SHRINK) * mu
    if tilt is not None:
        mu = mu + tilt
    cov, delta = pf.shrunk_cov(returns)
    return mu, cov, delta


def build_weights(returns: np.ndarray, tickers: list[str], ips: IPS, method: str, bond_share: float,
                  tilt: dict[str, float] | None = None, vol_target: float | None = None) -> np.ndarray:
    """Weights for `tickers` (columns of `returns`), summing to 1, inside the IPS caps.

    Two sleeves. The bond sleeve gets `bond_share` (the IPS floor or more). The
    risky sleeve gets the rest and is optimised by the chosen method. Caps are
    stated for the whole portfolio, so inside the risky sleeve they are divided
    by the sleeve size: 10% of the portfolio = 12.5% of an 80% sleeve."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose one of {METHODS}")
    sectors = [sector_of(t) for t in tickers]
    bond = [i for i, s in enumerate(sectors) if s == BONDS]
    risky = [i for i, s in enumerate(sectors) if s != BONDS]
    bond_share = float(bond_share) if bond else 0.0
    check_feasible(ips, tickers, bond_share)
    sleeve = 1.0 - bond_share
    cap, gcap = min(1.0, ips.max_weight / sleeve), min(1.0, ips.sector_cap / sleeve)
    groups = [sectors[i] for i in risky]
    r = returns[:, risky]
    tl = np.array([(tilt or {}).get(tickers[i], 0.0) for i in risky])
    mu, cov, _ = estimate(r, tl)
    if method == "min_variance":
        w = pf.min_variance(cov, cap, groups, gcap)
    elif method == "max_sharpe":
        w = pf.max_sharpe(mu, cov, RF, cap, groups, gcap)
    elif method == "target_vol":
        # the target is for the whole portfolio; bonds add little risk, so the sleeve may run hotter
        target = vol_target or HOUSE["vol_budget"][ips.risk_tolerance]
        w = pf.target_vol(mu, cov, target / sleeve, cap, groups, gcap)
    elif method == "risk_parity":
        w = pf.risk_parity(cov, cap)
    else:
        w = pf.hrp(r)
    w = enforce_caps(w, cap, groups, gcap)
    w[w < DUST / sleeve] = 0.0
    w = enforce_caps(w, cap, groups, gcap)
    full = np.zeros(len(tickers))
    full[risky] = sleeve * w
    if bond:
        wb = pf.min_variance(pf.sample_cov(returns[:, bond]), cap=BOND_SPLIT_CAP) if len(bond) > 1 else np.ones(1)
        full[bond] = bond_share * wb
    return full / full.sum()


def strategy(ips: IPS, tickers: list[str], method: str | None = None, bond_share: float | None = None):
    """A weight function for common.portfolio.backtest: past returns in, weights out."""
    m = method or choose_method(ips)[0]
    b = ips.min_bond_share if bond_share is None else bond_share
    return lambda past: build_weights(past, tickers, ips, m, b)


def measure_risk(w: np.ndarray, tickers: list[str], returns: np.ndarray, market: np.ndarray) -> RiskReport:
    """Risk of fixed weights over the sample. In-sample: the weights were fitted on these days."""
    _, cov, _ = estimate(returns)
    daily = returns @ w
    perf = pf.performance(daily, RF)
    beta = float(np.cov(daily, market)[0, 1] / market.var(ddof=1))
    rc = pf.risk_contributions(w, cov)
    sectors = [sector_of(t) for t in tickers]
    sw: dict[str, float] = {}
    for s, x in zip(sectors, w):
        if x > 0:
            sw[s] = sw.get(s, 0.0) + float(x)
    bond = np.array([s == BONDS for s in sectors])
    values = np.cumprod(1 + daily)
    worst = float((values[63:] / values[:-63] - 1).min())
    hhi = float(np.sum(w ** 2))
    return RiskReport(
        volatility=pf.port_vol(w, cov), realised_vol=perf["vol"], max_drawdown=perf["max_drawdown"],
        var95=perf["var95"], cvar95=perf["cvar95"], beta=beta, hhi=hhi, effective_n=1.0 / hhi,
        top5_weight=float(np.sort(w)[-5:].sum()), holdings=int((w > 0).sum()),
        risk_share={t: float(x) for t, x in zip(tickers, rc) if w[tickers.index(t)] > 0},
        bond_weight=float(w[bond].sum()), bond_risk_share=float(rc[bond].sum()),
        stress_market_shock=beta * -0.20, stress_worst_quarter=worst,
        sector_weights=dict(sorted(sw.items(), key=lambda kv: -kv[1])))


def check_rules(ips: IPS, weights: dict[str, float], risk: RiskReport, round_no: int = 1) -> ComplianceResult:
    """Pre-trade rule checks in plain code. The model cannot argue with an `if`."""
    eps = 1e-6
    checks: list[RuleCheck] = []

    def add(rule, ok, detail, code=""):
        checks.append(RuleCheck(rule=rule, passed=bool(ok), detail=detail, code="" if ok else code))

    total = sum(weights.values())
    add("R1 weights sum to 100%", abs(total - 1) < 1e-6, f"sum = {total:.4%}", "SUM")
    low = min(weights.values())
    add("R2 long only, no borrowing", low >= -eps, f"smallest weight {low:.2%}", "NEGATIVE")
    stocks = {t: w for t, w in weights.items() if sector_of(t) != BONDS}
    t_max = max(stocks, key=stocks.get)
    add(f"R3 single holding <= {ips.max_weight:.0%}", stocks[t_max] <= ips.max_weight + eps,
        f"largest is {t_max} at {stocks[t_max]:.2%}", "NAME_CAP")
    sect: dict[str, float] = {}
    for t, w in stocks.items():
        sect[sector_of(t)] = sect.get(sector_of(t), 0.0) + w
    s_max = max(sect, key=sect.get)
    add(f"R4 sector <= {ips.sector_cap:.0%}", sect[s_max] <= ips.sector_cap + eps,
        f"largest is {s_max} at {sect[s_max]:.2%}", "SECTOR_CAP")
    banned = [t for t, w in weights.items() if w > eps and
              (t in ips.excluded_tickers or sector_of(t) in ips.excluded_sectors)]
    add("R5 exclusions hold zero", not banned,
        f"excluded: {', '.join(ips.excluded_sectors + ips.excluded_tickers) or 'none'}; "
        f"held: {', '.join(banned) or 'none'}", "EXCLUDED")
    bonds = sum(w for t, w in weights.items() if sector_of(t) == BONDS)
    floor = max(ips.min_bond_share, HOUSE["bond_floor"][ips.risk_tolerance])
    add(f"R6 bonds >= {floor:.0%}", bonds >= floor - eps, f"bond share {bonds:.2%}", "BOND_FLOOR")
    funds = {t: w for t, w in weights.items() if sector_of(t) == BONDS}
    f_max = max(funds.values()) if funds else 0.0
    add(f"R7 one fund <= {HOUSE['fund_cap']:.0%} (house)", f_max <= HOUSE["fund_cap"] + eps,
        f"largest fund {f_max:.2%}", "FUND_CAP")
    held = sum(1 for w in weights.values() if w > eps)
    add(f"R8 at least {HOUSE['min_holdings']} holdings (house)", held >= HOUSE["min_holdings"],
        f"{held} holdings", "TOO_FEW")
    budget = HOUSE["vol_budget"][ips.risk_tolerance]
    add(f"R9 volatility <= {budget:.0%} for risk level {ips.risk_tolerance} (house)",
        risk.volatility <= budget + eps, f"ex-ante volatility {risk.volatility:.2%}", "VOL_BUDGET")
    limit = HOUSE["stress_limit"][ips.risk_tolerance]
    add(f"R10 market -20% stress loss no worse than {limit:.0%} (house)",
        risk.stress_market_shock >= limit - eps,
        f"estimated loss {risk.stress_market_shock:.2%} (beta {risk.beta:.2f})", "STRESS")
    return ComplianceResult(passed=all(c.passed for c in checks), round=round_no, checks=checks)


def _universe_returns(ws: Workspace):
    tickers = investable(ws.ips, ws.prices.tickers)
    r = ws.prices.subset(tickers).returns()
    market = ws.prices.subset([BENCHMARK]).returns()[:, 0]
    return tickers, r, market


def _pct(x: float, nd: int = 1) -> float:
    return round(100 * float(x), nd)


# ---------------------------------------------------------------- tools: intake
@tool
def save_ips(objective: str = "", risk_tolerance: int = 0, horizon_years: int = 0, age: int = 0,
             max_weight_pct: float = 0, sector_cap_pct: float = 0, excluded_sectors: list = None,
             excluded_tickers: list = None, min_bond_pct: float = -1, rebalance: str = "",
             drift_band_pct: float = 0, accept_defaults: bool = False) -> dict:
    """Validate and store the investment policy statement (IPS).
    objective: preservation | income | balanced | growth. risk_tolerance: 1 (very low) to 5 (very high).
    Leave a field out if the investor did not state it; never guess. Returns status 'ok',
    'incomplete' with the questions to ask, or 'rejected' with the reason. accept_defaults=True fills missing fields with the house
    defaults and records each one as assumed. rebalance: monthly | quarterly | yearly."""
    ws = current()
    assumed, questions, missing = [], [], []
    if objective not in ("preservation", "income", "balanced", "growth"):
        missing.append("objective")
        questions.append("What is the money for: growth, income, a balance of both, or keeping it safe?")
    if not 1 <= int(risk_tolerance) <= 5:
        missing.append("risk_tolerance")
        questions.append("How much risk can you take, from 1 (very low) to 5 (very high)?")
    if int(horizon_years) < 1:
        missing.append("horizon_years")
        questions.append("In how many years will you need this money?")
    ws.intake = {"status": "incomplete", "missing": missing, "questions": questions}
    if missing and not accept_defaults:
        return ws.intake
    if "objective" in missing:
        objective = "balanced"
        assumed.append("objective=balanced (not stated)")
    if "risk_tolerance" in missing:
        risk_tolerance = 3
        assumed.append("risk_tolerance=3 (not stated)")
    if "horizon_years" in missing:
        horizon_years = max(65 - int(age), 5) if age else 10
        assumed.append(f"horizon_years={horizon_years} " + ("(to age 65)" if age else "(house default)"))
    stated = int(risk_tolerance)
    # ability to bear risk: money needed soon cannot ride out a fall. Use the lower of the two.
    ability = 2 if horizon_years < 5 else 3 if horizon_years < 10 else 5
    risk = min(stated, ability)
    if risk < stated:
        assumed.append(f"risk_tolerance lowered {stated}->{risk}: a {horizon_years}-year horizon cannot carry more")
    if max_weight_pct <= 0:
        max_weight_pct = 10
        assumed.append("max_weight=10% (house default)")
    if sector_cap_pct <= 0:
        sector_cap_pct = 30
        assumed.append("sector_cap=30% (house default)")
    floor = HOUSE["bond_floor"][risk]
    if min_bond_pct < 0:
        min_bond = floor
        assumed.append(f"min_bond_share={floor:.0%} (house floor for risk level {risk})")
    else:
        min_bond = max(min_bond_pct / 100, floor)
        if min_bond > min_bond_pct / 100:
            assumed.append(f"min_bond_share raised to the house floor {floor:.0%}")
    every = {"monthly": 21, "quarterly": 63, "yearly": 252}.get(rebalance)
    if every is None:
        every = 63
        assumed.append("rebalance=quarterly (house default)")
    policy = RebalancePolicy(kind="threshold" if drift_band_pct > 0 else "calendar", every_days=every,
                             band=drift_band_pct / 100 if drift_band_pct > 0 else None)
    try:                                     # pydantic checks each field; then the caps must leave a solution
        ips = IPS(objective=objective, risk_tolerance=risk, horizon_years=int(horizon_years),
                  age=int(age) or None, max_weight=max_weight_pct / 100, sector_cap=sector_cap_pct / 100,
                  excluded_sectors=list(excluded_sectors or []), excluded_tickers=list(excluded_tickers or []),
                  min_bond_share=min_bond, rebalance=policy, assumed=assumed)
        check_feasible(ips, investable(ips, ws.prices.tickers), ips.min_bond_share)
    except ValueError as e:
        reason = e.errors()[0]["msg"].removeprefix("Value error, ") if isinstance(e, ValidationError) else str(e)
        ws.intake = {"status": "rejected", "missing": [], "questions": [f"This policy cannot be built ({reason}). "
                                                                        "What would you like to change?"]}
        return ws.intake
    ws.ips = ips
    ws.intake = {"status": "ok", "missing": missing, "questions": questions, "assumed": assumed}
    return {"status": "ok", "ips": ips.model_dump(), "asked": questions}


# ---------------------------------------------------------------- tools: scanner, research
@tool
def scan_charts() -> dict:
    """Run the five chart rules over the investable universe. Returns the charts that match a rule
    today. A match is a chart pattern, not a forecast and not a buy signal."""
    ws = current()
    res = scan(ws.prices.subset(investable(ws.ips, ws.prices.tickers)))
    hits = [{"symbol": h["symbol"], "close": h["close"], "setups": h["setups"]} for h in res["hits"]]
    ws.watchlist = {"as_of": res["as_of"], "scanned": res["scanned"], "hits": hits,
                    "tilt": {h["symbol"]: TILT for h in hits if set(h["setups"]) & set(TILT_RULES)}}
    return ws.watchlist


@tool
def asset_stats() -> dict:
    """Per-asset statistics over the sample: annual return, volatility, beta to the market fund and
    worst drawdown. Stored for the optimiser; returns the extremes and sector averages."""
    ws = current()
    tickers, r, market = _universe_returns(ws)
    px = ws.prices.subset(tickers)
    years = (len(px.close) - 1) / pf.TRADING_DAYS
    rows = {}
    for j, t in enumerate(tickers):
        rows[t] = {"name": UNIVERSE[t][0], "sector": sector_of(t),
                   "ret": float((px.close[-1, j] / px.close[0, j]) ** (1 / years) - 1),
                   "vol": float(r[:, j].std(ddof=1) * np.sqrt(pf.TRADING_DAYS)),
                   "beta": float(np.cov(r[:, j], market)[0, 1] / market.var(ddof=1)),
                   "max_dd": pf.max_drawdown(px.close[:, j]), "last": float(px.close[-1, j])}
    corr = np.corrcoef(r, rowvar=False)
    np.fill_diagonal(corr, np.nan)
    by_vol = sorted(rows, key=lambda t: rows[t]["vol"])
    ws.research = {"assets": rows, "avg_corr": float(np.nanmean(corr)), "days": int(len(r)),
                   "source": ws.prices.source, "as_of": str(ws.prices.dates[-1])}
    return {"assets": len(rows), "days": len(r), "source": ws.prices.source,
            "avg_pairwise_corr": round(float(np.nanmean(corr)), 2),
            "calmest": [(t, _pct(rows[t]["vol"])) for t in by_vol[:3]],
            "wildest": [(t, _pct(rows[t]["vol"])) for t in by_vol[-3:]],
            "deepest_drawdown": min(((t, _pct(rows[t]["max_dd"])) for t in rows), key=lambda x: x[1])}


# ---------------------------------------------------------------- tools: optimiser
@tool
def optimise(method: str, bond_share_pct: float = -1, vol_target_pct: float = -1, use_tilt: bool = True) -> dict:
    """Build the proposed weights. method: min_variance | risk_parity | hrp | max_sharpe | target_vol.
    bond_share_pct: size of the bond sleeve; leave out to use the IPS floor. vol_target_pct: only for
    target_vol; leave out to aim at the house volatility budget. Caps and exclusions from the IPS are
    applied in code. Returns the top holdings and headline numbers."""
    ws = current()
    tickers, r, _ = _universe_returns(ws)
    b = ws.ips.min_bond_share if bond_share_pct < 0 else max(bond_share_pct / 100, ws.ips.min_bond_share)
    tilt = (ws.watchlist or {}).get("tilt", {}) if use_tilt and method in ("max_sharpe", "target_vol") else {}
    target = vol_target_pct / 100 if vol_target_pct > 0 else None
    w = build_weights(r, tickers, ws.ips, method, b, tilt, target)
    mu, cov, delta = estimate(r)
    ws.round = max(ws.round, 1)              # the coordinator counts the rounds
    weights = {t: float(x) for t, x in zip(tickers, w) if x > 0}
    ws.proposal = Proposal(method=method, round=ws.round, bond_share=b, weights=weights,
                           expected_return=pf.port_return(w, mu), volatility=pf.port_vol(w, cov),
                           shrinkage=delta, tilt=tilt, vol_target=target)
    top = sorted(weights.items(), key=lambda kv: -kv[1])[:5]
    return {"round": ws.round, "method": method, "bond_share_pct": _pct(b), "holdings": len(weights),
            "top5": [(t, _pct(x)) for t, x in top], "expected_return_pct": _pct(ws.proposal.expected_return),
            "volatility_pct": _pct(ws.proposal.volatility), "cov_shrinkage": round(delta, 3),
            "tilted": sorted(tilt)}


# ---------------------------------------------------------------- tools: risk
@tool
def risk_metrics() -> dict:
    """Measure the proposal: volatility, drawdown, one-day VaR and CVaR at 95%, beta, concentration,
    risk contributions and two stress scenarios. Returns the headline numbers."""
    ws = current()
    tickers, r, market = _universe_returns(ws)
    w = np.array([ws.proposal.weights.get(t, 0.0) for t in tickers])
    ws.risk = k = measure_risk(w, tickers, r, market)
    top = sorted(k.risk_share.items(), key=lambda kv: -kv[1])[:3]
    return {"volatility_pct": _pct(k.volatility), "max_drawdown_pct": _pct(k.max_drawdown),
            "var95_1d_pct": _pct(k.var95, 2), "cvar95_1d_pct": _pct(k.cvar95, 2), "beta": round(k.beta, 2),
            "effective_n": round(k.effective_n, 1), "top5_weight_pct": _pct(k.top5_weight),
            "top_risk": [(t, _pct(x)) for t, x in top],
            "bond_weight_pct": _pct(k.bond_weight), "bond_risk_share_pct": _pct(k.bond_risk_share),
            "stress_market_minus20_pct": _pct(k.stress_market_shock),
            "stress_worst_quarter_pct": _pct(k.stress_worst_quarter)}


# ---------------------------------------------------------------- tools: compliance
@tool
def check_compliance() -> dict:
    """Check the proposal against the IPS and the house limits. Returns PASS or FAIL with every
    rule's result. The verdict is computed in code and cannot be changed by the caller."""
    ws = current()
    ws.compliance = c = check_rules(ws.ips, ws.proposal.weights, ws.risk, ws.proposal.round)
    return {"verdict": "PASS" if c.passed else "FAIL", "round": c.round, "rules": len(c.checks),
            "failed": [{"rule": x.rule, "detail": x.detail, "code": x.code} for x in c.failures()]}


# ---------------------------------------------------------------- tools: coworker reviewer
@tool
def stability_check() -> dict:
    """Refit the same method on the first and the second half of the sample and compare the two
    weight sets. Large turnover between halves means the weights depend on the window."""
    ws = current()
    tickers, r, _ = _universe_returns(ws)
    p = ws.proposal
    half = len(r) // 2
    a = build_weights(r[:half], tickers, ws.ips, p.method, p.bond_share, vol_target=p.vol_target)
    b = build_weights(r[half:], tickers, ws.ips, p.method, p.bond_share, vol_target=p.vol_target)
    return {"method": p.method, "half_days": half, "turnover_between_halves_pct": _pct(np.abs(a - b).sum() / 2),
            "names_in_both": int(((a > 0) & (b > 0)).sum()), "names_first": int((a > 0).sum()),
            "names_second": int((b > 0).sum())}


@tool
def compare_alternative() -> dict:
    """Build a minimum-variance portfolio under the same caps and compare it with the proposal."""
    ws = current()
    tickers, r, market = _universe_returns(ws)
    p = ws.proposal
    alt = build_weights(r, tickers, ws.ips, "min_variance", p.bond_share)
    mu, cov, _ = estimate(r)
    return {"proposal": {"method": p.method, "return_pct": _pct(p.expected_return), "vol_pct": _pct(p.volatility)},
            "min_variance": {"return_pct": _pct(pf.port_return(alt, mu)), "vol_pct": _pct(pf.port_vol(alt, cov))}}


@tool
def save_review(verdict: str, challenges: list) -> dict:
    """Store the peer review. verdict: accept | accept with notes | challenge. challenges: a list of
    {topic, severity ('note' or 'concern'), text}."""
    ws = current()
    ws.review = Review(verdict=verdict, challenges=[Challenge(**c) for c in challenges])
    return {"saved": True, "verdict": verdict, "challenges": len(challenges)}


# ---------------------------------------------------------------- tools: reporter, approval gate
@tool
def report_facts() -> dict:
    """Every fact the report may use, already rounded. Write the rationale from these only."""
    ws = current()
    p, k, c, ips = ws.proposal, ws.risk, ws.compliance, ws.ips
    top = sorted(p.weights.items(), key=lambda kv: -kv[1])
    stocks = [(t, x) for t, x in top if sector_of(t) != BONDS]
    ws.facts = {
        "objective": ips.objective, "risk_level": ips.risk_tolerance, "horizon_years": ips.horizon_years,
        "method": p.method, "why_method": choose_method(ips)[1], "rounds": p.round,
        "bond_share_pct": _pct(p.bond_share), "holdings": k.holdings,
        "largest_holding": stocks[0][0], "largest_holding_pct": _pct(stocks[0][1]),
        "max_weight_pct": _pct(ips.max_weight), "sector_cap_pct": _pct(ips.sector_cap),
        "excluded": ips.excluded_sectors + ips.excluded_tickers,
        "expected_return_pct": _pct(p.expected_return), "volatility_pct": _pct(k.volatility),
        "vol_budget_pct": _pct(HOUSE["vol_budget"][ips.risk_tolerance]),
        "max_drawdown_pct": _pct(k.max_drawdown), "cvar95_1d_pct": _pct(k.cvar95, 2),
        "stress_market_minus20_pct": _pct(k.stress_market_shock), "beta": round(k.beta, 2),
        "compliance": "PASS" if c.passed else "FAIL", "rules_checked": len(c.checks),
        "rebalance": ips.rebalance.describe(), "data_source": ws.prices.source,
        "sample_days": len(ws.prices.close) - 1}
    return ws.facts


@tool
def draft_paper_orders() -> dict:
    """Turn the approved-by-compliance weights into a PAPER order list (whole shares at the last
    close, from cash). Nothing is sent anywhere: this app has no tool that can reach a broker."""
    ws = current()
    if not (ws.compliance and ws.compliance.passed):
        return {"error": "no order list: compliance has not passed"}
    orders, spent = [], 0.0
    for t, w in sorted(ws.proposal.weights.items(), key=lambda kv: -kv[1]):
        price = float(ws.prices.col(t)[-1])
        qty = int(w * ws.portfolio_value // price)
        if qty > 0:
            orders.append(PaperOrder(side="BUY", ticker=t, quantity=qty, price=price, value=round(qty * price, 2)))
            spent += qty * price
    ws.orders = orders
    return {"orders": len(orders), "invested": round(spent, 2), "cash_left": round(ws.portfolio_value - spent, 2),
            "status": "AWAITING_HUMAN_APPROVAL"}
