"""Market data for the finance chapters.

Offline by default: a seeded synthetic market (one market factor, sector
factors, stock-specific noise) so every example gives the same numbers on any
machine. It is made-up data for learning. Nothing here is a real price.

Real daily closes on your own machine:

    MARKET_DATA=stooq   python -m chapters.ch49_data_tools     # needs internet

Education only. Not investment advice.
"""
from __future__ import annotations

import io
import os
from dataclasses import dataclass

import numpy as np

TRADING_DAYS = 252

# ticker: (name, sector, annual drift, market beta, sector beta, idiosyncratic vol)
UNIVERSE: dict[str, tuple[str, str, float, float, float, float]] = {
    "ALFA": ("Alfa Software", "Technology", 0.14, 1.25, 0.9, 0.22),
    "BYTE": ("Byte Semiconductors", "Technology", 0.17, 1.45, 1.1, 0.28),
    "CLOU": ("Cloudline Systems", "Technology", 0.12, 1.15, 0.8, 0.24),
    "DATA": ("Datawell Analytics", "Technology", 0.10, 1.05, 0.7, 0.20),
    "BANK": ("Harbor Bank", "Financials", 0.08, 1.10, 0.9, 0.16),
    "INSR": ("Keystone Insurance", "Financials", 0.07, 0.85, 0.8, 0.14),
    "PAYS": ("Paystream", "Financials", 0.11, 1.20, 0.7, 0.22),
    "MEDI": ("Medisphere Pharma", "Health Care", 0.07, 0.65, 0.9, 0.17),
    "CARE": ("Carebridge Health", "Health Care", 0.08, 0.75, 0.8, 0.15),
    "GENE": ("Genewise Biotech", "Health Care", 0.12, 0.95, 1.1, 0.34),
    "FOOD": ("Granary Foods", "Staples", 0.05, 0.50, 0.8, 0.12),
    "HOME": ("Hearth Household", "Staples", 0.05, 0.55, 0.7, 0.11),
    "VOLT": ("Voltline Utilities", "Utilities", 0.04, 0.40, 0.9, 0.11),
    "AQUA": ("Aquaflow Water", "Utilities", 0.04, 0.35, 0.8, 0.10),
    "OILX": ("Oilex Energy", "Energy", 0.07, 0.95, 1.2, 0.24),
    "SUNP": ("Sunpath Renewables", "Energy", 0.09, 1.15, 0.8, 0.32),
    "RAIL": ("Railpoint Logistics", "Industrials", 0.08, 1.00, 0.8, 0.15),
    "AERO": ("Aerowing Aerospace", "Industrials", 0.09, 1.10, 0.9, 0.19),
    "SHOP": ("Shopfront Retail", "Consumer", 0.09, 1.15, 0.9, 0.21),
    "AUTO": ("Autovia Motors", "Consumer", 0.10, 1.35, 1.0, 0.30),
    # funds, useful as building blocks and benchmarks
    "BOND": ("Core Bond Fund", "Bonds", 0.035, 0.05, 1.0, 0.03),
    "TIPS": ("Inflation Bond Fund", "Bonds", 0.030, 0.02, 0.9, 0.035),
    "GOLD": ("Gold Trust", "Commodities", 0.045, 0.05, 1.0, 0.13),
    "MKT": ("Total Market Fund", "Index", 0.085, 1.00, 0.0, 0.01),
}
SECTORS = sorted({v[1] for v in UNIVERSE.values()})
MARKET_VOL, SECTOR_VOL = 0.16, 0.10


@dataclass
class Prices:
    tickers: list[str]
    dates: np.ndarray          # numpy datetime64[D], business days
    close: np.ndarray          # shape (days, tickers)
    volume: np.ndarray         # shape (days, tickers)
    source: str = "synthetic"

    def returns(self) -> np.ndarray:
        """Simple daily returns, shape (days-1, tickers)."""
        return self.close[1:] / self.close[:-1] - 1.0

    def col(self, ticker: str) -> np.ndarray:
        return self.close[:, self.tickers.index(ticker)]

    def subset(self, tickers: list[str]) -> "Prices":
        idx = [self.tickers.index(t) for t in tickers]
        return Prices(list(tickers), self.dates, self.close[:, idx], self.volume[:, idx], self.source)

    def window(self, start: int, end: int) -> "Prices":
        return Prices(self.tickers, self.dates[start:end], self.close[start:end],
                      self.volume[start:end], self.source)


def _business_days(n: int, end: str = "2026-12-18") -> np.ndarray:
    return np.busday_offset(np.datetime64(end), np.arange(-(n - 1), 1), roll="backward")


def synthetic_prices(days: int = 756, seed: int = 9, tickers: list[str] | None = None) -> Prices:
    """Three years of made-up daily closes with realistic correlation structure.

    return_i = drift_i + beta_i * market + sector_beta_i * sector + own noise
    A few regime shifts (a drawdown and a recovery) are added to the market
    factor so drawdown and rebalancing examples have something to show.
    """
    rng = np.random.default_rng(seed)
    names = tickers or list(UNIVERSE)
    dt = 1.0 / TRADING_DAYS
    mkt = rng.normal(0.0, MARKET_VOL * np.sqrt(dt), days)
    a, b = int(days * 0.45), int(days * 0.55)          # a rough patch, then calm
    mkt[a:b] += -0.0022
    mkt[b:b + (b - a)] += 0.0022
    svol = {"Bonds": 0.035, "Commodities": 0.12}
    sec = {s: rng.normal(0.0, svol.get(s, SECTOR_VOL) * np.sqrt(dt), days) for s in SECTORS}
    close = np.zeros((days, len(names)))
    volume = np.zeros((days, len(names)))
    for j, t in enumerate(names):
        _, sector, mu, beta, sbeta, ivol = UNIVERSE[t]
        eps = rng.normal(0.0, ivol * np.sqrt(dt), days)
        # mu is the stock's total expected return, so only its alpha is added on top of the market
        alpha = mu - beta * 0.085 if sector != "Index" else 0.0
        r = (0.085 * beta + alpha) * dt + beta * mkt + sbeta * sec[sector] + eps
        start = float(rng.uniform(20, 240))
        close[:, j] = start * np.cumprod(1.0 + r)
        base = float(rng.uniform(1.5e6, 2.0e7))
        volume[:, j] = base * np.exp(rng.normal(0, 0.25, days)) * (1 + 6 * np.abs(r))
    return Prices(names, _business_days(days), np.round(close, 2), np.round(volume), "synthetic")


def stooq_prices(tickers: list[str], days: int = 756) -> Prices:
    """Real daily closes from stooq.com (free CSV; check their terms before heavy use)."""
    import httpx
    cols, vols, dates = [], [], None
    for t in tickers:
        r = httpx.get(f"https://stooq.com/q/d/l/?s={t.lower()}.us&i=d", timeout=30)
        r.raise_for_status()
        rows = np.genfromtxt(io.StringIO(r.text), delimiter=",", names=True, dtype=None, encoding="utf-8")
        rows = rows[-days:]
        d = rows["Date"].astype("datetime64[D]")
        dates = d if dates is None else np.intersect1d(dates, d)
        cols.append(dict(zip(d, rows["Close"])))
        vols.append(dict(zip(d, rows["Volume"])))
    close = np.array([[c[d] for c in cols] for d in dates], dtype=float)
    volume = np.array([[v[d] for v in vols] for d in dates], dtype=float)
    return Prices(list(tickers), dates, close, volume, "stooq")


def get_prices(tickers: list[str] | None = None, days: int = 756) -> Prices:
    if os.environ.get("MARKET_DATA", "synthetic").lower() == "stooq" and tickers:
        return stooq_prices(tickers, days)
    return synthetic_prices(days, tickers=tickers)


def sector_of(ticker: str) -> str:
    return UNIVERSE[ticker][1] if ticker in UNIVERSE else "Unknown"


def describe(p: Prices) -> str:
    r = p.returns()
    ann_ret = (p.close[-1] / p.close[0]) ** (TRADING_DAYS / (len(p.close) - 1)) - 1
    ann_vol = r.std(axis=0, ddof=1) * np.sqrt(TRADING_DAYS)
    lines = [f"{'ticker':6} {'sector':12} {'ann.ret':>8} {'ann.vol':>8}"]
    for j, t in enumerate(p.tickers):
        lines.append(f"{t:6} {sector_of(t):12} {ann_ret[j]:8.1%} {ann_vol[j]:8.1%}")
    return "\n".join(lines)


if __name__ == "__main__":
    px = get_prices()
    print(px.source, px.close.shape, str(px.dates[0]), "->", str(px.dates[-1]))
    print(describe(px))
    c = np.corrcoef(px.returns().T)
    i, j = px.tickers.index("ALFA"), px.tickers.index("BYTE")
    k = px.tickers.index("BOND")
    print(f"corr(ALFA,BYTE)={c[i, j]:.2f}  corr(ALFA,BOND)={c[i, k]:.2f}")
