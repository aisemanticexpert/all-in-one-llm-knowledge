"""Data contracts for the portfolio app.

Every agent reads and writes these typed records, never free text. Pydantic
checks each field when a record is built, so a wrong value (risk tolerance 9,
a cap of 140%) stops at the door instead of reaching the optimiser.

Education only. Not investment advice.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from common.market import SECTORS, UNIVERSE

Objective = Literal["preservation", "income", "balanced", "growth"]
Method = Literal["min_variance", "risk_parity", "hrp", "max_sharpe", "target_vol"]

# House limits: the firm's own rules, the same for every client. The IPS can be
# stricter than these, never looser. Compliance reads them; no agent can edit them.
HOUSE = {
    "bond_floor": {1: 0.50, 2: 0.35, 3: 0.20, 4: 0.10, 5: 0.00},     # by risk tolerance
    "vol_budget": {1: 0.06, 2: 0.08, 3: 0.11, 4: 0.14, 5: 0.18},     # max ex-ante annual volatility
    "stress_limit": {1: -0.07, 2: -0.10, 3: -0.13, 4: -0.17, 5: -0.22},  # worst allowed loss, market -20%
    "fund_cap": 0.45,          # one diversified fund may not exceed this
    "min_holdings": 8,
    "max_rounds": 3,           # optimiser retries before a human is called
}


class RebalancePolicy(BaseModel):
    kind: Literal["calendar", "threshold"] = "calendar"
    every_days: int = Field(63, ge=5, le=252)        # trading days between checks (63 = a quarter)
    band: float | None = Field(None, gt=0, le=0.25)  # threshold: trade only if a weight drifted this far

    def describe(self) -> str:
        if self.kind == "threshold":
            return f"check every {self.every_days} trading days, trade only if a weight drifted over {self.band:.0%}"
        return f"every {self.every_days} trading days"


class IPS(BaseModel):
    """Investment policy statement: what the investor wants and what is not allowed."""
    objective: Objective
    risk_tolerance: int = Field(ge=1, le=5)          # 1 = very low ... 5 = very high
    horizon_years: int = Field(ge=1, le=60)
    age: int | None = Field(None, ge=18, le=100)
    max_weight: float = Field(0.10, gt=0, le=1)      # cap on any single holding in the risky sleeve
    sector_cap: float = Field(0.30, gt=0, le=1)
    excluded_sectors: list[str] = []
    excluded_tickers: list[str] = []
    min_bond_share: float = Field(0.20, ge=0, le=0.9)
    rebalance: RebalancePolicy = RebalancePolicy()
    assumed: list[str] = []                          # fields filled by a default, not by the investor

    @field_validator("excluded_sectors")
    @classmethod
    def _known_sectors(cls, v):
        bad = [s for s in v if s not in SECTORS]
        if bad:
            raise ValueError(f"unknown sector {bad}; choose from {SECTORS}")
        if "Bonds" in v:
            raise ValueError("bonds cannot be excluded: every profile carries a bond floor")
        return sorted(set(v))

    @field_validator("excluded_tickers")
    @classmethod
    def _known_tickers(cls, v):
        bad = [t for t in v if t not in UNIVERSE]
        if bad:
            raise ValueError(f"unknown ticker {bad}")
        return sorted(set(v))


class Proposal(BaseModel):
    method: Method
    round: int = 1
    bond_share: float
    weights: dict[str, float]                        # ticker -> weight, zeros left out
    expected_return: float                           # historical estimate, not a forecast
    volatility: float                                # ex-ante, from the shrunk covariance
    shrinkage: float
    vol_target: float | None = None                  # set only when a retry lowered the target
    tilt: dict[str, float] = {}                      # scanner tilt applied to expected returns (annual)
    notes: list[str] = []


class RiskReport(BaseModel):
    volatility: float
    realised_vol: float
    max_drawdown: float
    var95: float                                     # one-day historical, positive = loss
    cvar95: float
    beta: float
    hhi: float
    effective_n: float
    top5_weight: float
    holdings: int
    risk_share: dict[str, float]                     # ticker -> share of variance
    bond_weight: float
    bond_risk_share: float
    stress_market_shock: float                       # estimated loss if the market falls 20%
    stress_worst_quarter: float                      # worst 63-day stretch in the sample
    sector_weights: dict[str, float]


class RuleCheck(BaseModel):
    rule: str
    passed: bool
    detail: str
    code: str = ""                                   # machine-readable reason the coordinator can act on


class ComplianceResult(BaseModel):
    passed: bool
    round: int
    checks: list[RuleCheck]

    def failures(self) -> list[RuleCheck]:
        return [c for c in self.checks if not c.passed]


class Challenge(BaseModel):
    topic: str
    severity: Literal["note", "concern"]
    text: str


class Review(BaseModel):
    verdict: Literal["accept", "accept with notes", "challenge"]
    challenges: list[Challenge]


class PaperOrder(BaseModel):
    side: Literal["BUY", "SELL"]
    ticker: str
    quantity: int
    price: float
    value: float


class AuditEvent(BaseModel):
    seq: int
    ts: str
    run_id: str
    agent: str                                       # who
    action: str                                      # what
    inputs_hash: str                                 # sha256 of the canonical inputs
    outputs: dict                                    # compact result
    model: str                                       # which model answered ("scripted" offline)
    prompt_version: str
    prev_hash: str                                   # hash of the previous line: makes edits detectable
