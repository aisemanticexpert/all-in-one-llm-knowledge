"""Tests for the portfolio app. Run:  python3 -m pytest tests/test_portfolio_app.py -q

They check properties that must hold for ANY investor profile, not one set of
numbers: weights sum to 1, caps and exclusions hold, compliance catches a
violation, the audit file exists and its hash chain is intact.
"""
from __future__ import annotations

import json

import pytest

from common.agent import ScriptedLLM, Tool
from common.market import sector_of
from portfolio_app import tools as T
from portfolio_app.agents import coordinator, intake, reporter
from portfolio_app.app import run_pipeline
from portfolio_app.audit import verify
from portfolio_app.models import HOUSE, IPS

GROWTH = "I am 35, want growth, can take medium risk, no energy stocks, at most 10% in one stock"
RETIREE = ("I am 62 and retire in 4 years. I want income with low risk, no single stock above 5%, "
           "avoid AUTO and GENE, at most 20% in one sector, rebalance when drift exceeds 5%")
EPS = 1e-6


@pytest.fixture(scope="module")
def growth(tmp_path_factory):
    out = tmp_path_factory.mktemp("growth")
    ws, summary = run_pipeline(GROWTH, out, quiet=True)
    return ws, summary, out


def test_weights_sum_to_one_and_are_long_only(growth):
    ws, _, _ = growth
    w = ws.proposal.weights
    assert abs(sum(w.values()) - 1.0) < EPS
    assert min(w.values()) > 0


def test_caps_respected(growth):
    ws, _, _ = growth
    stocks = {t: x for t, x in ws.proposal.weights.items() if sector_of(t) != "Bonds"}
    assert max(stocks.values()) <= ws.ips.max_weight + EPS
    assert max(ws.risk.sector_weights[s] for s in ws.risk.sector_weights if s != "Bonds") <= ws.ips.sector_cap + EPS
    assert ws.risk.bond_weight >= ws.ips.min_bond_share - EPS


def test_excluded_sector_has_zero_weight(growth):
    ws, _, _ = growth
    assert ws.ips.excluded_sectors == ["Energy"]
    assert all(sector_of(t) != "Energy" for t in ws.proposal.weights)
    assert "MKT" not in ws.proposal.weights            # the benchmark is never a holding


@pytest.mark.parametrize("method", T.METHODS)
def test_every_method_respects_the_ips(method):
    ws = T.new_workspace()
    ws.ips = IPS(objective="growth", risk_tolerance=3, horizon_years=20, max_weight=0.08, sector_cap=0.2,
                 excluded_sectors=["Technology"], excluded_tickers=["GOLD"], min_bond_share=0.25)
    tickers, r, _ = T._universe_returns(ws)
    w = dict(zip(tickers, T.build_weights(r, tickers, ws.ips, method, 0.25)))
    assert abs(sum(w.values()) - 1) < EPS and min(w.values()) >= 0
    assert max(x for t, x in w.items() if sector_of(t) != "Bonds") <= 0.08 + EPS
    by_sector: dict[str, float] = {}
    for t, x in w.items():
        by_sector[sector_of(t)] = by_sector.get(sector_of(t), 0) + x
    assert max(x for s, x in by_sector.items() if s != "Bonds") <= 0.2 + EPS
    assert "Technology" not in by_sector and "GOLD" not in w
    assert abs(by_sector["Bonds"] - 0.25) < EPS


def test_compliance_fails_when_a_cap_is_violated(growth):
    ws, _, _ = growth
    w = dict(ws.proposal.weights)
    big, small = max(w, key=lambda t: w[t] if sector_of(t) != "Bonds" else 0), min(w, key=w.get)
    w[big] += w[small] - 0.001                           # push one holding over the 10% cap
    w[small] = 0.001
    result = T.check_rules(ws.ips, w, ws.risk)
    assert not result.passed
    assert "NAME_CAP" in {c.code for c in result.failures()}


def test_compliance_fails_on_an_excluded_holding(growth):
    ws, _, _ = growth
    w = dict(ws.proposal.weights)
    small = min(w, key=w.get)
    w["OILX"] = w.pop(small)                             # an Energy name sneaks in
    assert "EXCLUDED" in {c.code for c in T.check_rules(ws.ips, w, ws.risk).failures()}


def test_loop_back_and_approval_gate(growth):
    ws, summary, out = growth
    assert [h["verdict"] for h in ws.history] == ["FAIL", "PASS"]      # round 1 broke the volatility budget
    assert ws.risk.volatility <= HOUSE["vol_budget"][ws.ips.risk_tolerance]
    assert summary.status == "AWAITING_HUMAN_APPROVAL"
    approval = json.loads((out / "approval.json").read_text())
    assert approval["approved_by"] is None
    assert all(o.side == "BUY" and o.quantity > 0 for o in ws.orders)
    assert sum(o.value for o in ws.orders) <= ws.portfolio_value
    assert not any(t.writes for t in vars(T).values() if isinstance(t, Tool))   # no tool with side effects


def test_audit_file_written_and_chain_intact(growth):
    ws, _, out = growth
    path = out / "audit.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert {e["agent"] for e in events} >= {"intake", "scanner", "research", "optimiser", "risk", "compliance",
                                            "reviewer", "reporter", "coordinator"}
    assert all(len(e["inputs_hash"]) == 64 and e["prompt_version"] and e["model"] for e in events)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert verify(path)[0]
    lines = path.read_text().splitlines()
    lines[2] = lines[2].replace("scripted", "edited")    # tamper with one line
    bad = out / "tampered.jsonl"
    bad.write_text("\n".join(lines) + "\n")
    assert not verify(bad)[0]


def test_report_written_with_the_not_advice_line(growth):
    _, _, out = growth
    text = (out / "report.md").read_text()
    assert "not investment advice" in text and "AWAITING HUMAN APPROVAL" in text
    assert "| OILX |" not in text


def test_intake_asks_instead_of_guessing():
    T.new_workspace()
    run = intake.run("I want growth")
    ws = T.current()
    assert ws.ips is None and set(ws.intake["missing"]) == {"risk_tolerance", "horizon_years"}
    assert "how much risk" in run.note.lower()


def test_short_horizon_lowers_risk_and_retiree_profile_differs(tmp_path, growth):
    ws, summary = run_pipeline(RETIREE, tmp_path, quiet=True)
    assert ws.ips.risk_tolerance == 2 and ws.ips.max_weight == 0.05 and ws.ips.rebalance.kind == "threshold"
    assert ws.proposal.method == "risk_parity" and summary.status == "AWAITING_HUMAN_APPROVAL"
    assert not {"AUTO", "GENE"} & set(ws.proposal.weights)
    assert ws.risk.volatility < growth[0].risk.volatility
    T.new_workspace()
    intake.run("I want growth for 3 years with high risk", {"accept_defaults": True})
    assert T.current().ips.risk_tolerance == 2           # willingness 4, ability 2: the lower one wins


def test_infeasible_caps_are_refused():
    T.new_workspace()
    run = intake.run("growth, medium risk, 20 years, at most 2% in one stock")
    assert T.current().ips is None and "infeasible" in run.note


def test_conflict_without_auto_fix_is_escalated(tmp_path, monkeypatch):
    monkeypatch.setitem(HOUSE, "min_holdings", 99)       # a house rule no portfolio here can meet
    ws, summary = run_pipeline(GROWTH, tmp_path, quiet=True)
    assert summary.status == "ESCALATED" and not ws.orders
    assert "ESCALATED TO A HUMAN" in (tmp_path / "report.md").read_text()


def test_model_that_skips_its_tool_falls_back_to_the_script(tmp_path):
    lazy = ScriptedLLM(["Looks fine to me, PASS."])     # a 'real' model that never calls a tool
    ws, summary = run_pipeline(GROWTH, tmp_path, quiet=True, llm=lazy)
    assert summary.status == "AWAITING_HUMAN_APPROVAL" and ws.compliance.passed
    modes = [json.loads(line)["model"] for line in (tmp_path / "audit.jsonl").read_text().splitlines()]
    assert any("scripted fallback" in m for m in modes)


def test_invented_number_in_the_rationale_is_rejected(growth):
    ws, _, _ = growth
    assert reporter.numbers_grounded(reporter.scripted_rationale(ws.facts), ws.facts)
    assert not reporter.numbers_grounded("Expect 31.5% a year with this mix.", ws.facts)


def test_plan_fix_only_handles_risk_limits(growth):
    ws, _, _ = growth
    assert coordinator.plan_fix(ws) is None              # nothing failed, nothing to fix
