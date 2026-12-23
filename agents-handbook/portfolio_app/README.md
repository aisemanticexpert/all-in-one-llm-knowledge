# Portfolio app

A portfolio construction team of nine agents, built on `common/agent.py`. It takes one
sentence from an investor and ends with a proposed portfolio, a risk report, a rule check, a
peer review, a client report and a paper order list that waits for a person.

Education only. Not investment advice. The default market is synthetic (made-up tickers,
seeded random prices), so the numbers show how the pipeline works and nothing about real markets.

## Run it

```bash
cd agents-handbook
python3 -m portfolio_app.app "I am 35, want growth, can take medium risk, no energy stocks, at most 10% in one stock"
python3 -m portfolio_app.app --ask "I want income, low risk"       # answer the intake questions yourself
python3 -m portfolio_app.app --out runs/a --value 250000 "..."     # another folder, another portfolio size
python3 -m pytest tests/test_portfolio_app.py -q                    # 20 tests
python3 -m chapters.ch50_portfolio_app_demo                         # two investors side by side
python3 -m chapters.ch51_backtest_rebalance                         # walk-forward backtest of the strategy
```

Each run prints every agent's step and writes four files into the output folder
(default `./outputs`, which ignores itself in Git):

| File | What it holds |
|---|---|
| `report.md` | the client report: policy, rationale, weights, risk, rule checks, peer review, paper orders |
| `audit.jsonl` | one line per agent action: who, what, inputs hash, outputs, model, prompt version, previous-line hash |
| `paper_orders.json` | whole-share BUY list at the last close. Paper only |
| `approval.json` | `status: AWAITING_HUMAN_APPROVAL`, `approved_by: null`. A person fills it in |

`audit.jsonl` is append-only. A second run into the same folder adds lines and continues the hash
chain; `portfolio_app.audit.verify(path)` reports the first line that was edited or removed.

## The team

| Agent | Job | Tools | Writes to the workspace |
|---|---|---|---|
| intake | request to IPS; asks when a required field is missing | `save_ips` | `IPS` |
| scanner | charts that match one of five rules: a watchlist and a small tilt, never a buy list | `scan_charts` | watchlist |
| research | per-asset return, volatility, beta, drawdown | `asset_stats` | research notes |
| optimiser | picks the method from the IPS and runs it | `optimise` | `Proposal` |
| risk | volatility, drawdown, VaR/CVaR, concentration, risk shares, two stress tests | `risk_metrics` | `RiskReport` |
| compliance | 10 rules from the IPS and the house limits: PASS or FAIL with reasons | `check_compliance` | `ComplianceResult` |
| reviewer (coworker) | a peer that challenges the proposal; cannot block it | `stability_check`, `compare_alternative`, `save_review` | `Review` |
| reporter | plain-language rationale; the tables are rendered by code | `report_facts` | report |
| coordinator | runs the order of work, loops on FAIL, stops at the approval gate | (code, calls the agents) | history, status |

Method rule (`tools.choose_method`): preservation or risk 1 uses minimum variance, income uses risk
parity, balanced uses HRP, growth at risk 2 uses maximum Sharpe with caps, growth at risk 3 to 5
uses target volatility.

## Design rules the code keeps

1. Maths in code. Every number comes from `tools.py`, which calls `common/portfolio.py`,
   `common/market.py` and `common/scanner.py`. Models choose and explain.
2. Numbers do not travel through the model. Tools read and write a shared `Workspace`; the model
   sees short summaries. The coordinator reads verdicts from typed records, never from prose.
3. Least privilege. Each agent gets only the tools its job needs (one tool for most of them).
4. No order tool exists. The last step drafts a paper list and stops. There is nothing to approve
   by accident, because nothing in the package can reach a broker.
5. Compliance is code. A model that writes "PASS" over a failed check changes nothing.
6. Bounded retries. On a volatility or stress failure the coordinator sends the optimiser back with
   one named change, at most three rounds. Any other failure goes to a human with no order list.

## Offline and online

Offline (default): a `ScriptedLLM` plays each agent. Its script is produced by rules in the
agent's file (`parse_request` is regex, `choose_method` is a table), and the tools run for real.
The run is free and gives the same numbers every time.

Online: set `LLM_PROVIDER` and `LLM_MODEL` (see `common/llm.py`). The same prompts and tools go to
the real model for intake and narration. Two guards stay on: if a model finishes without producing
its record, the scripted policy runs and the audit line says `scripted fallback`; if the reporter's
rationale contains a number that is not in the facts, the scripted rationale replaces it.
The online path was exercised here with stand-in models only (see the tests), not against a
provider API.

## Files

```
models.py        IPS, Proposal, RiskReport, ComplianceResult, Review, PaperOrder, AuditEvent, HOUSE limits
tools.py         Workspace, the plain maths functions, and the @tool wrappers
audit.py         AuditLog (append-only JSONL with a hash chain), verify()
agents/          one file per agent: PROMPT, PROMPT_VERSION, TOOLS, run(); _runtime.py runs any of them
app.py           command line: run the pipeline, print the tables, write the files
```

## Things to try

- Change `HOUSE["vol_budget"]` in `models.py` and see which round passes.
- Ask for something impossible ("at most 2% in one stock"): intake refuses and says why.
- Edit one line of `audit.jsonl` and run `verify`.
- Real data: the app calls `get_prices()` with no ticker list, which is always the synthetic
  market. To try real closes on your own machine, build a `Prices` object yourself, put it in
  `Workspace(prices=...)` and add the tickers and sectors to `common/market.UNIVERSE`.
