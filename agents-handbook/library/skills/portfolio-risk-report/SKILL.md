---
name: portfolio-risk-report
description: Produces a one-page risk report for a set of portfolio weights - annual volatility, 1-day VaR and CVaR, max drawdown, each holding's share of the risk, sector weights and limit breaches. Use whenever the user gives holdings or weights and asks how risky the portfolio is, where the risk comes from, whether it is too concentrated, or wants a risk section for a client report, even if they only say "check my portfolio".
license: MIT
compatibility: Needs Python 3.10+ with numpy and the agents-handbook common/ package on the path. Runs offline on the handbook's synthetic market.
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: finance-agents
  risk: read-only
---

# Portfolio risk report

Risk numbers are arithmetic on a returns matrix. A language model that does
that arithmetic in its head produces numbers that look right and are not, so
this skill moves every calculation into a script and leaves the model the part
it is good at: explaining what the numbers mean for this reader.

## Quick start

```bash
python scripts/risk_report.py holdings.json
```

`holdings.json` holds the weights and, optionally, the limits to test against:

```json
{"weights": {"ALFA": 0.30, "BANK": 0.20, "BOND": 0.40, "CASH": 0.10},
 "limits": {"max_position": 0.25, "max_sector": 0.40, "max_vol": 0.12}}
```

## Steps

1. Write the user's holdings to `holdings.json`. Weights are fractions that sum
   to 1. If the user gave amounts, divide by the total; if cash is left over,
   add it as `CASH`.
2. Run the script. If it exits with an error, read the message: it says what is
   wrong and how to fix it (for example which tickers are known). Fix the input
   and run again. Do not estimate a number the script could not compute.
3. Paste the report as printed. Do not round further or recompute anything.
4. Add at most three sentences under the report that explain the largest flag
   in plain words. If there are no flags, say so in one sentence.

## Reading the report

The column that surprises people is Risk share. A holding with 30% of the
weight can carry 60% of the risk, because risk depends on volatility and on how
the holding moves with the rest. Point this out when the largest risk share is
far from the largest weight; it is the most useful line in the report.

VaR and CVaR here are historical, from past daily returns. They describe what
happened in the sample. They are not a ceiling on future losses, and the report
says so in its last line. Keep that line.

## Output template

```
# Portfolio risk report
As of <date>, <source> prices, <n> daily returns.

## Summary
- Annual volatility: 11.8%
- 1-day VaR 95%: 1.15% (historical)
- 1-day CVaR 95%: 1.52%
- Max drawdown: -13.4%

## Holdings
| Ticker | Sector | Weight | Risk share |

## Sector weights
## Flags
```

## When you need more

Read `references/metrics.md` when the user asks how a number is defined or why
two risk numbers disagree.
