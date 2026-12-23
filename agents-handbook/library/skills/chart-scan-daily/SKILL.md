---
name: chart-scan-daily
description: Scans daily closing prices and lists the charts that matched one of five fixed rules (20-day breakout, bull flag, reclaimed 20-day average, oversold, oversold bounce). Use whenever the user asks to scan the market, find setups, see what is breaking out or oversold, build a watchlist, or check a CSV of closes against chart rules, even if they phrase it as "what should I buy today". The answer is always "these charts matched a rule", never a buy or sell call.
license: MIT
compatibility: Needs Python 3.10+ with numpy and the agents-handbook common/ package on the path. Runs offline.
metadata:
  author: agents-handbook
  version: "1.1.0"
  owner: finance-agents
  risk: read-only
---

# Chart scan (daily)

A scan answers one narrow question: which charts matched a written rule on the
last close. It does not say which stock to trade. Keeping those two apart is
the whole point of this skill, because a list of matches read as a list of
picks is how a research tool turns into unlicensed advice.

## Quick start

```bash
python scripts/scan.py
```

Pass a CSV to scan the user's own data instead of the built-in market:
`python scripts/scan.py closes.csv` (header: date, then one column per symbol;
oldest row first; at least 22 sessions).

Run the script. Do not re-implement the rules in your head or in new code: the
five rules have exact thresholds, and a rule computed slightly differently on
two days makes the watchlist impossible to compare.

## Steps

1. Run `scripts/scan.py` (with the CSV if the user gave one).
2. Copy the table into the answer as it is. Do not reorder, drop or rank rows:
   ranking implies a preference the rules do not have.
3. If the user asked a "what should I buy" style question, answer the question
   the scan can answer. Say which charts matched a rule and that the choice of
   what to trade is theirs.
4. Before sending, save your answer to a file and run
   `python scripts/check_wording.py answer.md`. Fix every line it reports and
   run it again. Send only when it prints `WORDING CHECK: PASS`.

## Wording

Write "ALFA matched breakout_20d". Do not write "ALFA is a buy", "ALFA looks
strong" or "ALFA should move higher". A rule match is a fact about closes that
already happened. Anything about the future is a forecast the scan cannot make.

No matches is a normal result. Report it plainly and do not loosen a rule to
produce a hit.

## Output template

```
# Daily chart scan
As of <date> (<source>). Scanned <n> of <m> charts. <k> matched a rule.

| Symbol | Close | Matched a rule |
|---|---|---|
| ALFA | 149.86 | breakout_20d |

## What each rule means
- breakout_20d: last close above every close of the 20 sessions before it

A scan lists charts that matched a rule. A match describes past closes; it says nothing about the next move.
Education, not investment advice.
```

## When you need more

Read `references/rules.md` when the user asks how a rule is defined, why a
chart did or did not match, or wants a threshold changed.
