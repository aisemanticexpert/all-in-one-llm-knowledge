# The five rules

All rules use daily closes only. `c[-1]` is the last close, `c[-2]` the one before.
The code is `common/scanner.py` in the handbook repository; this file explains it.

| Rule | Exact condition | Sessions needed |
|---|---|---|
| breakout_20d | `c[-1]` is above the highest of the 20 closes before it | 21 |
| bull_flag | close 6 sessions ago is more than 10% above the close 16 sessions ago, and the last 5 closes sit inside a 5% range | 16 |
| reclaim_ma20 | `c[-2]` was under the average of the 20 closes before today, and `c[-1]` is above the average of the last 20 closes | 21 |
| oversold | RSI 14 (Wilder smoothing) on the last close is under 30 | 15 |
| oversold_bounce | RSI 14 was under 30 on `c[-2]` and `c[-1]` is higher than `c[-2]` | 16 |

The script refuses fewer than 22 sessions so that every rule has enough history.

## Filters on the built-in market

A chart is scanned only if the last close is at least 5.00 and the last volume
is at least 1,000,000. Thin, cheap charts produce matches nobody can act on.
A CSV scan has no volume column, so no filter is applied there.

## Why a chart did not match

Compute the one number the rule compares and show it. Example: "BANK closed at
61.20; the highest of the previous 20 closes was 62.05, so breakout_20d did not
match." Never say a chart "almost" matched: the rules have no partial credit.

## Changing a threshold

Thresholds are part of the rule's name (20 days, RSI 30). If the user wants a
different threshold, say that it is a different rule, and that results will not
be comparable with earlier scans. Do not edit the script for one request.
