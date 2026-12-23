## Goal
Report whether BANK and ALFA breached the 25% position limit at any month end in 2026.

## Context
The client's policy caps any single holding at 25% of portfolio value. Month-end weights are in weights_2026.csv.

## Constraints
- Use the weights file only, because it is the record the auditor will use.
- Report breaches; do not propose trades.

## Tools
read_file, run_python. No web search.

## Output contract
A Markdown table with columns ticker, month, weight_pct, over_limit. Then one line with the breach count.

## Done when
- all 12 months are in the table for both tickers
- every weight is copied from the file to one decimal place

## Budget
At most 8 steps.
