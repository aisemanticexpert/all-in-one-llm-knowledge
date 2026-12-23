# Brief examples

## A weak brief and why it fails

```
Look into BANK and ALFA as discussed and summarise anything relevant.
Keep it short and use the usual format.
```

- "as discussed": the worker was not in the discussion.
- "anything relevant": relevant to what decision?
- "short", "usual format": no length, no format.
- No stop condition and no budget.

## The rewrite

```
## Goal
Report whether BANK and ALFA breached the 25% position limit at any month end in 2026.

## Context
The client's policy caps any single holding at 25% of portfolio value. A reviewer
believes ALFA went over the cap in the summer. Month-end weights are in weights_2026.csv.

## Constraints
- Use the weights file only. Do not estimate weights from prices, because the
  file is the record the auditor will use.
- Report breaches; do not propose trades.

## Tools
read_file, run_python. No web search.

## Output contract
A Markdown table with columns: ticker, month, weight_pct, over_limit (yes/no).
One row per ticker per month. Then one line: "Breaches: <count>".

## Done when
- all 12 months are in the table for both tickers
- every weight is copied from the file to one decimal place
- the breach count matches the number of "yes" rows

## Budget
At most 8 steps. Stop and report what you have at step 8.
```

## Worker types

**Researcher.** Context says what is already known so it is not looked up again.
Output contract asks for claims with sources. Done-when includes "what was not found".

**Checker.** Constraints say it must not fix what it finds, only report. Output
contract is pass or fail per item with evidence. Budget is small.

**Writer.** Context names the reader and what they will do with the text. Output
contract gives length and headings. Done-when includes a fact check against the
source material.
