---
name: compliance-precheck
description: Checks a proposed portfolio or rebalance against the written limits in an investment policy (position limit, sector limit, restricted list, cash reserve, turnover) and prints PASS, BLOCK or SKIP per rule with the numbers behind it. Use before any proposed allocation, trade list or rebalance is shown to a client or sent for approval, and whenever the user asks "does this break the mandate", "is this within limits" or "can we hold this", even if they do not use the word compliance.
license: MIT
compatibility: Needs Python 3.10+. Standard library only.
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: finance-agents
  risk: read-only
---

# Compliance pre-check

A limit check is a comparison of two numbers, and it has to come out the same
way every time. That is a job for code. The model's job here is to get the
inputs right, run the check, and report the verdict without softening it.

This is a pre-check. It catches breaches of written limits early. It does not
replace the human compliance officer, who sees things a rule table cannot.

## Quick start

```bash
python scripts/precheck.py ips.json proposal.json
```

## Steps

1. Get the policy JSON (the investment-policy-intake skill produces it). If
   there is no policy, stop and say so: a check against invented limits is
   worse than no check.
2. Write the proposal as `proposal.json`: a `holdings` list with `ticker`,
   `sector` and `weight` (fractions summing to 1; cash is ticker `CASH`). Add
   `current` weights if you have them, so turnover can be checked.
3. Run the script and paste its table.
4. Report the verdict line exactly. If it says BLOCK, name the rule and the
   number, and stop. Do not suggest that the breach is small, and do not adjust
   the weights to make it pass unless the user asks for a compliant alternative.
5. If a rule says SKIP, tell the user which limit is missing from the policy.
   A skipped rule was not checked; it did not pass.

## Why BLOCK is never softened

A 25.4% position against a 25% limit is a breach. If the report says "slightly
over", the next reader hears "fine". The policy owner can change the limit; the
agent cannot round it.

## Output template

```
# Compliance pre-check
| Rule | Result | Detail |
|---|---|---|
| R2 position limit | BLOCK | over 25%: ALFA 30.0% |

VERDICT: BLOCK (1 rule(s): R2)
```

## When you need more

`references/rules.md` lists each rule, the policy field it reads and the edge
cases (tolerance on the weight sum, restricted sectors, how turnover is counted).
