---
name: investment-policy-intake
description: Collects and validates the answers needed for an investment policy statement (objective, horizon, risk tolerance, drawdown limit, cash need, position limit, restricted holdings, rebalance frequency) and reports what is missing or contradictory before any portfolio work starts. Use whenever a user describes their goals, constraints or risk appetite for a portfolio, asks to set up or update an IPS or a client profile, or another agent needs investor constraints, even if the user never says "policy statement".
license: MIT
compatibility: Needs Python 3.10+. Standard library only.
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: finance-agents
  risk: read-only
---

# Investment policy intake

Every later step (optimiser, risk check, compliance check) reads the policy
statement and trusts it. A gap that is filled with a plausible guess here turns
into a portfolio built for a client who does not exist. So the rule of this
skill is simple: the client supplies every answer, and the script, not the
model, decides whether the set is complete.

## Quick start

```bash
python scripts/validate_ips.py answers.json
```

## Steps

1. Read what the user already said and write the answers you can quote from
   them into `answers.json`. Leave out anything they did not state. Field names
   and units are in `references/ips_fields.md`.
2. Run the script.
3. If it prints `INCOMPLETE`, ask the questions under "Ask the client" in one
   message, word for word. They are written to be answerable without jargon.
4. If it lists conflicts, show each conflict to the user and ask which answer
   wins. Do not pick one yourself: a client who says "high risk" and "no more
   than 5% down" means one of them more than the other, and only they know which.
5. Update `answers.json` and run again. Repeat until it prints `COMPLETE`, then
   hand over the JSON block it prints, unchanged.

## What counts as an answer

"I'm fairly cautious" is an answer for `risk_tolerance` (low). "I don't want to
lose much" is not an answer for `max_drawdown_pct`: it has no number, so ask.
When you map words to a choice, tell the user the mapping so they can correct it.

## Example

Input the user gave: "Retiring in 12 years, want growth, can stomach a 25% drop."

`answers.json`:

```json
{"objective": "growth", "horizon_years": 12, "max_drawdown_pct": 25}
```

Script output starts with `IPS INTAKE CHECK: INCOMPLETE` and lists five
questions. Ask those five; do not ask again for the three you have.
