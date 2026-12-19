---
name: insurance-claim-triage
description: Triage a first notice of loss (FNOL) into severity, line of business and next queue. Use when the user pastes an FNOL, describes a new loss or accident, or asks how to route or prioritise a new claim.
license: MIT
metadata:
  version: "1.0"
  owner: claims-ops
---
# Insurance claim triage

Follow these steps in order. Do not skip step 2.

1. Extract from the loss description: loss date, cause of loss, location,
   injuries (yes/no), estimated amount in dollars, line of business if stated.
2. Run the severity script. Never guess the score yourself:
   `python scripts/score_severity.py '<extracted JSON>'`
3. If the line of business is unclear, read `references/LOB_RULES.md`.
4. Reply with: severity (LOW / MEDIUM / HIGH), line of business, the queue,
   and up to 3 questions for any field that is missing.

Rules
- Injuries always mean at least MEDIUM.
- Never promise coverage. Coverage is decided by an adjuster.
