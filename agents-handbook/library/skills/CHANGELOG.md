# Skill library changelog

One entry per skill version, newest first. The heading is `## <skill> <version>`
and must match `metadata.version` in that skill's SKILL.md; the library check
fails when they differ. Versions follow major.minor.patch:

- major: the output contract changed (a consumer may break)
- minor: new behaviour, old outputs still valid
- patch: wording or bug fix, same behaviour

## chart-scan-daily 1.1.0
- scan.py accepts a CSV of the user's own closes.
- New eval case: scans-user-csv.

## chart-scan-daily 1.0.0
- First version: five rules from common/scanner.py, wording check.

## portfolio-risk-report 1.0.0
- First version: volatility, VaR, CVaR, max drawdown, risk share, limit flags.

## investment-policy-intake 1.0.0
- First version: eight fields, range checks, four conflict rules.

## compliance-precheck 1.0.0
- First version: rules R1 to R6 with PASS, BLOCK and SKIP.

## research-brief-writer 1.0.0
- First version: five-section template and citation check.

## agent-brief-writer 1.0.0
- First version: seven-section brief and lint.

## code-review-checklist 1.0.0
- First version: diff measurement, five mechanical flags, checklist.

## meeting-notes-to-actions 1.0.0
- First version: owner, action and due extraction; unowned items listed.

## mentor-feedback-rubric 1.0.0
- First version: five criteria, weighted score, promotion gate.
