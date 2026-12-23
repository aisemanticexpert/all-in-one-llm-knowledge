# Skill library

Nine Agent Skills in the open format (agentskills.io): one folder per skill, a
`SKILL.md` with YAML front matter, and optional `scripts/`, `references/`,
`assets/` and `evals/`. Chapters 31 to 33 of the handbook build, test and
govern this folder.

| Skill | What it does | Script |
|---|---|---|
| portfolio-risk-report | volatility, VaR, CVaR, drawdown, risk share, limit flags for a set of weights | `scripts/risk_report.py` |
| chart-scan-daily | lists charts that matched one of five rules; never a buy or sell call | `scripts/scan.py`, `scripts/check_wording.py` |
| investment-policy-intake | validates the answers for an investment policy statement; asks for what is missing | `scripts/validate_ips.py` |
| compliance-precheck | PASS / BLOCK / SKIP per written limit for a proposed portfolio | `scripts/precheck.py` |
| research-brief-writer | five-section brief with a citation on every evidence line | `scripts/check_brief.py` |
| agent-brief-writer | the brief a coordinator sends a worker, with a lint for missing context | `scripts/lint_brief.py` |
| code-review-checklist | measures a diff, flags mechanical problems, then a review checklist | `scripts/diff_stats.py` |
| meeting-notes-to-actions | owner / action / due table, decisions, and items nobody owns | `scripts/extract_actions.py` |
| mentor-feedback-rubric | weighted rubric score, promotion gate, one thing to change first | `scripts/score.py` |

The finance skills are teaching examples on a synthetic market. Education, not
investment advice.

## Layout

```
library/
  skills/
    README.md  CHANGELOG.md
    index.json                  generated: python3 -m chapters.ch33_skill_library
    <skill-name>/
      SKILL.md                  name + description (always loaded), then the body (loaded on trigger)
      scripts/                  run, not read: deterministic steps
      references/  assets/      read or copied only when the body points at them
      evals/<case-name>/        prompt.md, case.yaml, graders/NN-*.md, files/, place-files.sh
  skills-workspace/
    <skill-name>/trigger-eval.json    should / should-not trigger queries
```

`evals/` uses the case-folder format that `claude plugin eval` reads, so the
same cases run in the offline harness here and, with Claude Code, against a
real model. Eval folders are left out when a skill is packaged.

## Commands

Run from the repository root (Python 3.10+; the two market skills need numpy
and the `common/` package, which is found automatically inside this repository).

```bash
python3 -m chapters.ch33_skill_library           # validate, review, scan, rebuild index.json
python3 -m chapters.ch33_skill_library --check   # CI: fail if anything is wrong or the index is stale
python3 -m chapters.ch32_skill_evals             # run every eval case with and without the skill
python3 -m chapters.ch31_write_a_skill --out library/skills-drafts   # scaffold a new skill

pip install skills-ref                           # the official validator
agentskills validate library/skills/chart-scan-daily
python3 library/skills/chart-scan-daily/scripts/scan.py
```

The spec page writes the validator command as `skills-ref validate`; the PyPI
package `skills-ref` 0.1.1 installs it under the name `agentskills`.

## Adding or changing a skill

1. Do the task by hand once. Note what you had to explain; that is the body.
2. Scaffold a folder, then write the description (what it does and when to use
   it) before anything else.
3. Put arithmetic, parsing and fixed checks in `scripts/`. Put long tables in
   `references/` and point at them from the body.
4. Add two or three eval cases under `evals/`, with realistic prompts.
5. Run the eval harness. Read the outputs, not only the pass rate.
6. Bump `metadata.version`, add a `## <skill> <version>` entry to CHANGELOG.md,
   run the library check, and open a pull request. A second person reads every
   script before it merges.

## Grader wording

Each file in `graders/` is one sentence about the result. Sentences that quote
the text they look for (`contains the text "..."`, `does not contain the word
"..."`) are graded by the offline harness. Any other sentence is left for a
judge model or a human reviewer and is reported as such.
