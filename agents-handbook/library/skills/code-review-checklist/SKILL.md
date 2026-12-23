---
name: code-review-checklist
description: Reviews a code change in a fixed order - measure the diff, run mechanical checks (missing tests, hard-coded secrets, debug output, TODOs, broad exception handlers, oversized change), then review design and correctness against a checklist and write findings with severity. Use whenever the user asks to review a pull request, a diff, a patch or a commit, asks "is this safe to merge", or pastes changed code and wants feedback, even if they only say "take a look at this".
license: MIT
compatibility: Needs Python 3.10+. Standard library only. Works on unified diff text (git diff output).
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: engineering-agents
  risk: read-only
---

# Code review checklist

Reviews go wrong in two ways. The reviewer spends attention on things a script
can find (a stray print, a missing test) and has none left for the design, or
the reviewer reads top to bottom and never learns what the change is for. This
skill fixes the order: the script does the counting, you read the tests first,
and your judgement goes to what only a reader can assess.

## Quick start

```bash
python scripts/diff_stats.py change.diff
```

To make the diff: `git diff main...HEAD > change.diff`.

## Steps

1. Run the script on the diff and keep its output; it goes at the top of the review.
2. Read the changed tests first. They state what the author believes the
   change does. No tests is itself a finding.
3. Read the largest source file next, then the rest.
4. Walk the checklist in `references/checklist.md`. Skip a section only when it
   plainly does not apply, and say which sections you skipped.
5. Look at every flagged line. A flag is a place to look: confirm it or dismiss
   it with a reason. A flagged secret that turns out to be a test fixture is
   dismissed in one line, not ignored.
6. Write the findings using the template below.

## Writing a finding

Each finding has a severity, a location, what is wrong, and why it matters.
The why is what lets the author fix the class of problem and not only the line.

- **blocker**: wrong result, data loss, security hole, or a secret in the diff
- **should-fix**: works today but will cost later (no test, unclear name, duplicated logic)
- **nit**: style or taste; the author may ignore it

Do not pad a review with nits to look thorough. Three findings that matter are
a better review than twenty that do not.

## Output template

```
# Review: <change title>
<the Review prep block from the script>

## Findings
1. [blocker] path/to/file.py:42 - <what is wrong>. <why it matters>.
2. [should-fix] ...

## Not reviewed
<checklist sections skipped, files not read, and why>

## Verdict
approve / approve after blockers are fixed / needs rework
```
