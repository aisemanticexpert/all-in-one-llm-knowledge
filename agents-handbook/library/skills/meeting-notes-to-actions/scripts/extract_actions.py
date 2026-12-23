#!/usr/bin/env python3
"""Pull action items and decisions out of raw meeting notes.

    python scripts/extract_actions.py notes.md

An action item needs an owner, a verb and a due date. The script finds lines
that look like commitments, keeps the owner and date exactly as written, and
lists separately every commitment that has no owner or no date, because those
are the ones that never get done.
Exit code 0 = table printed, 2 = the file could not be read.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# "Priya to send the deck by Friday", "ACTION: Omar will fix the build by 14 Jan"
OWNED = re.compile(
    r"^(?:action\s*:?\s*)?(?P<owner>[A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)\s+(?:to|will)\s+(?P<what>.+)$",
    re.I)
DUE = re.compile(r"\s+(?:by|before|due|on)\s+(?P<due>[^.;]+?)[.;]?$", re.I)
# Commitments nobody owns: "we should...", "someone needs to...", "need to ..."
UNOWNED = re.compile(r"^(?:action\s*:?\s*)?(we|someone|somebody|team|everyone)\b.*\b(should|need|needs|must|have to|will)\b|"
                     r"^(?:action\s*:?\s*)?(need to|needs to|todo)\b", re.I)
DECISION = re.compile(r"^(?:decision\s*:|decided\s*:?|agreed\s*:?)\s*(?P<what>.+)$", re.I)
NOT_PEOPLE = {"we", "someone", "somebody", "team", "everyone", "need", "needs", "action",
              "decision", "decided", "agreed", "plan", "goal", "next"}


def clean(line: str) -> str:
    return re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()


def extract(text: str):
    actions, loose, decisions = [], [], []
    for raw in text.splitlines():
        line = clean(raw)
        if not line or line.startswith("#"):
            continue
        d = DECISION.match(line)
        if d:
            decisions.append(d.group("what").rstrip("."))
            continue
        if UNOWNED.match(line):
            loose.append((line.rstrip("."), "no owner"))
            continue
        m = OWNED.match(line)
        if not m or m.group("owner").split()[0].lower() in NOT_PEOPLE:
            continue
        what, due = m.group("what").strip(), ""
        dm = DUE.search(what)
        if dm:
            due, what = dm.group("due").strip(), what[:dm.start()].strip()
        owner = m.group("owner").strip()
        actions.append((owner, what.rstrip("."), due))
        if not due:
            loose.append((f"{owner}: {what.rstrip('.')}", "no date"))
    return actions, loose, decisions


def main():
    if len(sys.argv) != 2:
        print("usage: python scripts/extract_actions.py notes.md", file=sys.stderr)
        sys.exit(2)
    try:
        text = Path(sys.argv[1]).read_text()
    except FileNotFoundError:
        print(f"extract_actions: no such file: {sys.argv[1]}", file=sys.stderr)
        sys.exit(2)
    actions, loose, decisions = extract(text)

    print("# Actions")
    print(f"{len(actions)} action(s), {len(decisions)} decision(s), {len(loose)} to chase.")
    print("\n| # | Owner | Action | Due |")
    print("|---|---|---|---|")
    for n, (owner, what, due) in enumerate(actions, start=1):
        print(f"| {n} | {owner} | {what} | {due or 'NO DATE'} |")
    print("\n## Decisions")
    for d in decisions or ["none recorded"]:
        print(f"- {d}")
    print("\n## Needs an owner or a date")
    for what, why in loose or [("nothing", "every action has an owner and a date")]:
        print(f"- {what} ({why})")
    print("\nOwners and dates are copied as written. Nothing here was inferred.")


if __name__ == "__main__":
    main()
