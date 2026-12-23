#!/usr/bin/env python3
"""Lint a brief that a coordinator agent is about to send to a worker agent.

    python scripts/lint_brief.py brief.md

A worker starts with an empty context. It cannot see the coordinator's
conversation, so anything the brief leaves out, the worker has to guess.
The lint looks for the gaps that cause most failed delegations.
Exit code 0 = lint printed (read the last line), 2 = the file could not be read.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SECTIONS = ["Goal", "Context", "Constraints", "Tools", "Output contract", "Done when", "Budget"]
GOAL_MAX_SENTENCES = 2     # a goal that needs a paragraph is two tasks
# Phrases that point at a conversation the worker never saw.
DANGLING = ["as discussed", "as mentioned", "see above", "the above", "earlier in this chat",
            "like before", "same as last time", "you know"]
# Words that leave the amount or the standard to the worker's imagination.
VAGUE = ["etc", "and so on", "as needed", "as appropriate", "if possible", "some", "a few",
         "relevant", "good", "quickly", "stuff", "things"]


def split_sections(text: str) -> dict[str, str]:
    out, current = {}, None
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*\S)\s*$", line)
        if m:
            current = m.group(1)
            out[current] = ""
        elif current is not None:
            out[current] += line + "\n"
    return out


def lint(text: str) -> list[str]:
    problems = []
    sections = split_sections(text)
    for s in SECTIONS:
        if s not in sections:
            problems.append(f'missing section "## {s}"')
        elif not sections[s].strip():
            problems.append(f'section "## {s}" is empty')

    goal = sections.get("Goal", "").strip()
    if goal and len(re.findall(r"[.!?](?:\s|$)", goal)) > GOAL_MAX_SENTENCES:
        problems.append(f"goal runs past {GOAL_MAX_SENTENCES} sentences; split the task or move detail to Context")

    low = text.lower()
    for phrase in DANGLING:
        if phrase in low:
            problems.append(f'"{phrase}" points at context the worker cannot see; write the fact itself')
    for name in ("Goal", "Constraints", "Output contract", "Done when"):
        body = sections.get(name, "").lower()
        for word in VAGUE:
            if re.search(rf"\b{re.escape(word)}\b", body):
                problems.append(f'vague word "{word}" in {name}; give the number or the rule')

    if sections.get("Budget", "").strip() and not re.search(r"\d", sections["Budget"]):
        problems.append("budget has no number; give a step, token or time limit")
    contract = sections.get("Output contract", "")
    if contract.strip() and not re.search(r"json|table|markdown|field|section|bullet|\|", contract, re.I):
        problems.append("output contract names no format; say JSON fields, a table, or headed sections")
    if sections.get("Done when", "").strip() and not re.search(r"^\s*[-*\d]", sections["Done when"], re.M):
        problems.append("done-when should be a checklist the worker can tick, one item per line")
    return problems


def main():
    if len(sys.argv) != 2:
        print("usage: python scripts/lint_brief.py brief.md", file=sys.stderr)
        sys.exit(2)
    try:
        text = Path(sys.argv[1]).read_text()
    except FileNotFoundError:
        print(f"lint_brief: no such file: {sys.argv[1]}", file=sys.stderr)
        sys.exit(2)
    problems = lint(text)
    print(f"BRIEF LINT: {len(problems)} problem(s)")
    for p in problems:
        print(f"- {p}")
    print("READY TO SEND" if not problems else "NOT READY: fix the lines above and lint again")


if __name__ == "__main__":
    main()
