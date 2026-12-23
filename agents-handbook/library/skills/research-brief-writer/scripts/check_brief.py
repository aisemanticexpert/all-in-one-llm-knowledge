#!/usr/bin/env python3
"""Check a research brief before it is sent.

    python scripts/check_brief.py brief.md

Checks the things a reader cannot easily check for themselves:
  - the five sections are present and in order
  - the short answer is short
  - every evidence bullet cites a numbered source, and that source is listed
  - no listed source goes unused
Exit code 0 = check printed (read the first line), 2 = the file could not be read.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

SECTIONS = ["Question", "Short answer", "Evidence", "What we do not know", "Sources"]
SHORT_ANSWER_MAX_WORDS = 80    # one paragraph a busy reader finishes; longer belongs in Evidence
MIN_EVIDENCE = 2               # a single bullet is an anecdote, not a brief


def split_sections(text: str) -> dict[str, list[str]]:
    out, current = {}, None
    for line in text.splitlines():
        m = re.match(r"^##\s+(.*\S)\s*$", line)
        if m:
            current = m.group(1)
            out[current] = []
        elif current is not None:
            out[current].append(line)
    return out


def check(text: str) -> list[str]:
    problems = []
    sections = split_sections(text)
    found = [s for s in sections if s in SECTIONS]
    for s in SECTIONS:
        if s not in sections:
            problems.append(f'missing section "## {s}"')
    if found != [s for s in SECTIONS if s in found]:
        problems.append("sections are out of order; use: " + ", ".join(SECTIONS))

    words = len(" ".join(sections.get("Short answer", [])).split())
    if words > SHORT_ANSWER_MAX_WORDS:
        problems.append(f"short answer has {words} words; keep it to {SHORT_ANSWER_MAX_WORDS}")
    if "Short answer" in sections and words == 0:
        problems.append("short answer is empty")

    listed = set()
    for line in sections.get("Sources", []):
        m = re.match(r"^\s*\[(\d+)\]\s+\S", line)
        if m:
            listed.add(m.group(1))
    bullets = [l.strip() for l in sections.get("Evidence", []) if re.match(r"^\s*[-*]\s+\S", l)]
    if "Evidence" in sections and len(bullets) < MIN_EVIDENCE:
        problems.append(f"evidence has {len(bullets)} bullet(s); give at least {MIN_EVIDENCE}")
    used = set()
    for b in bullets:
        cites = re.findall(r"\[(\d+)\]", b)
        if not cites:
            problems.append(f'uncited claim: "{b[2:70].strip()}"')
        for c in cites:
            used.add(c)
            if c not in listed:
                problems.append(f"evidence cites [{c}] but Sources has no [{c}]")
    for c in sorted(listed - used, key=int):
        problems.append(f"source [{c}] is listed but never cited")
    if "What we do not know" in sections and not "".join(sections["What we do not know"]).strip():
        problems.append('"What we do not know" is empty; write "Nothing material" if that is true')
    return problems


def main():
    if len(sys.argv) != 2:
        print("usage: python scripts/check_brief.py brief.md", file=sys.stderr)
        sys.exit(2)
    try:
        text = Path(sys.argv[1]).read_text()
    except FileNotFoundError:
        print(f"check_brief: no such file: {sys.argv[1]}", file=sys.stderr)
        sys.exit(2)
    problems = check(text)
    if problems:
        print(f"BRIEF CHECK: FAIL ({len(problems)} problem(s))")
        for p in problems:
            print(f"- {p}")
        print("\nFix each line above, then run the check again.")
    else:
        print("BRIEF CHECK: PASS")
        print("Five sections present, every evidence bullet cited, every source used.")


if __name__ == "__main__":
    main()
