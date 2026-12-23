#!/usr/bin/env python3
"""Check a scan write-up for advice wording before it is sent.

    python scripts/check_wording.py report.md

A scan reports facts about past closes. Words that tell the reader what to do,
or what the price will do, turn it into advice, so the check fails on them.
Exit code 0 = clean, 1 = advice wording found, 2 = the file could not be read.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

# word or phrase -> what to write instead
ADVICE = {
    "buy": "matched a rule",
    "sell": "matched a rule",
    "recommend": "matched a rule",
    "should": "state the rule that matched",
    "will rise": "say what the closes did, not what they will do",
    "will fall": "say what the closes did, not what they will do",
    "target price": "leave targets to the reader",
    "guaranteed": "nothing here is guaranteed",
    "strong signal": "matched a rule",
}


def main():
    if len(sys.argv) != 2:
        print("usage: python scripts/check_wording.py report.md", file=sys.stderr)
        sys.exit(2)
    try:
        lines = Path(sys.argv[1]).read_text().splitlines()
    except FileNotFoundError:
        print(f"check_wording: no such file: {sys.argv[1]}", file=sys.stderr)
        sys.exit(2)
    problems = []
    for n, line in enumerate(lines, start=1):
        for phrase, instead in ADVICE.items():
            if re.search(rf"\b{re.escape(phrase)}\w*", line, flags=re.I):
                problems.append(f'line {n}: "{phrase}" -> {instead}')
    if problems:
        print(f"WORDING CHECK: FAIL ({len(problems)} problem(s))")
        print("\n".join(problems))
        sys.exit(1)
    print("WORDING CHECK: PASS")


if __name__ == "__main__":
    main()
