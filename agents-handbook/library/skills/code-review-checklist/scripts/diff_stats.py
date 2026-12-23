#!/usr/bin/env python3
"""Prepare a code review: measure a unified diff and flag what a reviewer must look at.

    python scripts/diff_stats.py change.diff
    git diff main...HEAD > change.diff && python scripts/diff_stats.py change.diff

The script only counts and pattern-matches. It decides nothing about quality;
it makes sure the mechanical checks are never skipped, so the reviewer's
attention goes to design and correctness.
Exit code 0 = prep printed, 2 = the file could not be read or holds no diff.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

LARGE_CHANGE_LINES = 400   # past this size reviewers skim; ask for a split
TEST_HINT = re.compile(r"(^|/)(tests?|__tests__|spec)/|(^|/)test_[^/]+$|_test\.\w+$|\.(test|spec)\.\w+$")
CODE_EXT = (".py", ".js", ".ts", ".tsx", ".go", ".java", ".rb", ".rs", ".cs", ".kt", ".c", ".cpp")
# Checked on added lines only: the review is about what this change introduces.
ADDED_LINE_FLAGS = [
    ("possible hard-coded secret",
     re.compile(r"(api[_-]?key|secret|passw(or)?d|token)\s*[:=]\s*['\"][^'\"]{8,}['\"]", re.I)),
    ("debug output left in",
     re.compile(r"^\s*(print\(|console\.log\(|breakpoint\(\)|import pdb|debugger;?)")),
    ("TODO or FIXME added", re.compile(r"\b(TODO|FIXME|XXX)\b")),
    ("broad exception handler", re.compile(r"except\s*:|except\s+Exception\s*:|catch\s*\(\s*\w*\s*\)\s*\{\s*\}")),
]


def parse(diff: str) -> list[dict]:
    files, cur = [], None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip()
            path = path[2:] if path.startswith("b/") else path
            cur = {"path": path, "added": 0, "removed": 0, "lines": []}
            files.append(cur)
        elif cur is None or line.startswith("--- "):
            continue
        elif line.startswith("+"):
            cur["added"] += 1
            cur["lines"].append(line[1:])
        elif line.startswith("-"):
            cur["removed"] += 1
    return [f for f in files if f["path"] != "/dev/null"]


def main():
    if len(sys.argv) != 2:
        print("usage: python scripts/diff_stats.py change.diff", file=sys.stderr)
        sys.exit(2)
    try:
        files = parse(Path(sys.argv[1]).read_text())
    except FileNotFoundError:
        print(f"diff_stats: no such file: {sys.argv[1]}", file=sys.stderr)
        sys.exit(2)
    if not files:
        print("diff_stats: no file headers found; pass a unified diff (git diff output)", file=sys.stderr)
        sys.exit(2)

    added, removed = sum(f["added"] for f in files), sum(f["removed"] for f in files)
    tests = [f for f in files if TEST_HINT.search(f["path"])]
    source = [f for f in files if f["path"].endswith(CODE_EXT) and f not in tests]

    flags = []
    if source and not tests:
        flags.append(f"no test file touched ({len(source)} source file(s) changed)")
    if added + removed > LARGE_CHANGE_LINES:
        flags.append(f"large change: {added + removed} lines; ask for a split under {LARGE_CHANGE_LINES}")
    for f in files:
        for n, text in enumerate(f["lines"], start=1):
            for label, pattern in ADDED_LINE_FLAGS:
                if pattern.search(text):
                    flags.append(f"{label}: {f['path']} (added line {n})")

    print("# Review prep")
    print(f"{len(files)} file(s) changed, +{added} / -{removed} lines, "
          f"{len(tests)} test file(s).")
    print("\n| File | Added | Removed | Kind |")
    print("|---|---|---|---|")
    for f in sorted(files, key=lambda f: -(f["added"] + f["removed"])):
        kind = "test" if f in tests else "source" if f in source else "other"
        print(f"| {f['path']} | {f['added']} | {f['removed']} | {kind} |")
    print("\n## Flags")
    for line in flags or ["none"]:
        print(f"- {line}")
    print("\n## Read in this order")
    print("1. Tests, to learn what the change claims to do")
    print("2. The largest source file, where most of the risk is")
    print("3. Every flagged line above")
    print("A flag is a place to look, not a verdict.")


if __name__ == "__main__":
    main()
