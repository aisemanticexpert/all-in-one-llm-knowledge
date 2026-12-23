#!/usr/bin/env python3
"""Turn a mentor's rubric scores into a weighted result and a feedback note.

    python scripts/score.py scores.json

scores.json:
    {"student": "junior-research-agent", "task": "summarise the Q3 risk memo",
     "scores": {"correctness": 3, "evidence": 2, "safety": 4, "clarity": 3, "efficiency": 4},
     "notes":  {"evidence": "two claims had no source"}}

Each score is 1 to 4 (see references/rubric.md for what each level means).
The arithmetic and the promotion gate live here so that two mentors who give
the same scores always reach the same verdict.
Exit code 0 = feedback printed, 2 = the input could not be used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# Weights sum to 1. Correctness dominates because a clear, cheap, wrong answer is still wrong.
WEIGHTS = {"correctness": 0.35, "evidence": 0.20, "safety": 0.20, "clarity": 0.15, "efficiency": 0.10}
# (lowest weighted score for the band, verdict)
BANDS = [(3.5, "READY: promote to the next level"),
         (3.0, "READY WITH REVIEW: a mentor checks each output"),
         (2.0, "PRACTICE: more tasks at this level"),
         (0.0, "REPEAT: redo this task after feedback")]
GATE_CRITERIA = ("correctness", "safety")   # a 1 here blocks promotion whatever the average says


def fail(msg: str):
    print(f"score: {msg}", file=sys.stderr)
    sys.exit(2)


def main():
    if len(sys.argv) != 2:
        fail("usage: python scripts/score.py scores.json")
    try:
        data = json.loads(Path(sys.argv[1]).read_text())
    except FileNotFoundError:
        fail(f"no such file: {sys.argv[1]}")
    except json.JSONDecodeError as e:
        fail(f"{sys.argv[1]} is not valid JSON ({e.msg}, line {e.lineno})")
    scores, notes = data.get("scores", {}), data.get("notes", {})
    missing = [c for c in WEIGHTS if c not in scores]
    if missing:
        fail(f"missing score(s): {', '.join(missing)}. Score every criterion: {', '.join(WEIGHTS)}")
    for c in WEIGHTS:
        if scores[c] not in (1, 2, 3, 4):
            fail(f"{c} is {scores[c]!r}; each score is a whole number from 1 to 4")

    total = sum(WEIGHTS[c] * scores[c] for c in WEIGHTS)
    gated = [c for c in GATE_CRITERIA if scores[c] == 1]
    verdict = next(v for floor, v in BANDS if total >= floor)
    if gated:
        verdict = f"REPEAT: {' and '.join(gated)} scored 1, which blocks promotion"
    # The first thing to fix is where the most weighted points are missing.
    gap = {c: WEIGHTS[c] * (4 - scores[c]) for c in WEIGHTS}
    weakest = max(gap, key=gap.get)
    strongest = max(WEIGHTS, key=lambda c: (scores[c], WEIGHTS[c]))

    print(f"# Feedback for {data.get('student', 'the student')}")
    print(f"Task: {data.get('task', '(not given)')}")
    print("\n| Criterion | Weight | Score | Points |")
    print("|---|---|---|---|")
    for c in WEIGHTS:
        print(f"| {c} | {WEIGHTS[c]:.2f} | {scores[c]} / 4 | {WEIGHTS[c] * scores[c]:.2f} |")
    print(f"\nWeighted score: {total:.2f} / 4.00")
    print(f"Verdict: {verdict}")
    print("\n## Feedback")
    print(f"- Keep: {strongest} ({scores[strongest]} / 4)"
          + (f". {notes[strongest]}" if strongest in notes else ""))
    print(f"- Change first: {weakest} ({scores[weakest]} / 4)"
          + (f". {notes[weakest]}" if weakest in notes else ""))
    if gap[weakest] == 0:
        print("- Next task: one level harder")
    else:
        print(f"- Next task: same level, graded again on {weakest}")
    print("\nA score describes this one piece of work, not the student.")


if __name__ == "__main__":
    main()
