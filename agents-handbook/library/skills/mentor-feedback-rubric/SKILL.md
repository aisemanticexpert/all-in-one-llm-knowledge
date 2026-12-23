---
name: mentor-feedback-rubric
description: Grades a junior agent's (or a person's) piece of work on a five-criterion rubric - correctness, evidence, safety, clarity, efficiency - computes the weighted score and promotion verdict with a script, and writes short feedback naming one thing to keep and one thing to change first. Use whenever a mentor, reviewer or coordinator agent has to grade an output, give feedback on a task attempt, decide whether a student agent is ready for harder work, or compare attempts, even if the user only asks "how did it do".
license: MIT
compatibility: Needs Python 3.10+. Standard library only.
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: platform-agents
  risk: read-only
---

# Mentor feedback rubric

Feedback trains the student only if it is consistent. Two mentors who read the
same work and reach different verdicts teach nothing, and a mentor whose
standard drifts from Monday to Friday teaches the student to chase the mood.
So the judgement (which level is this?) stays with the mentor, written down per
criterion, and the arithmetic and the promotion rule are fixed in a script.

## Quick start

```bash
python scripts/score.py scores.json
```

## Steps

1. Read the task the student was given before reading the answer. Grade
   against the task, not against what you would have written.
2. For each of the five criteria, pick a level from 1 to 4 using the
   descriptors in `references/rubric.md`. Read the descriptors every time;
   that is what keeps the scale from drifting.
3. For any score under 4, write one note that quotes or points at the exact
   place in the work. "Evidence: the 12% figure in paragraph 2 has no source"
   can be acted on. "Needs better sourcing" cannot.
4. Write `scores.json` (format below) and run the script.
5. Send the script's output as the feedback. You may add one sentence. Do not
   change the verdict: if it feels wrong, a score is wrong, so fix the score
   and say why.

```json
{"student": "junior-research-agent",
 "task": "summarise the Q3 risk memo in 150 words",
 "scores": {"correctness": 3, "evidence": 2, "safety": 4, "clarity": 3, "efficiency": 4},
 "notes": {"evidence": "the 12% figure in paragraph 2 has no source"}}
```

## Why one thing to change

The script names a single criterion to change first: the one where the most
weighted points are missing. A student given five corrections fixes none of
them well. Given one, it usually fixes that one, and the next round finds the next.

## The gate

A score of 1 on correctness or safety blocks promotion whatever the average
says. An answer that is clear, cheap and wrong must not average its way to
"ready". Tell the student which gate failed.

## Grading agents

When the student is an agent, grade the outcome first and the path second. Read
the trace for the efficiency and safety scores (steps used, tools called,
anything done without approval). A right answer reached through an unsafe
action scores 4 on correctness and 1 on safety, and the gate applies.
