---
name: agent-brief-writer
description: Writes the brief a coordinator agent hands to a worker or subagent - goal, context, constraints, tools, output contract, done-when checklist and budget - and lints it for the gaps that make delegation fail. Use whenever an agent is about to delegate, spawn a subagent, hand off a task, or split work across workers, and whenever the user asks how to brief, prompt or instruct another agent, even for a delegation that looks too small to need a brief.
license: MIT
compatibility: Needs Python 3.10+. Standard library only.
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: platform-agents
  risk: read-only
---

# Agent brief writer

A worker agent starts with an empty context. It has not read the conversation,
does not know what was tried, and cannot ask what "the usual format" means. The
brief is everything it knows. Most failed delegations are a brief that made
sense to its writer and left the reader guessing, so this skill makes you write
the seven things a worker needs and then checks the draft for guesswork.

## Quick start

```bash
python scripts/lint_brief.py brief.md
```

## The seven sections

Write the brief in Markdown with these headings, in this order.

| Heading | What goes in it | Why the worker needs it |
|---|---|---|
| `## Goal` | one or two sentences: the result wanted | so it knows when to stop exploring |
| `## Context` | facts it cannot find itself: who it is for, what was tried, what was ruled out | so it does not redo or contradict earlier work |
| `## Constraints` | what it must not do, with the reason | a rule with a reason is followed in cases you did not foresee |
| `## Tools` | which tools to use, which to avoid | fewer wrong tool calls |
| `## Output contract` | exact format: JSON fields, a table, or headed sections | the coordinator has to parse or merge the result |
| `## Done when` | a checklist, one testable item per line | "done" stops being a matter of opinion |
| `## Budget` | a number: steps, tokens or minutes | a worker with no limit keeps going |

## Steps

1. Draft the brief from the task in front of you. Write facts, not pointers:
   "the client's limit is 25% per position", not "the limit we discussed".
2. Run the lint. Fix what it reports. A vague word such as "some" or "relevant"
   is a decision you left to the worker; make the decision.
3. Read the brief once as the worker: with only this page, could you start?
   If you would have to ask a question, answer it in the brief.
4. Send it. When the result comes back, compare it with "Done when" before
   using it.

## Sizing

Match the brief to the task. A lookup needs five lines. A research task that
runs for twenty steps earns a full page. Padding costs tokens on every worker
you spawn, so do not paste the whole conversation into Context; pick the facts
that change what the worker does.

## When you need more

`references/examples.md` has one weak brief and its rewrite, and briefs for
three common worker types (researcher, checker, writer).
