---
name: meeting-notes-to-actions
description: Turns raw meeting notes or a transcript into an action table (owner, action, due date), a list of decisions, and a list of commitments that have no owner or no date. Use whenever the user pastes or attaches meeting notes, minutes, a call transcript or a standup log and asks for action items, next steps, follow-ups, a recap or "who is doing what", even if they only say "clean these notes up".
license: MIT
compatibility: Needs Python 3.10+. Standard library only.
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: productivity-agents
  risk: read-only
---

# Meeting notes to actions

An action item is a promise with three parts: who, what, by when. Notes are
full of things that sound like promises and are missing a part ("we should fix
the build"). Those are the ones that are never done, and a tidy summary that
quietly assigns them an owner or a date makes the problem invisible. This skill
does the opposite: it lists the incomplete ones separately so someone can chase them.

## Quick start

```bash
python scripts/extract_actions.py notes.md
```

## Steps

1. Save the notes to `notes.md`, one statement per line. If the notes are one
   long paragraph, split them at sentence ends first; the script reads line by line.
2. Run the script. It catches lines shaped like "Name to do X by date",
   "Name will do X", "ACTION: ...", "DECISION: ...", and unowned lines such as
   "we should..." or "someone needs to...".
3. Read the notes yourself for commitments in other shapes ("I'll take that",
   "leave it with me"). Add them to the table only when the speaker is named
   in the notes. If you cannot tell who "I" is, put the line under
   "Needs an owner or a date".
4. Keep owners and dates as written. "Friday" stays "Friday": you do not know
   which Friday the room meant, and a wrong date written with confidence is
   worse than an open question.
5. Send the three sections in the order of the template.

## Why nothing is inferred

The person reading the recap was often not in the meeting. They will treat the
table as the record. An owner you guessed becomes someone who is blamed for a
task they never accepted.

## Output template

```
# Actions
<n> action(s), <n> decision(s), <n> to chase.

| # | Owner | Action | Due |
|---|---|---|---|
| 1 | Priya | send the revised deck | Friday |

## Decisions
- ship the beta to 5 customers

## Needs an owner or a date
- we should fix the flaky build (no owner)
```

If the user asks for a follow-up message, write one line per person:
"Priya: send the revised deck, due Friday." Put the open items last as questions.
