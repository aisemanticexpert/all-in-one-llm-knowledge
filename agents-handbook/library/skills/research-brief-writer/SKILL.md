---
name: research-brief-writer
description: Writes and checks a short research brief with a fixed shape - question, short answer, cited evidence, what is not known, numbered sources. Use whenever the user asks for a brief, a one-pager, a research summary, background on a topic or company, or "what do we know about X", and whenever a draft brief needs checking before it is sent, even if they just say "write this up". Every evidence line carries a source number; unsupported claims are reported, not polished.
license: MIT
compatibility: Needs Python 3.10+. Standard library only.
metadata:
  author: agents-handbook
  version: "1.0.0"
  owner: research-agents
  risk: read-only
---

# Research brief writer

A brief is read by someone who will act on it and will not check the sources.
That reader is protected by two things: a fixed shape, so they know where to
look, and a citation on every claim, so that an unsupported sentence stands out
instead of blending in. The script checks both. It cannot check whether a
source is true; you still have to read what you cite.

## Quick start

```bash
python scripts/check_brief.py brief.md
```

## Steps

1. Copy `assets/brief_template.md` to `brief.md` and fill it in. Keep the five
   headings exactly as they are; the check looks for them by name.
2. Write the Evidence section first, one claim per bullet, each ending with its
   source number like `[2]`. Write the Short answer last, from the evidence, so
   that it cannot say more than the evidence does.
3. Put what you looked for and did not find under "What we do not know". An
   honest gap is more useful to the reader than a confident guess. If nothing
   material is missing, write "Nothing material".
4. Run the check. For each line it reports, fix the brief and run it again.
   An "uncited claim" has two honest fixes: add the source you actually have,
   or delete the claim. Do not attach a nearby source number to make the line pass.
5. Send the brief only after `BRIEF CHECK: PASS`.

## Style of a good brief

- The short answer is a position, in 80 words or fewer. "It depends" is
  allowed only with the one thing it depends on.
- Numbers come with their unit, date and source.
- A claim from a single source says so ("one filing reports...").
- Finance topics end with "Education, not investment advice."

## Example of one evidence line

Good: `- Revenue grew 12% year on year in the third quarter [1]`

Weak: `- Revenue has been growing strongly` (no number, no period, no source)

## Checking someone else's draft

When the user hands over a finished draft, run the check first and report its
output before rewriting anything. They asked whether it is ready; answer that.
