# Agent library

One Markdown file per agent. The YAML block at the top says what the agent is and what it may touch. Everything under it is the agent's system prompt. Chapter 29 of the handbook explains the format and `chapters/ch29_agent_library.py` is the registry that reads this folder.

```
python3 -m chapters.ch29_agent_library                 # load, validate, search, run one agent
python3 -m chapters.ch29_agent_library --write-index   # regenerate index.yaml after any edit
```

Needs Python 3.11 or newer (the repo is tested on 3.13), PyYAML and pydantic 2.

## The agents

| Agent | Role | Tier | Use it when |
|---|---|---|---|
| coordinator | coordinator | strong | a goal needs several specialities or several steps |
| researcher | worker | balanced | a step needs reading and cited facts |
| analyst | worker | balanced | a step needs numbers computed from price data |
| writer | worker | fast | settled facts must become a short readable text |
| reviewer-coworker | coworker | strong | a draft needs a peer check before anyone sees it |
| mentor | mentor | strong | a graded attempt should become playbook lessons |
| grader | grader | strong | an output must be scored against a rubric |
| intake | worker | fast | free text from a person must become a typed profile |
| risk-checker | worker | balanced | proposed weights must be measured against limits |
| compliance-checker | worker | balanced | an item must pass written rules before it leaves |
| report-writer | worker | balanced | checked results must be assembled into the client report |
| scanner | worker | fast | charts must be matched against the five scan rules |

"Coworker" is this handbook's own term: a peer agent with its own speciality that reviews or collaborates without being the boss or the subordinate.

## File format

```markdown
---
name: scanner              # lowercase-hyphen, at most 64 characters, equals the file name
description: ...           # 60 to 1024 characters: what it does AND when to use it
version: 1.1.0             # major.minor.patch
status: production         # draft | production | deprecated
role: worker               # coordinator | worker | coworker | mentor | grader
model: fast                # a tier (fast | balanced | strong), never a model name
tools: [scan_charts]       # tool NAMES; the app supplies the functions
skills: [chart-scan-daily] # skills to preload (names from library/skills)
prompt: null               # or "<prompt>@<label>" from library/prompts: where the body came from
inputs:  {request: "..."}  # what the caller must send
outputs: {matches: "..."}  # what the caller may rely on getting back
max_steps: 4
owner: handbook
tags: [finance, scan]
examples: ["Any oversold tickers today?"]
---
# Role
The system prompt starts here.
```

The shape (front matter + prompt body, `name`, `description`, `tools`, `model`, `skills`) follows Claude Code subagent files in `.claude/agents/*.md`. The other fields are this library's additions. A Claude Code file needs only `name` and `description`; this library asks for more because a registry cannot index what is not written down.

## Rules

1. The description is the routing signal. The registry and the coordinator choose an agent from it, so it says what the agent does and when to use it, in the third person.
2. Tools are listed by name and never inherited. An agent with `tools: []` can only write text.
3. A released version is never edited. To change an agent: copy the file to `archive/<name>@<old version>.md`, set its status to `deprecated`, then edit the main file and raise the version. Major = the inputs or outputs contract changed. Minor = new tool or new behaviour. Patch = wording.
4. `model` is a tier. Which model serves "fast" this quarter is a deployment setting.
5. Unknown front matter keys are an error. A misspelled key must not be ignored in silence.
6. `index.yaml` is generated. Edit the agent file, then regenerate.
7. Every finance agent states "education, not investment advice" in its output. The tickers in this repo are made up.

## Adding an agent

1. Copy the closest existing file and rename it.
2. Write the description first. If you cannot say when to use the agent in two sentences, it is two agents.
3. List the fewest tools that let it finish its job.
4. Run the registry. Fix what it reports. Search for a task the agent should win and one it should not.
5. Regenerate the index and open a pull request. A second person reads the prompt before it merges.
