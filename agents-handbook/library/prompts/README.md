# Prompt library

System prompts for the agents in this handbook, stored as files so they can be reviewed, tested, versioned and rolled back. Chapter 9 explains the design; `chapters/ch09_prompt_library.py` is the loader and test runner.

## Layout

```
library/prompts/
  index.yaml            what exists, and which version each label points at
  <name>/v1.md          one file per version: YAML front matter + the template
  <name>/v2.md
```

| Prompt | Role | What it is for |
|---|---|---|
| coordinator | coordinator | triage, brief workers, merge, decide |
| researcher | worker | answer one brief from allowed sources, with citations |
| reviewer | coworker (peer) | review a draft inside one speciality |
| mentor | mentor | turn a graded attempt into playbook lessons |
| grader | grader | score output against a rubric, JSON with evidence |
| intake | specialist | collect client facts for the portfolio app |
| risk_checker | specialist | check weights against limits with tool numbers |
| report_writer | specialist | write the final report from supplied findings |

`for_chapters` in the index says where a prompt fits in the book. It is a pointer for readers, not a dependency list.

## A prompt file

Front matter fields: `name`, `version`, `label`, `description`, `owner`, `tags`, `changelog`, `variables`, `tests`, `cases`. The text after the second `---` is the template. Variables are written `{{name}}`; each is declared with `required: true` or a `default`.

- `tests` are static. Each renders the template with `vars` and checks `must_contain`, `must_not_contain` and `max_tokens`. They run offline.
- `cases` are behaviour tests: an `input` and what the model's reply must (not) contain. They need a model.

## Use

```python
from chapters.ch09_prompt_library import get_prompt

p = get_prompt("coordinator", "production")     # or "staging", "latest", 2
system = p.render(team_name="portfolio desk", roster="- researcher: reads sources")
```

```
python3 -m chapters.ch09_prompt_library                  # index, tests, diff, promote/rollback demo
python3 -m chapters.ch09_prompt_library intake staging   # print one rendered prompt
```

## Rules

1. A released version is never edited. To change wording, copy it to the next `vN.md`, edit, and write the `changelog` line.
2. New versions start under `staging`. Move `production` only after the static tests pass and the behaviour cases have been run against a model.
3. `index.yaml` is the source of truth for labels. The `label:` line in a file is a copy for the reader (`retired` when no label points at the version). Promotion edits the index and those label lines, nothing else; the test run fails if they disagree. Hosted registries keep the label outside the version, which avoids the copy.
4. Roll back by pointing `production` at the previous version. Do not delete the bad version: the diff is the record of what went wrong.
5. Text that arrives through a variable (a roster, a rubric, client data) is inserted as written. Fill variables from trusted configuration, not from user input.
