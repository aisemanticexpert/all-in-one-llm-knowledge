"""Chapter 31 - Writing a skill step by step: from answers to a valid folder.

What it teaches
  A skill starts as four answers, not as a file:
      1. what should it let the agent do?
      2. when should it trigger (what does the user say)?
      3. what does the output look like?
      4. how will we know it worked (2-3 test prompts)?
  This file turns those answers into a skill folder, then checks the draft the
  way a reviewer would.

  Part 1  lint a bad draft      the mistakes from the anti-pattern list
  Part 2  scaffold              SKILL.md + scripts/ + references/ + evals/<case>/
  Part 3  validate              spec rules (name, description, front matter)
  Part 4  run it                the bundled script runs on the eval's input file

Run:  python3 -m chapters.ch31_write_a_skill                 # demo, temp folder
      python3 -m chapters.ch31_write_a_skill --out ./drafts  # keep the folder
      python3 -m chapters.ch31_write_a_skill --ask           # type your own answers

Everything runs for real, offline. The scaffold writes the parts that have a
fixed shape. It cannot write the body for you: the WHY of each step comes from
doing the task by hand first and noticing what you had to explain.

Experiment: change ANSWERS["name"] to "Unit_Helper" or delete the "Use when"
sentence from the description and watch parts 1 and 3 object.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import yaml

NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
MAX_NAME, MAX_DESC, MAX_BODY_LINES = 64, 1024, 500
VAGUE_NAMES = {"helper", "utils", "tools", "documents", "data", "misc", "stuff"}
MIN_DESC_CHARS = 80          # under this a description rarely names both a task and a trigger

# The four answers for a small, real skill. Each key maps to one question in the chapter.
ANSWERS = {
    "name": "unit-price-check",
    "script": "unit_price.py",
    "what": "Compares the unit price of grocery or supplier items given as price and pack size, "
            "and ranks them from cheapest to dearest per 100 g, per litre or per item",
    "when": "the user lists prices with sizes and asks which is cheaper, better value or the best deal, "
            "or pastes a price list to compare, even if they never say 'unit price'",
    "output": "| Rank | Item | Price | Size | Per unit |",
    "why": "Unit prices need a division and a unit conversion for every row. A model that does this "
           "in its head gets some rows wrong, and one wrong row changes the ranking. So the script "
           "does the arithmetic and the model explains the result.",
    "steps": ["Write the items to `items.csv` with the columns name, price, size, unit "
              "(unit is g, kg, ml, l or each). Copy sizes as the user wrote them.",
              "Run the script. If it rejects a row, fix that row from the user's message; "
              "ask the user when the size is missing, because a guessed size gives a wrong winner.",
              "Paste the table as printed, then say in one sentence which item is cheapest per unit "
              "and by how much."],
    "test_prompt": "which is the better deal? oat milk 1 l for 2.40, 750 ml for 1.95 or the 6x200 ml "
                   "multipack (1.2 l total) for 3.30. prices are in the file",
    "test_case": "ranks-mixed-units",
    "expected": "A table ranking the three items by price per litre, with the 1 l carton first at 2.40 "
                "per litre, and one sentence naming it as the cheapest per unit.",
}

SCRIPT = '''\
#!/usr/bin/env python3
"""Rank items by unit price.

    python scripts/unit_price.py items.csv

items.csv columns: name, price, size, unit   (unit: g, kg, ml, l, each)
Exit code 0 = table printed, 2 = the input could not be used.
"""
import csv
import sys

# unit -> (base unit, factor to base). Prices are quoted per 100 g and per litre
# because that is how shelf labels quote them.
UNITS = {"g": ("100 g", 0.01), "kg": ("100 g", 10.0), "ml": ("litre", 0.001),
         "l": ("litre", 1.0), "each": ("item", 1.0)}


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python scripts/unit_price.py items.csv")
    rows = []
    with open(sys.argv[1], newline="") as f:
        for n, r in enumerate(csv.DictReader(f), start=2):
            unit = (r.get("unit") or "").strip().lower()
            if unit not in UNITS:
                print(f"unit_price: line {n}: unit {unit!r} is not one of {', '.join(UNITS)}", file=sys.stderr)
                sys.exit(2)
            try:
                price, size = float(r["price"]), float(r["size"])
            except (KeyError, ValueError):
                print(f"unit_price: line {n}: price and size must be numbers", file=sys.stderr)
                sys.exit(2)
            if size <= 0:
                print(f"unit_price: line {n}: size must be above 0", file=sys.stderr)
                sys.exit(2)
            base, factor = UNITS[unit]
            rows.append((price / (size * factor), base, r["name"], price, f"{r['size']} {unit}"))
    if len({base for _, base, *_ in rows}) > 1:
        print("unit_price: the items mix weight, volume and count; compare one kind at a time", file=sys.stderr)
        sys.exit(2)
    rows.sort()
    print("| Rank | Item | Price | Size | Per unit |")
    print("|---|---|---|---|---|")
    for i, (per, base, name, price, size) in enumerate(rows, start=1):
        print(f"| {i} | {name} | {price:.2f} | {size} | {per:.2f} per {base} |")
    if len(rows) > 1:
        gap = rows[1][0] / rows[0][0] - 1
        print(f"\\nCheapest per unit: {rows[0][2]} ({gap:.0%} under the next one).")


if __name__ == "__main__":
    main()
'''

ITEMS_CSV = "name,price,size,unit\noat milk 1 l carton,2.40,1,l\noat milk 750 ml,1.95,750,ml\noat milk 6x200 ml,3.30,1.2,l\n"


def say(stage: str):
    print(f"\n{'=' * 8} {stage} {'=' * max(4, 62 - len(stage))}")


# ------------------------------------------------------------ part 1: lint the draft
def lint_draft(name: str, description: str, body: str = "") -> list[str]:
    """The writing guide as checks. Each message says what to do, not only what is wrong."""
    out = []
    if not NAME_RE.match(name):
        out.append(f"name '{name}': use lowercase letters, digits and single hyphens")
    if len(name) > MAX_NAME:
        out.append(f"name has {len(name)} characters; the limit is {MAX_NAME}")
    if set(name.lower().replace("_", "-").split("-")) & VAGUE_NAMES:
        out.append("name uses a catch-all word (helper, utils, tools...); name the task instead")
    if re.search(r"anthropic|claude", name):
        out.append("name contains a word reserved on Claude platforms")
    if len(description) > MAX_DESC:
        out.append(f"description has {len(description)} characters; the limit is {MAX_DESC}")
    if len(description) < MIN_DESC_CHARS:
        out.append(f"description has {len(description)} characters: too short to say what AND when")
    if not re.search(r"\bUse (when|whenever|before|after|for)\b", description):
        out.append('description has no trigger: add "Use when the user ..." with their own words')
    if re.search(r"\b(I can|I will|I help|You can|you should)\b", description):
        out.append('description speaks as "I" or "you"; write it in the third person ("Compares ...")')
    if re.search(r"<[a-zA-Z/]", description):
        out.append("description contains an XML tag; Claude platforms reject it")
    if body.count("\n") + 1 > MAX_BODY_LINES:
        out.append(f"body is over {MAX_BODY_LINES} lines; move detail to references/")
    shouting = len(re.findall(r"\b(ALWAYS|NEVER|MUST)\b", body))
    if shouting > 2:
        out.append(f"body shouts {shouting} times (ALWAYS / NEVER / MUST); give the reason instead")
    return out


# ------------------------------------------------------------ part 2: scaffold
def describe(a: dict) -> str:
    """Third person, what first, then when. The 'when' half is what makes it trigger."""
    return f"{a['what']}. Use whenever {a['when']}."


def skill_md(a: dict) -> str:
    front = yaml.safe_dump({"name": a["name"], "description": describe(a), "license": "MIT",
                            "compatibility": "Needs Python 3.10+. Standard library only.",
                            "metadata": {"author": "agents-handbook", "version": "0.1.0"}},
                           sort_keys=False, width=1000, allow_unicode=True)
    title = a["name"].replace("-", " ").capitalize()
    script = a["script"]
    steps = "\n".join(f"{i}. {textwrap.fill(s, 78, subsequent_indent='   ')}" for i, s in enumerate(a["steps"], 1))
    return (f"---\n{front}---\n\n# {title}\n\n{textwrap.fill(a['why'], 78)}\n\n"
            f"## Quick start\n\n```bash\npython scripts/{script} items.csv\n```\n\n"
            f"## Steps\n\n{steps}\n\n"
            f"## Output template\n\n```\n{a['output']}\n```\n\n"
            f"## When you need more\n\nRead `references/units.md` when a size uses a unit the script rejects.\n")


def scaffold(a: dict, root: Path) -> Path:
    d = root / a["name"]
    case = d / "evals" / a["test_case"]
    for sub in (d / "scripts", d / "references", case / "graders", case / "files"):
        sub.mkdir(parents=True, exist_ok=True)
    script = a["script"]
    (d / "SKILL.md").write_text(skill_md(a))
    (d / "scripts" / script).write_text(SCRIPT)
    (d / "references" / "units.md").write_text(
        "# Units\n\n| Unit | Compared as |\n|---|---|\n| g, kg | price per 100 g |\n| ml, l | price per litre |\n"
        "| each | price per item |\n\nOunces, pounds and pints are not converted: ask the user for metric sizes.\n")
    # The eval case, in the strict folder format. The grader starts as a placeholder:
    # real assertions are written after the first runs, when you have seen an output.
    (case / "prompt.md").write_text(
        f"---\ntags: [{a['name']}]\nmax_turns: 20\ntimeout_seconds: 600\n"
        f"allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]\n---\n\n{a['test_prompt']}\n\n"
        "Input files: items.csv\n")
    (case / "case.yaml").write_text(
        f'schema_version: "1.1"\nname: {a["test_case"]}\nexpected_outcome: |\n  {a["expected"]}\n'
        "context:\n  scaffold_script: place-files.sh\n")
    (case / "place-files.sh").write_text('#!/usr/bin/env bash\nset -eu\ncp -R "$(dirname "$0")/files/." .\n')
    (case / "files" / "items.csv").write_text(ITEMS_CSV)
    (case / "graders" / "01-expected-output.md").write_text(
        f"---\ntype: llm\nfocus: trace\nweight: 1\n---\n\nThe result matches this description: {a['expected']}\n")
    return d


# ------------------------------------------------------------ part 3: validate
def validate(folder: Path) -> list[str]:
    """The open spec's hard rules. `skills-ref validate` checks the same things."""
    text = (folder / "SKILL.md").read_text()
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return ["front matter must start on line 1 and be closed by ---"]
    meta = yaml.safe_load(m.group(1))
    errors = [f"unknown field: {k}" for k in set(meta) - {"name", "description", "license", "compatibility",
                                                         "metadata", "allowed-tools"}]
    name = str(meta.get("name", ""))
    if not NAME_RE.match(name) or len(name) > MAX_NAME:
        errors.append(f"name '{name}' breaks the naming rule")
    if name != folder.name:
        errors.append(f"name '{name}' must equal the folder name '{folder.name}'")
    if not 1 <= len(str(meta.get("description", "")).strip()) <= MAX_DESC:
        errors.append(f"description must be 1 to {MAX_DESC} characters")
    return errors


def ask_answers() -> dict:
    a = dict(ANSWERS)
    print("Answer four questions (Enter keeps the example).")
    for key, q in (("name", "Skill name (lowercase-with-hyphens)"), ("what", "What should it let the agent do"),
                   ("when", "When should it trigger (the user's words)"), ("output", "First line of the output")):
        typed = input(f"{q}\n  [{a[key][:60]}] > ").strip()
        a[key] = typed or a[key]
    if a["name"] != ANSWERS["name"]:
        print("Note: the script, steps and eval case below are still the unit-price example. "
              "Replace them with your own.")
    return a


def tree(folder: Path) -> str:
    lines = []
    for p in sorted(folder.rglob("*")):
        depth = len(p.relative_to(folder).parts)
        lines.append(f"{'  ' * depth}{p.name}{'/' if p.is_dir() else ''}")
    return f"{folder.name}/\n" + "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", help="write the skill folder here (default: a temp folder)")
    ap.add_argument("--ask", action="store_true", help="type your own answers")
    args = ap.parse_args()
    answers = ask_answers() if args.ask else ANSWERS

    say("1. LINT a bad first draft")
    bad_name, bad_desc = "Price_Helper", "I can help you with prices."
    print(f"name: {bad_name}\ndescription: {bad_desc}")
    for p in lint_draft(bad_name, bad_desc):
        print(f"  - {p}")
    print(f"\nname: {answers['name']}\ndescription: {describe(answers)}")
    problems = lint_draft(answers["name"], describe(answers))
    print("  - " + "\n  - ".join(problems) if problems else "  lint: clean "
          f"({len(describe(answers))} of {MAX_DESC} characters)")

    tmp = None if args.out else tempfile.TemporaryDirectory()
    root = Path(args.out or tmp.name)
    root.mkdir(parents=True, exist_ok=True)

    say("2. SCAFFOLD the folder from the answers")
    folder = scaffold(answers, root)
    print(tree(folder))
    print("\nSKILL.md (front matter and first lines):")
    for line in (folder / "SKILL.md").read_text().splitlines()[:16]:
        print("  | " + line[:96])

    say("3. VALIDATE against the spec")
    errors = validate(folder)
    print("spec rules: " + ("ok" if not errors else "; ".join(errors)))
    try:
        from skills_ref import validate as ref_validate
        ref = ref_validate(folder)
        print("skills-ref (official validator): " + ("ok" if not ref else "; ".join(ref)))
    except ImportError:
        print("skills-ref not installed: pip install skills-ref")
    body = (folder / "SKILL.md").read_text().split("---\n", 2)[2]
    print(f"body: {body.count(chr(10))} lines (limit {MAX_BODY_LINES}), "
          f"lint: {len(lint_draft(answers['name'], describe(answers), body))} problem(s)")

    say("4. RUN the bundled script on the eval's input file")
    script = next((folder / "scripts").glob("*.py"))
    case = folder / "evals" / answers["test_case"]
    r = subprocess.run([sys.executable, str(script), str(case / "files" / "items.csv")],
                       capture_output=True, text=True, timeout=30)
    print(f"$ python scripts/{script.name} items.csv\n{(r.stdout or r.stderr).strip()}")
    print("\nNext: run this prompt with and without the skill, read both outputs, and only then\n"
          "replace graders/01-expected-output.md with real assertions (chapter 32).")
    if args.out:
        print(f"\nskill written to {folder}")
    if tmp:
        tmp.cleanup()
    sys.exit(1 if errors or r.returncode else 0)


if __name__ == "__main__":
    main()
