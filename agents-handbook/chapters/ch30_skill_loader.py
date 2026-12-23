"""Chapter 30 - What a skill is: a skill loader from scratch.

What it teaches
  A skill is a folder of know-how that an agent opens only when a task needs it:

      summarising-returns/
        SKILL.md            front matter (name, description) + instructions
        scripts/            code the agent RUNS (only the output enters context)
        references/         documents the agent READS when a step points to them
        assets/             templates and data the agent USES in its output

  Loading happens in three levels (progressive disclosure):
      level 1  name + description of EVERY skill   in the system prompt, always
      level 2  the SKILL.md body of ONE skill      when the task matches it
      level 3  one script run or one file read     when a step asks for it

  Part 1  create two small sample skills in a temp folder and scan it
  Part 2  validate front matter against the Agent Skills spec limits
  Part 3  build the level-1 block that goes into the system prompt
  Part 4  pick a skill for a request (the description is the trigger)
  Part 5  load the body (level 2), run a bundled script and read a reference (level 3)
  Part 6  the token bill at each level, against loading everything up front
  Part 7  the same thing inside an agent loop: load_skill and run_skill_script as tools

Run:  python3 -m chapters.ch30_skill_loader

What ran for real: folder scan, YAML parsing, validation, the level-1 block,
the script (a real subprocess), the file reads, the agent loop.
What is a stand-in: (a) token counts are an estimate, characters / 4; use the
tokenizer of your model for real numbers. (b) Choosing a skill is done here by
embedding similarity on the descriptions. In a real host the model reads the
level-1 block and decides by itself; no embedder is involved.
(c) The reference validator is `skills-ref validate ./my-skill`; validate()
below re-implements the spec's field rules so you can read them.

Experiment: change a description to "Helps with returns." and watch Part 4
stop picking it. Add ten more skills and see level 1 grow by about 100 tokens
each while level 2 stays the same.
Education, not investment advice. The tickers are made up.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from common.agent import Agent, ScriptedLLM, tool
from common.embeddings import get_embedder
from common.market import get_prices

# ------------------------------------------------------------ spec limits (agentskills.io)
NAME_MAX, DESC_MAX, COMPAT_MAX = 64, 1024, 500
BODY_MAX_LINES, BODY_MAX_TOKENS = 500, 5000           # recommendations, so warnings not errors
SPEC_FIELDS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")     # no capitals, no leading/trailing/double hyphen


def tokens(text: str) -> int:
    """Rough token estimate: 4 characters per token for English text."""
    return math.ceil(len(text) / 4)


# ------------------------------------------------------------ sample skills (written by this script)
RETURNS_SKILL = '''---
name: summarising-returns
description: Computes total return, annualised volatility and maximum drawdown for one ticker from a CSV of daily closes, using a bundled script. Use when the user asks how a ticker performed, asks for return, volatility or drawdown over a period, or needs figures for a performance note.
license: MIT
compatibility: Needs Python 3.10 or newer. No network access and no extra packages.
metadata:
  author: handbook
  version: "1.0"
allowed-tools: Bash(python3:*) Read
---
# Summarising returns

## Steps
1. Get the daily closes as a CSV with the columns `date,close`, oldest row first.
2. Run the script. Do not compute the figures yourself.
   `python3 scripts/returns.py <file.csv>`
3. Report the three figures with the period the script printed.
4. If the user asks how a figure is defined, read `references/METHODS.md`.

## Rules
- Copy the figures exactly as printed. Never round them a second time.
- Fewer than 30 rows: say the sample is too short and stop.
- Describe the past only. End with "Education, not investment advice."

## Example
Input: `python3 scripts/returns.py alfa.csv`
Output: `{"rows": 253, "return_pct": 12.3, "vol_pct": 18.9, "max_drawdown_pct": -9.4}`
Say: "Over 253 closes the return was 12.3%, volatility 18.9% a year, deepest fall 9.4%."
'''

RETURNS_SCRIPT = '''"""Return, volatility and drawdown from a date,close CSV. Prints one JSON line."""
import csv, json, math, sys

if len(sys.argv) != 2:
    sys.exit("usage: returns.py <file.csv> with columns date,close")
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
closes = [float(r["close"]) for r in rows]
if len(closes) < 30:
    sys.exit(f"need at least 30 rows, got {len(closes)}")       # a clear error the agent can act on
rets = [b / a - 1 for a, b in zip(closes, closes[1:])]
mean = sum(rets) / len(rets)
var = sum((r - mean) ** 2 for r in rets) / (len(rets) - 1)
peak, worst = closes[0], 0.0
for c in closes:
    peak = max(peak, c)
    worst = min(worst, c / peak - 1)
print(json.dumps({"rows": len(closes), "first": rows[0]["date"], "last": rows[-1]["date"],
                  "return_pct": round((closes[-1] / closes[0] - 1) * 100, 1),
                  "vol_pct": round(math.sqrt(var * 252) * 100, 1),
                  "max_drawdown_pct": round(worst * 100, 1)}))
'''

METHODS_MD = '''# Methods
- Total return: last close / first close - 1.
- Volatility: sample standard deviation of daily returns x sqrt(252). 252 is the usual count of trading days in a year.
- Maximum drawdown: the largest fall from an earlier peak to a later low, as a percentage of the peak.
- Daily returns are simple returns, close over previous close minus 1. Dividends are not included.
'''

NOTES_SKILL = '''---
name: formatting-client-notes
description: Formats a short client note from facts already agreed, using the house template and wording rules. Use when the user asks to write, draft or tidy a client note, a summary email or a one-paragraph update for a reader who is not a specialist.
metadata:
  author: handbook
  version: "1.0"
---
# Formatting client notes

1. Copy `assets/note-template.md` and fill each slot. Leave no slot empty.
2. One idea per sentence. Numbers keep their unit and period.
3. Before you return the note, check it against `references/WORDING.md`.
'''

TEMPLATE_MD = "**{title}**\n\n{what_happened}\n\n{what_it_means}\n\nEducation, not investment advice.\n"
WORDING_MD = ("# Wording\n- Never: should buy, should sell, guaranteed, safe, will rise.\n"
              "- Say 'fell 9.4% from its peak', not 'crashed'.\n- Spell out a term the first time.\n")


def make_sample_skills(root: Path) -> None:
    files = {
        "summarising-returns/SKILL.md": RETURNS_SKILL,
        "summarising-returns/scripts/returns.py": RETURNS_SCRIPT,
        "summarising-returns/references/METHODS.md": METHODS_MD,
        "formatting-client-notes/SKILL.md": NOTES_SKILL,
        "formatting-client-notes/assets/note-template.md": TEMPLATE_MD,
        "formatting-client-notes/references/WORDING.md": WORDING_MD,
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)


def make_broken_skills(root: Path) -> None:
    """Four folders that each break a different rule, for Part 2."""
    cases = {
        "PDF-Tools": "---\nname: PDF-Tools\ndescription: Reads PDF files. Use when a PDF is attached.\n---\nBody.\n",
        "pdf-reader": "---\nname: pdf-processing\ndescription: Reads PDF files. Use when a PDF is attached.\n---\nBody.\n",
        "long-winded": "---\nname: long-winded\ndescription: " + "Helps with documents. " * 60
                       + "\ncompatability: any\nmetadata:\n  version: 1.0\n---\nBody.\n",
        "late-start": "\n---\nname: late-start\ndescription: Front matter starts on line 2.\n---\nBody.\n",
    }
    for folder, text in cases.items():
        (root / folder).mkdir(parents=True)
        (root / folder / "SKILL.md").write_text(text)


# ------------------------------------------------------------ the loader
@dataclass
class Skill:
    name: str
    description: str
    root: Path
    meta: dict
    body: str                       # kept on disk in a real host; held here to count tokens
    files: list[str] = field(default_factory=list)


def parse_skill_md(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        raise ValueError("front matter must start on line 1 with ---")
    parts = text.split("---\n", 2)
    if len(parts) < 3:
        raise ValueError("front matter is not closed with ---")
    meta = yaml.safe_load(parts[1])
    if not isinstance(meta, dict):
        raise ValueError("front matter is not a YAML mapping")
    return meta, parts[2].strip()


def validate(meta: dict, body: str, folder: str) -> tuple[list[str], list[str]]:
    """Returns (errors, warnings). Errors are spec rules; warnings are spec advice."""
    err, warn = [], []
    name, desc = meta.get("name"), meta.get("description")
    if not isinstance(name, str) or not name:
        err.append("name: required")
    else:
        if len(name) > NAME_MAX:
            err.append(f"name: {len(name)} chars, limit {NAME_MAX}")
        if not NAME_RE.match(name):
            err.append("name: lowercase a-z, 0-9 and single hyphens only")
        if name != folder:
            err.append(f"name: '{name}' must equal the folder name '{folder}'")
    if not isinstance(desc, str) or not desc.strip():
        err.append("description: required")
    else:
        if len(desc) > DESC_MAX:
            err.append(f"description: {len(desc)} chars, limit {DESC_MAX}")
        if not re.search(r"\b(use when|use for|use this)\b", desc.lower()):
            warn.append("description: says what but not when ('Use when ...')")
    comp = meta.get("compatibility")
    if comp is not None and not (isinstance(comp, str) and 1 <= len(comp) <= COMPAT_MAX):
        err.append(f"compatibility: must be 1-{COMPAT_MAX} chars of text")
    md = meta.get("metadata")
    if md is not None and not (isinstance(md, dict) and all(isinstance(k, str) and isinstance(v, str)
                                                            for k, v in md.items())):
        err.append("metadata: must map string keys to string values (quote numbers)")
    if "allowed-tools" in meta and not isinstance(meta["allowed-tools"], str):
        err.append("allowed-tools: must be one space-separated string")
    for k in sorted(set(meta) - SPEC_FIELDS):
        warn.append(f"{k}: not a spec field (a client may ignore it)")
    if len(body.splitlines()) > BODY_MAX_LINES:
        warn.append(f"body: over {BODY_MAX_LINES} lines, move detail into references/")
    if tokens(body) > BODY_MAX_TOKENS:
        warn.append(f"body: about {tokens(body)} tokens, over the {BODY_MAX_TOKENS} recommended")
    return err, warn


def scan(root: Path) -> tuple[list[Skill], dict[str, tuple[list[str], list[str]]]]:
    """Find every <folder>/SKILL.md, parse it, validate it. Invalid skills are not loaded."""
    skills, report = [], {}
    for md in sorted(root.glob("*/SKILL.md")):
        folder = md.parent.name
        try:
            meta, body = parse_skill_md(md.read_text())
            err, warn = validate(meta, body, folder)
        except (ValueError, yaml.YAMLError) as e:
            err, warn, meta, body = [str(e)], [], {}, ""
        report[folder] = (err, warn)
        if not err:
            files = sorted(str(p.relative_to(md.parent)) for p in md.parent.rglob("*")
                           if p.is_file() and p.name != "SKILL.md")
            skills.append(Skill(meta["name"], " ".join(meta["description"].split()), md.parent, meta, body, files))
    return skills, report


def level1_block(skills: list[Skill]) -> str:
    """What every request pays for: one line per skill."""
    lines = ["# Available skills",
             "Each line is a skill: a folder of instructions for one kind of task. If a request",
             "matches a description, call load_skill(name) BEFORE you answer. If none matches, do not load one.",
             ""]
    lines += [f"- {s.name}: {s.description}" for s in skills]
    return "\n".join(lines)


class Picker:
    """Stand-in for the model's choice: nearest description, or None under the threshold."""
    def __init__(self, skills: list[Skill], min_score: float = 0.25):
        self.skills, self.min_score = skills, min_score
        self.emb = get_embedder()
        self.vecs = self.emb.encode([s.description for s in skills])

    def scores(self, request: str) -> list[tuple[str, float]]:
        q = self.emb.encode(request)
        return sorted(((s.name, round(float(v @ q), 3)) for s, v in zip(self.skills, self.vecs)),
                      key=lambda x: -x[1])

    def pick(self, request: str) -> Skill | None:
        name, score = self.scores(request)[0]
        return next(s for s in self.skills if s.name == name) if score >= self.min_score else None


def inside(skill: Skill, rel: str) -> Path:
    """Resolve a path and refuse anything that leaves the skill folder."""
    p = (skill.root / rel).resolve()
    if skill.root.resolve() not in p.parents:
        raise PermissionError(f"{rel} is outside the skill folder")
    return p


def run_script(skill: Skill, rel: str, args: list[str]) -> str:
    """Level 3, code: run it, return stdout (or the error text). The source is never read."""
    p = inside(skill, rel)
    r = subprocess.run([sys.executable, str(p), *args], capture_output=True, text=True,
                       timeout=20, cwd=skill.root)
    return r.stdout.strip() if r.returncode == 0 else f"error (exit {r.returncode}): {r.stderr.strip()}"


def read_file(skill: Skill, rel: str) -> str:
    """Level 3, documents: read one file the body pointed to."""
    return inside(skill, rel).read_text()


# ------------------------------------------------------------ demo parts
def part1(root: Path) -> list[Skill]:
    print("PART 1  scan", root.name + "/")
    skills, _ = scan(root)
    for s in skills:
        print(f"  {s.name}/  SKILL.md + {s.files}")
    return skills


def part2(tmp: Path, good: Path) -> None:
    print("\nPART 2  validate against the spec limits "
          f"(name <= {NAME_MAX}, description <= {DESC_MAX}, compatibility <= {COMPAT_MAX})")
    _, rep = scan(good)
    for folder, (err, warn) in rep.items():
        print(f"  {folder:<24} valid" + (f", {len(warn)} warning" if warn else ""))
    bad = tmp / "incoming"
    make_broken_skills(bad)
    loaded, rep = scan(bad)
    for folder, (err, warn) in rep.items():
        for e in err:
            print(f"  {folder:<24} ERROR {e}")
        for w in warn:
            print(f"  {'':<24} warn  {w}")
    print(f"  loaded from incoming/: {len(loaded)} of {len(rep)} (a skill with an error is not loaded)")


def part3(skills: list[Skill]) -> str:
    print("\nPART 3  the level-1 block (goes into the system prompt on every request)")
    block = level1_block(skills)
    for line in block.splitlines():
        print("  | " + (line if len(line) <= 96 else line[:93] + "..."))
    per = [tokens(f"- {s.name}: {s.description}") for s in skills]
    print(f"  {tokens(block)} tokens in all; per skill {per} (the spec's figure is about 100 each)")
    return block


def part4(skills: list[Skill]) -> Picker:
    print("\nPART 4  which skill does a request trigger?")
    picker = Picker(skills)
    for req in ("How did ALFA perform this year? I need return, volatility and drawdown.",
                "Draft a short client note from these three facts.",
                "What is the capital of France?"):
        chosen = picker.pick(req)
        print(f"  {req[:60]:<60} -> {chosen.name if chosen else 'none (answer without a skill)'}"
              f"  {picker.scores(req)}")
    vague = [Skill(s.name, "Helps with returns." if "returns" in s.name else s.description, s.root, s.meta, s.body)
             for s in skills]
    req = "How did ALFA perform this year? I need return, volatility and drawdown."
    got = Picker(vague).pick(req)
    print(f"  same first request, description cut to 'Helps with returns.' -> "
          f"{got.name if got else 'none: the skill is installed and never used'}")
    return picker


def part5(picker: Picker, work: Path) -> dict:
    print("\nPART 5  level 2 and level 3 for one request")
    req = "How did ALFA perform this year? I need return, volatility and drawdown."
    skill = picker.pick(req)
    print(f"  level 2: read {skill.name}/SKILL.md body, {len(skill.body.splitlines())} lines, "
          f"{tokens(skill.body)} tokens")
    step = next(l.strip() for l in skill.body.splitlines() if "python3 scripts/" in l)
    print(f"           the body says: {step}")
    prices = get_prices()                                    # the data the user 'attached'
    csv_path = work / "alfa.csv"
    j = prices.tickers.index("ALFA")
    csv_path.write_text("date,close\n" + "\n".join(
        f"{d},{c:.2f}" for d, c in zip(prices.dates[-253:], prices.close[-253:, j])) + "\n")
    out = run_script(skill, "scripts/returns.py", [str(csv_path)])
    src = read_file(skill, "scripts/returns.py")
    print(f"  level 3: run scripts/returns.py alfa.csv -> {out}")
    print(f"           script source {tokens(src)} tokens stayed on disk; its output cost {tokens(out)} tokens")
    short = work / "short.csv"
    short.write_text("date,close\n2026-12-17,10\n2026-12-18,11\n")
    print(f"           bad input -> {run_script(skill, 'scripts/returns.py', [str(short)])}")
    ref = read_file(skill, "references/METHODS.md")
    print(f"           references/METHODS.md read only if asked 'how is drawdown defined': {tokens(ref)} tokens")
    try:
        read_file(skill, "../formatting-client-notes/SKILL.md")
    except PermissionError as e:
        print(f"           path check: {e}")
    return {"skill": skill, "out": out, "src": src, "ref": ref}


def part6(skills: list[Skill], block: str, used: dict) -> None:
    print("\nPART 6  the token bill")
    everything = sum(tokens(s.body) + sum(tokens((s.root / f).read_text()) for f in s.files) for s in skills)
    l1, l2 = tokens(block), tokens(used["skill"].body)
    l3 = tokens(used["out"])
    print(f"  {'level':<34}{'when':<26}tokens")
    print(f"  {'1 metadata, all ' + str(len(skills)) + ' skills':<34}{'every request':<26}{l1}")
    print(f"  {'2 body of ' + used['skill'].name:<34}{'this request matched':<26}{l2}")
    print(f"  {'3 script output':<34}{'step 2 ran the script':<26}{l3}")
    print(f"  {'3 METHODS.md':<34}{'not asked, not read':<26}0")
    print(f"  progressive disclosure, this request : {l1 + l2 + l3} tokens")
    print(f"  a request that triggers no skill     : {l1} tokens")
    print(f"  everything pasted into the prompt    : {everything} tokens on every request")
    n = 50
    per = round(sum(tokens(f'- {s.name}: {s.description}') for s in skills) / len(skills))
    full = round(everything / len(skills))
    print(f"  scaled to {n} skills of this size: level 1 is about {n * per} tokens; "
          f"all-in would be about {n * full}")


def part7(skills: list[Skill], block: str, picker: Picker, work: Path) -> None:
    print("\nPART 7  inside an agent loop")
    by_name = {s.name: s for s in skills}

    @tool
    def load_skill(name: str) -> str:
        """Read the instructions (SKILL.md body) of one skill from the list in the system prompt."""
        return by_name[name].body if name in by_name else f"error: no skill named {name}"

    @tool
    def run_skill_script(skill: str, script: str, arg: str) -> str:
        """Run a script that a loaded skill's instructions name. Returns what it printed."""
        return run_script(by_name[skill], script, [str(work / arg)])   # user files live in work/

    def brain(messages):                                     # the model's three turns, scripted
        obs = [m["content"] for m in messages if m["role"] == "tool"]
        req = next(m["content"] for m in messages if m["role"] == "user")
        if not obs:
            s = picker.pick(req)                             # reads descriptions, decides to load
            return {"tool": "load_skill", "args": {"name": s.name}} if s else "No skill needed: Paris."
        if len(obs) == 1:                                    # the body told it which script to run
            return {"tool": "run_skill_script", "args": {"skill": "summarising-returns",
                                                         "script": "scripts/returns.py", "arg": "alfa.csv"}}
        r = json.loads(obs[-1])
        return (f"Over {r['rows']} closes ({r['first']} to {r['last']}) ALFA returned {r['return_pct']}%, "
                f"with volatility {r['vol_pct']}% a year and a deepest fall of {abs(r['max_drawdown_pct'])}%. "
                "Education, not investment advice.")

    system = "You are a careful assistant for a small investment team.\n\n" + block
    agent = Agent("assistant", system, [load_skill, run_skill_script], llm=ScriptedLLM([brain]))
    res = agent.run("How did ALFA perform this year: return, volatility, drawdown? Closes are in alfa.csv.")
    for i, st in enumerate(res.steps, 1):
        print(f"    {i}. {st.kind:<5} {' '.join(str(st.detail).split())[:92]}")
    print("  answer:", res.output)
    res = agent.run("What is the capital of France?")
    print(f"  second request: {res.output!r} in {len(res.steps)} step, no skill loaded")


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        root, work = tmp / "skills", tmp / "work"
        work.mkdir()
        make_sample_skills(root)
        skills = part1(root)
        part2(tmp, root)
        block = part3(skills)
        picker = part4(skills)
        used = part5(picker, work)
        part6(skills, block, used)
        part7(skills, block, picker, work)
    print("\nToken counts are estimates (characters / 4). Education, not investment advice.")


if __name__ == "__main__":
    main()
