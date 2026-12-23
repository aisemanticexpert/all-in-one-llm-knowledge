"""Chapter 39 - The mentor writes skills for the student.

What it teaches
  Some lessons are procedures ("annual volatility = daily volatility x sqrt(252)").
  A rule in the prompt is a weak place for a procedure. A SKILL is a better one:
  a folder with SKILL.md (when to use it, the steps) and a script that does the maths.

  The loop in this file:
    1. the student answers tasks; the mentor grades each answer against its own
    2. the mentor counts failures per task family
    3. at FAILS_BEFORE_SKILL failures the mentor writes a skill folder, checks the
       front matter, tests the script on the cases the student got wrong, and only
       then adds it to the student's library
    4. next time the student finds the skill BY ITS DESCRIPTION, reads the body,
       runs the script, and passes
    5. a task worded in a new way misses the skill; the mentor tunes the description

Run:  python3 -m chapters.ch39_mentor_writes_skills

Everything runs offline. The student and the mentor are plain Python here, so you can
see the mechanism; in a real system both are agents and the mentor's model writes the
SKILL.md text and the script. Skills are written to a temporary folder and their
scripts run in a separate Python process (still sandbox and review third-party skills).

Experiment
  - set FAILS_BEFORE_SKILL = 1 (eager mentor) or 3 (patient mentor)
  - raise MATCH to 0.5 and watch skills stop triggering
  - delete the "Use when ..." sentence from a description and rerun
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

from common.embeddings import cosine, get_embedder

FAILS_BEFORE_SKILL = 2      # a single failure can be noise; two on one family is a pattern
MATCH = 0.22                # minimum cosine(task, description) to load a skill
EMB = get_embedder()


# ------------------------------------------------------------ the mentor's knowledge
def ref_annual_vol(daily_vol: float) -> float:
    return round(daily_vol * math.sqrt(252), 4)


def ref_max_drawdown(prices: list[float]) -> float:
    peak, worst = prices[0], 0.0
    for p in prices:
        peak = max(peak, p)
        worst = min(worst, p / peak - 1)
    return round(worst, 4)


def ref_position_size(risk: float, entry: float, stop: float) -> float:
    return float(math.floor(risk / (entry - stop)))


def ref_simple_return(start: float, end: float) -> float:
    return round(end / start - 1, 4)


REFERENCE = {"annual-volatility": ref_annual_vol, "max-drawdown": ref_max_drawdown,
             "position-size": ref_position_size, "simple-return": ref_simple_return}

# What the mentor would write as a skill for each family: description + steps + script.
# In a real system the mentor's LLM writes these three strings from the failed transcripts.
SKILL_DRAFTS = {
    "annual-volatility": {
        "description": "Convert daily volatility to annual volatility with the square-root-of-time rule. "
                       "Use when a task asks to annualise volatility or for yearly volatility.",
        "steps": "1. Take the daily volatility (standard deviation of daily returns).\n"
                 "2. Multiply by sqrt(252), not by 252: variance grows with time, volatility with its root.\n"
                 "3. Run scripts/run.py with {\"daily_vol\": x}. Report 4 decimals.",
        "script": "import json, math, sys\na = json.loads(sys.argv[1])\n"
                  "print(json.dumps(round(a['daily_vol'] * math.sqrt(252), 4)))\n"},
    "max-drawdown": {
        "description": "Compute the maximum drawdown of a price series: the largest fall from a running peak. "
                       "Use when a task asks for max drawdown or worst peak-to-trough loss.",
        "steps": "1. Walk the prices in time order and keep the highest price seen so far (the peak).\n"
                 "2. At each step compute price / peak - 1; the most negative value is the answer.\n"
                 "3. Run scripts/run.py with {\"prices\": [...]}. Do not use min/max of the whole list.",
        "script": "import json, sys\na = json.loads(sys.argv[1])\npeak, worst = a['prices'][0], 0.0\n"
                  "for p in a['prices']:\n    peak = max(peak, p)\n    worst = min(worst, p / peak - 1)\n"
                  "print(json.dumps(round(worst, 4)))\n"},
    "position-size": {
        "description": "Size a position from a fixed risk budget in currency, an entry price and a stop price. "
                       "Use when a task asks how many shares to hold for a given risk and stop.",
        "steps": "1. Risk per share = entry - stop (the loss if the stop is hit).\n"
                 "2. Shares = floor(risk budget / risk per share). Round down, never up.\n"
                 "3. Run scripts/run.py with {\"risk\": r, \"entry\": e, \"stop\": s}.",
        "script": "import json, math, sys\na = json.loads(sys.argv[1])\n"
                  "print(json.dumps(float(math.floor(a['risk'] / (a['entry'] - a['stop'])))))\n"},
}

TASKS = [   # (family, wording, arguments). Education only: these are arithmetic drills, not advice.
    ("simple-return", "What is the simple return of ALFA from 100 to 104", {"start": 100, "end": 104}),
    ("annual-volatility", "Annualise the daily volatility of ALFA, 0.012", {"daily_vol": 0.012}),
    ("max-drawdown", "Max drawdown of GOLD for these prices", {"prices": [100, 120, 90, 110, 80, 130]}),
    ("annual-volatility", "Annualise the daily volatility of BOND, 0.004", {"daily_vol": 0.004}),
    ("position-size", "How many shares of BANK for risk 500, entry 50, stop 48", {"risk": 500, "entry": 50, "stop": 48}),
    ("annual-volatility", "Annualise the daily volatility of MKT, 0.009", {"daily_vol": 0.009}),
    ("max-drawdown", "Max drawdown of BANK for these prices", {"prices": [50, 40, 60, 48, 55]}),
    ("max-drawdown", "Max drawdown of ALFA for these prices", {"prices": [10, 12, 9, 15, 12]}),
    ("position-size", "How many shares of GOLD for risk 300, entry 20, stop 18.5", {"risk": 300, "entry": 20, "stop": 18.5}),
    ("simple-return", "What is the simple return of BOND from 80 to 78", {"start": 80, "end": 78}),
    ("position-size", "How many shares of ALFA for risk 400, entry 100, stop 96", {"risk": 400, "entry": 100, "stop": 96}),
    ("annual-volatility", "Annualise the daily volatility of GOLD, 0.015", {"daily_vol": 0.015}),
    ("annual-volatility", "Yearly swing of BANK given a daily swing of 0.02", {"daily_vol": 0.02}),
    ("annual-volatility", "Yearly swing of ALFA given a daily swing of 0.011", {"daily_vol": 0.011}),
    ("annual-volatility", "Yearly swing of MKT given a daily swing of 0.008", {"daily_vol": 0.008}),
    ("max-drawdown", "Max drawdown of MKT for these prices", {"prices": [200, 180, 210, 150, 190]}),
]


# ------------------------------------------------------------ the student
def naive_answer(family: str, a: dict) -> float:
    """What the junior does with no skill: plausible, quick, and wrong for three families."""
    if family == "annual-volatility":
        return round(a["daily_vol"] * 252, 4)                    # scales like a return, not like a volatility
    if family == "max-drawdown":
        return round(min(a["prices"]) / max(a["prices"]) - 1, 4)  # ignores the order of the prices
    if family == "position-size":
        return float(math.floor(a["risk"] / a["entry"]))         # forgets the stop
    return round(a["end"] / a["start"] - 1, 4)


class Library:
    """The student's skill folder. Level 1 = name + description (always in view)."""

    def __init__(self, root: Path):
        self.root, self.uses = root, {}

    def index(self) -> list[dict]:
        out = []
        for md in sorted(self.root.glob("*/SKILL.md")):
            out.append({**front_matter(md.read_text()), "path": md.parent})
        return out

    def find(self, task: str) -> tuple[dict | None, float]:
        scored = [(cosine(EMB.encode(task), EMB.encode(s["description"])), s) for s in self.index()]
        if not scored:
            return None, 0.0
        score, best = max(scored, key=lambda x: x[0])
        return (best if score >= MATCH else None), score


def front_matter(text: str) -> dict:
    return yaml.safe_load(text.split("---")[1])


def run_skill(skill: dict, args: dict) -> float:
    """Level 3: execute the bundled script in its own process and read its JSON answer."""
    out = subprocess.run([sys.executable, str(skill["path"] / "scripts" / "run.py"), json.dumps(args)],
                         capture_output=True, text=True, timeout=20, check=True)
    return json.loads(out.stdout)


def student(lib: Library, family: str, task: str, args: dict) -> tuple[float, str, float]:
    skill, score = lib.find(task)
    if skill is None:
        return naive_answer(family, args), "-", score
    lib.uses[skill["name"]] = lib.uses.get(skill["name"], 0) + 1
    try:
        return run_skill(skill, args), skill["name"], score
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        # The wrong skill was retrieved (its script rejects these arguments): fall back.
        return naive_answer(family, args), skill["name"] + " (wrong)", score


# ------------------------------------------------------------ the mentor
def validate(folder: Path) -> list[str]:
    """The Agent Skills naming rules that matter most (the real checker: skills-ref validate)."""
    fm, errs = front_matter((folder / "SKILL.md").read_text()), []
    name, desc = str(fm.get("name", "")), str(fm.get("description", ""))
    if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) or len(name) > 64:
        errs.append("name must be lowercase letters, digits and hyphens, at most 64 characters")
    if name != folder.name:
        errs.append("name must equal the folder name")
    if not 0 < len(desc) <= 1024:
        errs.append("description must be 1 to 1024 characters")
    return errs


def write_skill(staging: Path, family: str, version: int = 1, extra: str = "") -> Path:
    d = SKILL_DRAFTS[family]
    folder = staging / family
    (folder / "scripts").mkdir(parents=True, exist_ok=True)
    meta = {"name": family, "description": d["description"] + extra,
            "metadata": {"author": "mentor", "version": str(version)}}
    body = f"# {family.replace('-', ' ').title()}\n\n## Steps\n{d['steps']}\n\n## Check\nCompare with one hand-worked case.\n"
    (folder / "SKILL.md").write_text("---\n" + yaml.safe_dump(meta, sort_keys=False, width=1000) + "---\n\n" + body)
    (folder / "scripts" / "run.py").write_text(d["script"])
    return folder


def mentor_publish(lib: Library, family: str, failed_cases: list[dict], version: int = 1, extra: str = "") -> str:
    """Write the skill next to the library, gate it, then move it in. A bad skill never lands."""
    staging = Path(tempfile.mkdtemp())
    folder = write_skill(staging, family, version, extra)
    errs = validate(folder)
    skill = {"path": folder}
    passed = sum(run_skill(skill, c) == REFERENCE[family](**c) for c in failed_cases)
    if errs or passed < len(failed_cases):
        return f"skill {family} REJECTED: {errs or 'script fails the mentor cases'}"
    target = lib.root / family
    if target.exists():
        for f in sorted(target.rglob("*"), reverse=True):
            f.unlink() if f.is_file() else f.rmdir()
        target.rmdir()
    folder.rename(target)
    return f"mentor wrote skill '{family}' v{version}: front matter valid, {passed}/{len(failed_cases)} failed cases now pass"


# ------------------------------------------------------------ the run
def main():
    lib = Library(Path(tempfile.mkdtemp(prefix="student_skills_")))
    failures: dict[str, list[dict]] = {}
    misses: dict[str, list[str]] = {}
    results: dict[str, list[bool]] = {}
    print(f"student skill library: {lib.root}  (empty)\n")
    print(f"{'#':>2} {'family':<18}{'skill used':<19}{'match':>5} {'answer':>9} {'mentor':>9}  result")
    for i, (family, task, args) in enumerate(TASKS, 1):
        answer, used, score = student(lib, family, task, args)
        truth = REFERENCE[family](**args)
        ok = answer == truth
        results.setdefault(family, []).append(ok)
        print(f"{i:>2} {family:<18}{used:<19}{score:>5.2f} {answer:>9} {truth:>9}  {'pass' if ok else 'FAIL'}")
        if ok:
            continue
        failures.setdefault(family, []).append(args)
        have = any(s["name"] == family for s in lib.index())
        if have:
            # The skill exists but was not retrieved: the description is the bug, not the script.
            misses.setdefault(family, []).append(task)
            if len(misses[family]) >= FAILS_BEFORE_SKILL:
                # Tune the trigger: add the missed wording, with the ticker and the number taken out.
                phrase = re.sub(r"\b[A-Z]{3,4}\b", "a ticker", misses[family][0])
                phrase = re.sub(r"( of)? [\d.]+$", "", phrase).lower()
                print("   ->", mentor_publish(lib, family, failures[family], version=2,
                                              extra=f" Also use for: {phrase}."),
                      f"\n      description tuned, added: 'Also use for: {phrase}.'")
        elif len(failures[family]) >= FAILS_BEFORE_SKILL:
            print("   ->", mentor_publish(lib, family, failures[family]))

    print("\nPass rate per family, in order of arrival")
    for family, r in results.items():
        marks = "".join("P" if x else "F" for x in r)
        print(f"  {family:<18} {marks:<8} {sum(r)}/{len(r)}")

    print("\nLibrary after the run (level 1: what the student always sees)")
    for s in lib.index():
        print(f"  {s['name']:<18} v{s['metadata']['version']}  used {lib.uses.get(s['name'], 0)}x  | {s['description'][:58]}...")
    one = lib.index()[0]
    print(f"\nFiles of one skill: {sorted(str(p.relative_to(lib.root)) for p in one['path'].rglob('*') if p.is_file())}")
    print("\nSKILL.md as the mentor wrote it:\n")
    print((one["path"] / "SKILL.md").read_text())
    print("No skill was written for simple-return: the student never failed it.")


if __name__ == "__main__":
    main()
