"""Chapter 43 - The Academy: a specialist mentor raises a junior agent, end to end.

What it teaches
  Every stage of Part G wired into one program, with a score after each stage:

    baseline -> demonstrations -> curriculum with fading hints -> reflection into a
    playbook -> the mentor writes a skill -> held-out exam -> promote or roll back ->
    the graduate works alone and escalates what it is unsure about.

  Four roles, four different jobs:
    Mentor     the specialist. Demonstrates, sets practice, grades practice, coaches.
    Student    the junior. Its "mind" is a versioned bundle of text and files:
               instructions, examples, playbook rules, skills. No weights change.
    Examiner   independent grader with its own answer key. It never coaches.
    Registrar  keeps every bundle version, promotes, rolls back.

  Task family: triage a claim note into category + urgency + next action.

Run:  python3 -m chapters.ch43_academy          (FAST=1 prints the short form)

What is real here and what is a stand-in
  - Every score is computed, nothing is typed in. The exam set is never used for coaching.
  - The student is a deterministic junior "model" (class Student): it has no knowledge of
    claims, and it answers ONLY from its bundle. That is why a better bundle gives a
    better score, and why the improvement is measured and repeatable.
  - The mentor is a rule-based specialist with one wrong belief built in on purpose
    (it treats every theft as urgent). With real models you would replace Student.answer
    and Mentor.solve by model calls that receive render(bundle) as the system message.
  - Tokens are counted as words in the text each role reads and writes. Rough, but it
    shows where the bill goes.

Experiment
  - Set MENTOR_GRADES_EXAM = True: the student "graduates" with a higher mark.
  - Change PASS_MARK, or remove the regression check in Registrar.gate().
  - Add a demo to DEMOS and watch which playbook rules are no longer written.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

FAST = os.environ.get("FAST") == "1"
MENTOR_GRADES_EXAM = False          # True = let the mentor mark the final exam (do not)
PASS_MARK = 0.85                    # solo score needed to leave a curriculum level
MARGIN = 0.02                       # a candidate must beat the current version by this
FIELDS = ("category", "urgency", "action")
OPTIONS = {"category": ["auto", "property", "injury", "theft"],
           "urgency": ["normal", "high"],
           "action": ["assign_adjuster", "request_documents", "senior_review",
                      "send_emergency_vendor", "refer_siu"]}
# When two cues disagree, the higher number wins (theft beats auto, fraud referral beats all).
PRIO = {"property": 1, "auto": 2, "injury": 3, "theft": 4, "normal": 0, "high": 1,
        "assign_adjuster": 0, "request_documents": 1, "senior_review": 2,
        "send_emergency_vendor": 3, "refer_siu": 4}
STOP = set("a the of on in at by to from after is was his her and with no not yet this".split())

# ---------------------------------------------------------------- the task family
# A note = one event phrase + zero or more modifiers. The answer key comes from the
# pieces the note was built from, so it does not depend on the mentor.
EVENTS = {
    "a1": ("auto", "rear-ended at a traffic light, bumper crushed"),
    "a2": ("auto", "hail dented the hood of the sedan"),
    "a3": ("auto", "side mirror clipped by a passing van"),
    "a4": ("auto", "windshield cracked by a stone on the motorway"),
    "p1": ("property", "kitchen pipe burst under the sink"),
    "p2": ("property", "tree fell on the roof during the storm"),
    "p3": ("property", "basement flooded after heavy rain"),
    "p4": ("property", "garden fence blown down by wind"),
    "i1": ("injury", "customer slipped on a wet floor in the shop"),
    "i2": ("injury", "worker cut a hand on the saw"),
    "i3": ("injury", "visitor fell down the stairs"),
    "i4": ("injury", "courier strained his back lifting a crate"),
    "t1": ("theft", "laptop stolen from the office"),
    "t2": ("theft", "bicycle taken from the porch overnight"),
    "t3": ("theft", "jewellery missing after a break-in"),
    "t4": ("theft", "tools stolen from a locked van"),
}
MODS = {  # key: (text, urgency or None, action or None)
    "hosp": ("claimant taken to hospital", "high", None),
    "unliv": ("the home cannot be lived in", "high", None),
    "leak": ("water is still leaking", "high", "send_emergency_vendor"),
    "docs": ("no police report yet", None, "request_documents"),
    "photo": ("photos not received", None, "request_documents"),
    "siu": ("policy started four days ago", None, "refer_siu"),
    "calm": ("no one hurt", None, None),
}
LARGE_LOSS = 25_000


def mk(event: str, *mods: str, amount: int | None = None) -> dict:
    """Build one case: the note text plus the answer key (gold)."""
    cat, text = EVENTS[event]
    parts, urgency, action = [text], "normal", "assign_adjuster"
    for m in mods:
        mtext, u, a = MODS[m]
        parts.append(mtext)
        if u:
            urgency = "high"
        if a and PRIO[a] > PRIO[action]:
            action = a
    if amount is not None:
        parts.append(f"repair estimate ${amount:,}")
        if amount >= LARGE_LOSS and PRIO["senior_review"] > PRIO[action]:
            action = "senior_review"
    return {"note": ". ".join(parts) + ".", "gold": {"category": cat, "urgency": urgency, "action": action}}


DEMOS = [mk("a1"), mk("p1"), mk("i1"), mk("t1"), mk("p3", "leak"), mk("i2", "hosp")]
LEVELS = {  # the curriculum, easy to hard. hints = which fields the mentor whispers.
    1: {"hints": FIELDS, "cases": [mk("a2"), mk("a3"), mk("p2"), mk("p3"), mk("i3"), mk("i2"),
                                   mk("t2"), mk("t3")]},
    2: {"hints": ("category",), "cases": [
        mk("i3", "hosp"), mk("p2", "unliv"), mk("p1", "leak"), mk("t2", "docs"), mk("a2", "siu"),
        mk("p2", amount=31_500), mk("a3", amount=4_200), mk("a1", "calm")]},
    3: {"hints": (), "cases": [
        mk("t4"), mk("t3", "siu", "docs"), mk("p1", "leak", amount=40_000),
        mk("i1", "hosp", "docs"), mk("a2", "docs", amount=27_000), mk("p3", "unliv", "siu"),
        mk("a3", "calm", amount=12_000), mk("i3", "hosp", amount=26_500)]},
}
PRACTICE = [c for lv in LEVELS.values() for c in lv["cases"]]
EXAM = [  # held out: the mentor and the student never see these before the exam
    mk("a1", "docs"), mk("a2", "calm"), mk("a3", "siu"), mk("a4"), mk("a4", amount=28_000),
    mk("p1", "unliv"), mk("p2", "leak"), mk("p3", amount=9_000), mk("p4"), mk("p4", "photo"),
    mk("i1", "hosp"), mk("i2", "docs"), mk("i3", amount=52_000), mk("i4", "hosp"), mk("i4"),
    mk("t1"), mk("t2", "docs"), mk("t3"), mk("t4", "siu"), mk("t1", "photo"),
    mk("p1", "leak", "siu"), mk("a2", "hosp", amount=33_000), mk("t2"), mk("i1", "calm"),
]
REGRESSION = [  # plain cases that must keep working after every change
    mk("a1"), mk("p1"), mk("i1"), mk("t1", "calm"), mk("a1", "calm"), mk("p1", "calm"),
    mk("i1", "calm"), mk("p3", "leak"), mk("i2", "hosp"), mk("a1", amount=3_000),
]
NEW_CASES = [  # life after graduation
    mk("a2", "docs"), mk("p2", amount=30_000), mk("i3", "hosp"), mk("t3", "siu"),
    mk("p1", "leak"), mk("a4", "calm"), mk("i4"), mk("p4", amount=1_200),
    {"note": "drone crashed into a greenhouse. no one hurt.",
     "gold": {"category": "property", "urgency": "normal", "action": "assign_adjuster"}},
    {"note": "dog bit a neighbour. claimant taken to hospital.",
     "gold": {"category": "injury", "urgency": "high", "action": "assign_adjuster"}},
]


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z][a-z-]+", text.lower())) - STOP


class Meter:
    """Counts words read and written per role: a stand-in for a token bill."""

    def __init__(self):
        self.count = {"student": 0, "mentor": 0, "examiner": 0}

    def add(self, who: str, *texts) -> None:
        self.count[who] += sum(len(str(t).split()) for t in texts)

    def snapshot(self) -> dict:
        return dict(self.count)


METER = Meter()


# ---------------------------------------------------------------- the student's mind
@dataclass
class Bundle:
    """Everything the student knows. Text and files only: this is what 'training' edits."""
    instructions: str
    examples: list[dict] = field(default_factory=list)      # [{note, answer}]
    playbook: list[dict] = field(default_factory=list)      # [{cue, field, value, prio}]
    skills: list[dict] = field(default_factory=list)        # [{name, description, path}]

    def render(self) -> str:
        """The system message a real model would receive."""
        out = [self.instructions]
        if self.playbook:
            out.append("Playbook (a rule beats an example):")
            out += [f"- if the note says '{r['cue']}': {r['field']} = {r['value']}" if r["cue"]
                    else f"- unless a rule below fires: {r['field']} = {r['value']}" for r in self.playbook]
        if self.skills:
            out.append("Skills (open the folder when the description fits):")
            out += [f"- {s['name']}: {s['description']}" for s in self.skills]
        for e in self.examples:
            out.append(f"Example: {e['note']} -> {json.dumps(e['answer'])}")
        return "\n".join(out)

    def size(self) -> int:
        return len(self.render().split())

    def digest(self) -> str:
        return hashlib.sha256(self.render().encode()).hexdigest()[:8]

    def summary(self) -> str:
        return f"{len(self.examples)} examples, {len(self.playbook)} rules, {len(self.skills)} skills"


BASE_INSTRUCTIONS = (
    "You triage claim notes. Reply with three fields.\n"
    "category: auto, property, injury or theft\n"
    "urgency: normal or high\n"
    "action: assign_adjuster, request_documents, senior_review, send_emergency_vendor or refer_siu")


class Student:
    """A junior with no knowledge of claims. Its answer is a function of bundle + note:
    1 defaults (first option listed), 2 copy the nearest example, 3 playbook rules,
    4 skills. When rules and skills disagree, the higher priority wins."""

    def __init__(self, bundle: Bundle):
        self.bundle = bundle

    def answer(self, note: str, hints: list[dict] | None = None) -> dict:
        b, text, q = self.bundle, note.lower(), words(note)
        METER.add("student", b.render(), note, hints or "")
        ans = {f: OPTIONS[f][0] for f in FIELDS}                     # 1 defaults
        support = [c for c in OPTIONS["category"] if c in q]
        if support:
            ans["category"] = support[0]
        best, shared = None, 1
        for e in b.examples:                                         # 2 imitation
            n = len(q & words(e["note"]))
            if n > shared:
                best, shared = e, n
        if best:
            ans.update(best["answer"])
            support.append("example")
        votes: dict[str, tuple[int, str]] = {}
        for r in list(b.playbook) + list(hints or []):               # 3 playbook (+ hints)
            if r["cue"] in text and r["prio"] >= votes.get(r["field"], (-1, ""))[0]:
                votes[r["field"]] = (r["prio"], r["value"])
                if r["field"] == "category" and r["cue"]:
                    support.append("rule")
        for s in b.skills:                                           # 4 skills
            triggers = re.findall(r'"([^"]+)"', s["description"])
            if any(t in note for t in triggers):
                scope: dict = {}
                exec(Path(s["path"], "scripts", "check.py").read_text(), scope)   # noqa: S102
                for f, value, prio in scope["run"](note):
                    if prio >= votes.get(f, (-1, ""))[0]:
                        votes[f] = (prio, value)
        ans.update({f: v for f, (_, v) in votes.items()})
        ans["confident"] = bool(support)        # nothing backed the category = a guess
        METER.add("student", json.dumps(ans))
        return ans


# ---------------------------------------------------------------- the mentor
CUES = {  # the specialist's knowledge: cue phrase -> (field, value)
    "bumper": ("category", "auto"), "sedan": ("category", "auto"), "van": ("category", "auto"),
    "windshield": ("category", "auto"), "pipe": ("category", "property"),
    "roof": ("category", "property"), "basement": ("category", "property"),
    "fence": ("category", "property"), "slipped": ("category", "injury"),
    "cut a hand": ("category", "injury"), "fell down": ("category", "injury"),
    "strained": ("category", "injury"), "stolen": ("category", "theft"),
    "taken from": ("category", "theft"), "break-in": ("category", "theft"),
    "hospital": ("urgency", "high"), "cannot be lived in": ("urgency", "high"),
    "still leaking": ("urgency", "high"),
    "no police report": ("action", "request_documents"),
    "photos not received": ("action", "request_documents"),
    "policy started": ("action", "refer_siu"),
}
LEAK_ACTION = ("still leaking", "action", "send_emergency_vendor")

SKILL_MD = '''---
name: large-loss-check
description: Use when a claim note states a money amount ("$"). Decides whether the loss is large enough to need senior review.
---
# Large loss check
1. Run scripts/check.py on the note. It reads the amount after the "$" sign.
2. If the amount is at or above the limit, set action = senior_review.
3. A fraud referral or an emergency vendor still wins over senior review.
'''
SKILL_PY = '''import re
LIMIT = 25000

def run(note):
    """Return [(field, value, priority)] for the student to merge."""
    m = re.search(r"\\$([\\d,]+)", note)
    if not m:
        return []
    amount = int(m.group(1).replace(",", ""))
    return [("action", "senior_review", 2)] if amount >= LIMIT else []
'''


class Mentor:
    """The specialist. solve() returns an answer AND the cue behind each field, so the
    mentor can later explain a correction in words the student can store."""

    def solve(self, note: str) -> tuple[dict, dict]:
        text = note.lower()
        ans = {f: OPTIONS[f][0] for f in FIELDS}
        why: dict[str, str | None] = {f: None for f in FIELDS}
        found = [(c, f, v) for c, (f, v) in CUES.items() if c in text]
        if LEAK_ACTION[0] in text:
            found.append(LEAK_ACTION)
        for cue, f, v in found:
            if why[f] is None or PRIO[v] > PRIO[ans[f]]:
                ans[f], why[f] = v, cue
        m = re.search(r"\$([\d,]+)", note)
        if m and int(m.group(1).replace(",", "")) >= LARGE_LOSS and PRIO[ans["action"]] < 2:
            ans["action"], why["action"] = "senior_review", "PROCEDURE:amount"
        if ans["category"] == "theft":           # the mentor's wrong belief, on purpose
            ans["urgency"], why["urgency"] = "high", why["category"]
        METER.add("mentor", note, json.dumps(ans))
        return ans, why

    def demonstrate(self, cases: list[dict]) -> list[dict]:
        return [{"note": c["note"], "answer": self.solve(c["note"])[0]} for c in cases]

    def hints(self, note: str, which: tuple) -> list[dict]:
        """Scaffolding for one attempt: the mentor whispers the rule for some fields."""
        ans, why = self.solve(note)
        return [{"cue": why[f], "field": f, "value": ans[f], "prio": PRIO[ans[f]]}
                for f in which if why[f] and not why[f].startswith("PROCEDURE")]

    def grade(self, note: str, got: dict) -> tuple[float, list[str]]:
        """Rubric: one third of a mark per field, against the MENTOR's own answer."""
        want, _ = self.solve(note)
        wrong = [f for f in FIELDS if got[f] != want[f]]
        METER.add("mentor", json.dumps(got), wrong)
        return 1 - len(wrong) / len(FIELDS), wrong

    def reflect(self, note: str, wrong: list[str], bundle: Bundle, procedures: list[str]) -> list[dict]:
        """Turn one graded mistake into playbook rules (the ACE reflector + curator in one).
        A reason that is a calculation cannot be a word rule: it is logged for a skill."""
        want, why = self.solve(note)
        new = []
        for f in wrong:
            reason = why[f]
            if reason and reason.startswith("PROCEDURE"):
                if note not in procedures:
                    procedures.append(note)
                continue
            rule = {"cue": reason or "", "field": f, "value": want[f], "prio": PRIO[want[f]] if reason else -1}
            if rule not in bundle.playbook and rule not in new:      # curator: no duplicates
                new.append(rule)
        METER.add("mentor", json.dumps(new))
        return new

    def write_skill(self, folder: Path) -> dict:
        """A real mentor model would write these two files; here they are prepared text."""
        root = folder / "large-loss-check"
        (root / "scripts").mkdir(parents=True, exist_ok=True)
        (root / "SKILL.md").write_text(SKILL_MD)
        (root / "scripts" / "check.py").write_text(SKILL_PY)
        METER.add("mentor", SKILL_MD, SKILL_PY)
        desc = re.search(r"description: (.*)", SKILL_MD).group(1)
        return {"name": "large-loss-check", "description": desc, "path": str(root)}


# ---------------------------------------------------------------- examiner and registrar
class Examiner:
    """Independent: holds its own answer key, grades by code, never coaches the student."""

    def score(self, student: Student, cases: list[dict]) -> tuple[float, list[dict]]:
        total, misses = 0.0, []
        for c in cases:
            got = student.answer(c["note"])
            wrong = [f for f in FIELDS if got[f] != c["gold"][f]]
            METER.add("examiner", c["note"], json.dumps(got))
            total += 1 - len(wrong) / len(FIELDS)
            if wrong:
                misses.append({"note": c["note"], "wrong": wrong, "got": {f: got[f] for f in wrong}})
        return total / len(cases), misses


class Registrar:
    """Version store with a promotion gate. 'current' is what production serves."""

    def __init__(self, examiner: Examiner):
        self.examiner, self.versions, self.current = examiner, [], None

    def enrol(self, bundle: Bundle, note: str) -> dict:
        v = {"id": f"v{len(self.versions)}", "bundle": copy.deepcopy(bundle), "hash": bundle.digest(),
             "note": note, "status": "candidate"}
        self.versions.append(v)
        return v

    def gate(self, cand: dict) -> bool:
        """Promote only if the candidate beats the current version on the held-out exam
        AND is no worse on the regression set. Otherwise keep the current version."""
        cand["exam"], cand["misses"] = self.examiner.score(Student(cand["bundle"]), EXAM)
        cand["regression"], _ = self.examiner.score(Student(cand["bundle"]), REGRESSION)
        cur = self.current
        ok = cur is None or (cand["exam"] > cur["exam"] + MARGIN and cand["regression"] >= cur["regression"])
        cand["status"] = "promoted" if ok else "rolled back"
        if ok:
            if cur:
                cur["status"] = "retired"
            self.current = cand
        return ok


# ---------------------------------------------------------------- the school year
def practice_score(mentor: Mentor, bundle: Bundle) -> float:
    """Solo score on all practice cases, marked by the mentor."""
    s = Student(bundle)
    return sum(mentor.grade(c["note"], s.answer(c["note"]))[0] for c in PRACTICE) / len(PRACTICE)


def card(stage: str, mentor: Mentor, bundle: Bundle, before: dict, changed: str) -> None:
    spent = {k: METER.count[k] - before[k] for k in before}
    score = practice_score(mentor, bundle)
    print(f"  REPORT CARD  {stage:<22} practice {score:.2f} | bundle {bundle.size():>3} tok "
          f"({bundle.summary()})")
    print(f"               changed: {changed} | spent: student {spent['student']:,} tok, "
          f"mentor {spent['mentor']:,} tok")


def say(title: str) -> None:
    print(f"\n=== {title} " + "=" * max(4, 66 - len(title)))


def run_level(n: int, mentor: Mentor, bundle: Bundle, procedures: list[str]) -> None:
    lv = LEVELS[n]
    student = Student(bundle)
    guided = sum(mentor.grade(c["note"], student.answer(c["note"], mentor.hints(c["note"], lv["hints"])))[0]
                 for c in lv["cases"]) / len(lv["cases"])
    line = f"  level {n} (hints: {', '.join(lv['hints']) or 'none'}): guided {guided:.2f}"
    for attempt in (1, 2, 3):                    # solo, then coach, then solo again
        solo, added = 0.0, 0
        for c in lv["cases"]:
            score, wrong = mentor.grade(c["note"], student.answer(c["note"]))
            solo += score / len(lv["cases"])
            if wrong:                            # reflection happens on the student's own mistakes
                rules = mentor.reflect(c["note"], wrong, bundle, procedures)
                bundle.playbook += rules
                added += len(rules)
        line += f" | solo {solo:.2f}" + (f", +{added} rules" if added else "")
        if solo >= PASS_MARK or not added:
            break
    print(line + ("  -> pass" if solo >= PASS_MARK else "  -> stuck, needs something else"))


def main() -> None:
    mentor, examiner = Mentor(), Examiner()
    registrar = Registrar(examiner)
    bundle = Bundle(BASE_INSTRUCTIONS)
    workdir = Path(tempfile.mkdtemp(prefix="academy_"))

    say("Stage 0  baseline: instructions only")
    t = METER.snapshot()
    v0 = registrar.enrol(bundle, "baseline")
    registrar.gate(v0)
    card("0 baseline", mentor, bundle, t, "nothing yet")
    print(f"  examiner: exam {v0['exam']:.2f}, regression {v0['regression']:.2f}  -> {v0['id']} is the current version")

    say("Stage 1  imitation: the mentor demonstrates")
    t = METER.snapshot()
    bundle.examples = mentor.demonstrate(DEMOS)
    print(f"  demo: {bundle.examples[4]['note']}\n     -> {bundle.examples[4]['answer']}")
    card("1 demonstrations", mentor, bundle, t, f"+{len(bundle.examples)} examples")

    say("Stage 2+3  curriculum with fading hints, mistakes become playbook rules")
    t = METER.snapshot()
    procedures: list[str] = []
    before = len(bundle.playbook)
    for n in LEVELS:
        run_level(n, mentor, bundle, procedures)
    for r in bundle.playbook[:3] + bundle.playbook[-2:]:
        print(f"    rule: if '{r['cue'] or '(always)'}' then {r['field']} = {r['value']}")
    card("2+3 practice+playbook", mentor, bundle, t, f"+{len(bundle.playbook) - before} rules")

    say("Stage 4  the mentor writes a skill")
    t = METER.snapshot()
    print(f"  {len(procedures)} mistakes had a calculation as the reason (no word rule can fix them):")
    for p in procedures[:3]:
        print(f"    - {p}")
    if len(procedures) >= 3:                     # recurring procedure = worth a skill
        bundle.skills.append(mentor.write_skill(workdir / "skills"))
        print(f"  wrote {bundle.skills[0]['path']}/SKILL.md and scripts/check.py")
    card("4 skill", mentor, bundle, t, f"+{len(bundle.skills)} skill")

    say("Stage 5  graduation exam, marked by the examiner")
    v1 = registrar.enrol(bundle, "after the academy")
    promoted = registrar.gate(v1)
    student = Student(v1["bundle"])
    mentor_mark = sum(mentor.grade(c["note"], student.answer(c["note"]))[0] for c in EXAM) / len(EXAM)
    if MENTOR_GRADES_EXAM:
        v1["exam"] = mentor_mark
    print(f"  {v0['id']} (current): exam {v0['exam']:.2f}  regression {v0['regression']:.2f}")
    print(f"  {v1['id']} (candidate): exam {v1['exam']:.2f}  regression {v1['regression']:.2f}"
          f"  -> {'PROMOTED' if promoted else 'ROLLED BACK'}")
    print(f"  the same exam papers marked by the mentor: {mentor_mark:.2f}  (the mentor shares the student's blind spot)")
    if not FAST:
        for m in v1["misses"][:4]:
            print(f"    examiner miss: {m['note']}  wrong {m['got']}")

    say("Stage 6  a later change: cut the examples to save tokens")
    lean = copy.deepcopy(registrar.current["bundle"])
    lean.examples = []
    v2 = registrar.enrol(lean, "examples removed to cut cost")
    promoted = registrar.gate(v2)
    cur = registrar.current
    print(f"  {v2['id']}: bundle {lean.size()} tok (was {cur['bundle'].size()}), exam {v2['exam']:.2f} "
          f"(current {cur['exam']:.2f}), regression {v2['regression']:.2f} (current {cur['regression']:.2f})")
    print(f"  -> {'PROMOTED' if promoted else 'ROLLED BACK'}: production still serves {cur['id']} [{cur['hash']}]")
    print("  why: on-policy coaching wrote rules only for mistakes. What the examples already")
    print("  got right has no rule, so removing the examples removes that knowledge.")

    say("Stage 7  the graduate works alone and escalates what it is unsure about")
    graduate, alone, right, escalated = Student(registrar.current["bundle"]), 0, 0.0, 0
    for c in NEW_CASES:
        got = graduate.answer(c["note"])
        if not got["confident"]:
            escalated += 1
            mentor.solve(c["note"])
            if not FAST:
                print(f"    escalated to mentor: {c['note']}")
            continue
        alone += 1
        right += sum(got[f] == c["gold"][f] for f in FIELDS) / len(FIELDS)
    print(f"  {len(NEW_CASES)} new cases: {alone} handled alone (score {right / alone:.2f}), {escalated} escalated")

    say("Versions on file")
    for v in registrar.versions:
        print(f"  {v['id']} [{v['hash']}] {v['status']:<11} exam {v['exam']:.2f}  regression "
              f"{v['regression']:.2f}  {v['bundle'].size():>3} tok/call  {v['note']}")
    c = METER.count
    print(f"  token bill: student {c['student']:,}  mentor {c['mentor']:,}  examiner {c['examiner']:,}")


if __name__ == "__main__":
    main()
