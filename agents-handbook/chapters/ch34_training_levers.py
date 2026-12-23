"""Chapter 34 - What "training an agent" really means.

What it teaches
  A deployed agent is a frozen model plus a BUNDLE of editable things:
  instructions, examples, playbook rules, skills. "Training" in most 2026
  systems means producing a better bundle. No weights move.
  This file builds the student that chapters 35-37 will train:
    Bundle        a frozen, versioned dataclass (the student's "mind")
    StudentAgent  reads a claim note and routes it, using ONLY its bundle
    mentor_solve  the specialist it will learn from
  and measures the baseline, then edits one lever at a time and re-measures.

Honest note: the offline student is a small deterministic program
(rules -> nearest examples -> instruction words), a stand-in for "frozen LLM +
prompt". It knows nothing about insurance, so every point it scores comes
from the bundle. With a real model the same bundle is rendered into the prompt.

Run:  python3 -m chapters.ch34_training_levers
Try:  change BETTER (the instruction text), the number of demos, or the two
      rules in main() and watch which lever moves the score most.
"""
from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass, field, replace

import numpy as np

from common.embeddings import get_embedder

FAST = os.environ.get("FAST") == "1"

# ---------------------------------------------------------------- the claim desk
# Same block in ch34-ch37, so every file runs alone. The job: read a claim note
# and route it to one queue. Notes are generated from the phrase lists below.
QUEUES = ["auto", "property", "injury", "travel"]
VEHICLES = ["car", "van", "pickup", "motorbike"]
PHRASES = {   # queue -> (things, events)
    "auto": (["windshield", "rear bumper", "side mirror", "front wheel", "driver door", "headlight"],
             ["chipped by a stone on the motorway", "dented in slow traffic", "scraped against a bollard",
              "smashed in a collision at a junction", "clipped by a passing lorry", "bent by a reversing driver"]),
    "property": (["kitchen ceiling", "basement", "roof", "living room carpet", "garden fence", "bedroom window"],
                 ["soaked by a burst pipe", "battered by hail in the storm", "burned in a small fire",
                  "wrecked during the gale", "ruined by a leak from upstairs", "broken in a break-in"]),
    "injury": (["a visitor", "the delivery man", "a neighbour's child", "a shop customer", "the tenant", "a cyclist"],
               ["slipped on the wet floor and broke a wrist", "was bitten by the dog",
                "fell down the stairs and hurt their back", "was cut by glass and needed stitches",
                "twisted an ankle on the icy steps", "was scalded by hot oil"]),
    "travel": (["suitcase", "camera bag", "ski bag", "golf bag", "rucksack", "laptop bag"],
               ["lost by the airline", "delayed by twelve hours on the flight", "stolen at the station",
                "left behind by the tour bus", "crushed at check-in", "missing after the hotel transfer"]),
}
SCENERY = {   # level 2: words of ANOTHER queue that are only the setting
    "auto": ["outside the hotel", "near the airport", "in front of the house", "next to the garden fence"],
    "property": ["while the car was parked outside", "during our holiday week", "after the flight home", "behind the van"],
    "injury": ["in the kitchen", "beside the parked car", "at the hotel entrance", "by the garage roof"],
    "travel": ["with the car left at home", "after locking the house", "the week the roof was repaired", "a day after the kitchen flood"],
}
HURT = ["and a bystander broke a wrist", "and a child needed stitches", "and a helper hurt their back",
        "and a guest was scalded", "and a neighbour twisted an ankle", "and the tenant was bitten"]
ABROAD = ["while abroad on a trip", "on the last day of a holiday abroad", "during a business trip overseas"]
FILLER = ["Customer called on Monday.", "Policy is active.", "Photos attached.", "Reported by email.",
          "Second contact this week.", "No police report yet."]


def make_task(level: int, rng: random.Random) -> dict:
    """Level 1: one clear event. Level 2: plus misleading scenery.
    Level 3: plus the two house rules (a hurt person -> injury; hire car abroad -> travel)."""
    queue = rng.choice(QUEUES)
    thing, event = rng.choice(PHRASES[queue][0]), rng.choice(PHRASES[queue][1])
    vehicle = rng.choice(VEHICLES)
    core = f"{thing} of the {vehicle} {event}" if queue == "auto" else f"{thing} {event}"
    if level >= 2:
        core += " " + rng.choice(SCENERY[queue])
    if level >= 3:
        r = rng.random()
        if queue != "injury" and r < 0.5:
            core, queue = core + " " + rng.choice(HURT), "injury"
        elif queue == "auto" and r < 0.9:
            core = "hire car: " + core.replace(f" of the {vehicle}", "") + " " + rng.choice(ABROAD)
            queue = "travel"
    return {"note": f"{core[0].upper()}{core[1:]}. {rng.choice(FILLER)}", "queue": queue, "level": level}


def make_tasks(n: int, level: int, seed: int) -> list[dict]:
    """level=0 mixes the three levels."""
    rng = random.Random(seed)
    return [make_task(level or rng.choice([1, 2, 3]), rng) for _ in range(n)]


SMALL = {"a", "the", "of", "by", "in", "on", "at", "and", "was", "were", "their", "to", "is", "no", "this", "yet"}


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


# ---------------------------------------------------------------- the mentor
THING_QUEUE = {t: q for q in QUEUES for t in PHRASES[q][0]}
HURT_WORDS = ["wrist", "stitches", "back", "scalded", "ankle", "bitten"]


def mentor_solve(note: str) -> tuple[str, str, list[str]]:
    """The specialist. It reads the note (never the label) and returns
    (queue, the phrase that decided it, the steps it took)."""
    low, toks = note.lower(), words(note)
    hurt = [w for w in HURT_WORDS if w in toks]
    if hurt:
        return "injury", hurt[0], [f"a person is hurt ('{hurt[0]}')", "house rule 1: a hurt person goes first", "queue = injury"]
    if "hire" in toks and ("abroad" in toks or "overseas" in toks):
        return "travel", "hire car abroad", ["no one is hurt", "hire car on a trip: house rule 2", "queue = travel"]
    thing = min((t for t in THING_QUEUE if t in low), key=low.index, default="")   # the subject comes first
    if not thing:
        return "unsure", "", ["no known thing in the note", "escalate to a human"]
    queue = THING_QUEUE[thing]
    return queue, thing, ["no one is hurt, no hire car abroad", f"the note is about the '{thing}'", f"queue = {queue}"]


# ---------------------------------------------------------------- the student
@dataclass(frozen=True)
class Demo:
    text: str            # the note (or the part of it the mentor pointed at)
    queue: str           # what the mentor answered
    steps: tuple = ()    # how the mentor got there


@dataclass(frozen=True)
class Rule:
    word: str            # "when the note contains this word ..."
    queue: str           # "... route it here"
    helpful: int = 0     # times it fired and the answer was right
    harmful: int = 0     # times it fired and the answer was wrong

    def text(self) -> str:
        return f"if the note says '{self.word}', route to {self.queue}"


@dataclass(frozen=True)
class Bundle:
    """The student's whole 'mind'. Training = producing a better Bundle.
    frozen=True: a bundle is never edited in place, a new version is made."""
    version: int = 1
    instructions: str = ""
    examples: tuple = ()     # Demo objects   (stage 1 and 2 fill this)
    playbook: tuple = ()     # Rule objects   (stage 3 fills this)
    skills: tuple = ()       # skill names    (a later chapter fills this)


@dataclass
class Answer:
    queue: str
    source: str          # which lever produced it: playbook / examples / instructions / none
    evidence: str        # the words the student relied on
    sure: bool           # False = "I would ask the mentor"


_EMBED = get_embedder()
_VECS: dict[str, np.ndarray] = {}


def vec(text: str) -> np.ndarray:
    if text not in _VECS:
        _VECS[text] = _EMBED.encode(text)
    return _VECS[text]


@dataclass
class StudentAgent:
    """A deterministic stand-in for 'frozen model + prompt'. It has no knowledge
    of insurance: everything it does comes from its bundle, in this order:
    playbook rule -> the 3 most similar examples, if they agree -> words in the instructions."""
    name: str
    bundle: Bundle
    history: list = field(default_factory=list)      # older bundles, for rollback

    def act(self, note: str) -> Answer:
        b, toks = self.bundle, set(words(note))
        for rule in b.playbook:                      # 1. house rules win
            if rule.word in toks:
                return Answer(rule.queue, "playbook", rule.word, True)
        guess = None
        if b.examples:                               # 2. imitate the nearest demonstrations
            v = vec(note)
            top = sorted(((float(v @ vec(d.text)), d) for d in b.examples), key=lambda x: -x[0])[:3]
            vote: dict[str, float] = {}
            for sim, d in top:
                vote[d.queue] = vote.get(d.queue, 0.0) + sim
            queue = max(vote, key=vote.get)
            shared = set(words(top[0][1].text)) - SMALL
            evidence = " ".join(w for w in words(note) if w in shared)
            sure = vote[queue] / sum(vote.values()) >= 0.6 and top[0][0] >= 0.3
            guess = Answer(queue, "examples", evidence, sure)
            if sure:                                 # the neighbours agree and are close
                return guess
        best, pick, hit = 0, "", ""                  # 3. read the instructions
        for line in b.instructions.splitlines():
            queue, sep, desc = line.partition(":")
            overlap = toks & set(words(desc))
            if sep and queue.strip() in QUEUES and len(overlap) > best:
                best, pick, hit = len(overlap), queue.strip(), " ".join(sorted(overlap))
        if pick:
            return Answer(pick, "instructions", hit, False)
        return guess or Answer("unsure", "none", "", False)   # 4. a weak guess, or give up

    def revise(self, **changes) -> Bundle:
        """Make the next version of the bundle; keep the old one for rollback."""
        self.history.append(self.bundle)
        self.bundle = replace(self.bundle, version=self.bundle.version + 1, **changes)
        return self.bundle

    def rollback(self, version: int) -> Bundle:
        self.bundle = next(b for b in self.history if b.version == version)
        return self.bundle


def accuracy(student: StudentAgent, tasks: list[dict]) -> float:
    return sum(student.act(t["note"]).queue == t["queue"] for t in tasks) / len(tasks)


THIN = ("Route each claim note to one queue.\n"
        "auto: car\nproperty: house\ninjury: hurt\ntravel: trip")
# ---------------------------------------------------------------- end of shared block


BETTER = ("Route each claim note to one queue.\n"
          "auto: car van pickup motorbike windshield bumper mirror wheel\n"
          "property: house roof basement kitchen ceiling fence window carpet\n"
          "injury: hurt broke bitten stitches ankle wrist slipped fell\n"
          "travel: trip flight airline hotel suitcase bag station")


def report(label: str, student: StudentAgent, exam: list[dict]) -> float:
    """Score the student and show which lever produced its answers."""
    answers = [student.act(t["note"]) for t in exam]
    right = sum(a.queue == t["queue"] for a, t in zip(answers, exam))
    used = {s: sum(a.source == s for a in answers) for s in ("playbook", "examples", "instructions", "none")}
    b = student.bundle
    print(f"v{b.version}  {label:<30} {right:>2}/{len(exam)} = {right / len(exam):.0%}   "
          f"answered by: playbook {used['playbook']}, examples {used['examples']}, "
          f"instructions {used['instructions']}, nothing {used['none']}")
    return right / len(exam)


def main():
    exam = make_tasks(30 if FAST else 60, level=0, seed=99)       # mixed levels, never used for teaching
    print("THE JOB: route a claim note to a queue. Three sample tasks:")
    for level, seed in ((1, 28), (2, 25), (3, 29)):
        t = make_tasks(1, level, seed)[0]
        print(f"  level {level}: {t['note']}  -> {t['queue']}")

    mentor_right = sum(mentor_solve(t["note"])[0] == t["queue"] for t in exam)
    print(f"\nmentor (specialist): {mentor_right}/{len(exam)}")

    student = StudentAgent("junior", Bundle(instructions=THIN))
    print("\nTHE STUDENT'S MIND (bundle v1):")
    print("  instructions:", THIN.replace("\n", " | "))
    print("  examples: 0   playbook: 0   skills: 0")

    print("\nBASELINE, then one lever at a time:")
    base = report("thin instructions", student, exam)

    student.revise(instructions=BETTER)                           # lever 1: instructions
    report("+ rewritten instructions", student, exam)

    pool = make_tasks(8, level=0, seed=7)                         # lever 2: examples from the mentor
    demos = tuple(Demo(t["note"], mentor_solve(t["note"])[0]) for t in pool)
    student.revise(examples=demos)
    report("+ 8 mentor demonstrations", student, exam)

    rules = (Rule("stitches", "injury"), Rule("hire", "travel"))  # lever 3: playbook (house rules)
    student.revise(playbook=rules)
    final = report("+ 2 playbook rules", student, exam)

    print("\nVERSIONS ARE CHEAP TO UNDO:")
    student.rollback(2)
    report("rolled back to v2", student, exam)
    print(f"\nSame frozen student, different bundle: {base:.0%} -> {final:.0%}. No weights changed.")
    print("Chapters 35-37 replace these hand edits with a mentor that makes them from evidence.")


if __name__ == "__main__":
    main()
