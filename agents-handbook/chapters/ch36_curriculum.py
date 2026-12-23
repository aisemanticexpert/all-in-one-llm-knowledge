"""Chapter 36 - Stage 2, guided practice: curriculum, fading hints, rubric grading.

What it teaches
  Watching is over. Now the STUDENT does the work and the mentor grades it.
    Curriculum   levels from easy to hard; the student moves up only after it
                 passes a no-hints quiz at the mastery threshold
    hints        fade as the quiz score rises, so the mentor does less:
                   "point"  quiz below 50%: hand held, the mentor gives the
                            right queue for every practice task
                   "after"  quiz 50% or more: the student tries first and the
                            mentor corrects only answers below full marks
                   "alone"  no help at all, only the rubric score (used here
                            as the comparison: what practice without a
                            mentor achieves)
    grade()      a rubric, not a single right/wrong: queue (2 points),
                 evidence (1), calibration (1), plus written feedback
  What changes in the student is its bundle: each correction becomes a new
  example. No weights move.

Honest note: the student is the deterministic stand-in from ch34, and the
mentor is a hand-written specialist. Scores are measured on quizzes and a
final exam that practice never touches.

Run:  python3 -m chapters.ch36_curriculum
Try:  MASTERY = 0.9; Curriculum(fixed_hint="alone") to remove the mentor;
      Curriculum(levels=(3, 2, 1)) to start with the hardest level; or
      another seed to see how much one draw of practice tasks matters.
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


MASTERY = 0.8        # share of quiz tasks that must pass before moving up
PASS_MARK = 3        # rubric points (out of 4) for one task to count as passed

BETTER = ("Route each claim note to one queue.\n"
          "auto: car van pickup motorbike windshield bumper mirror wheel\n"
          "property: house roof basement kitchen ceiling fence window carpet\n"
          "injury: hurt broke bitten stitches ankle wrist slipped fell\n"
          "travel: trip flight airline hotel suitcase bag station")


@dataclass
class Grade:
    points: dict          # criterion -> points earned
    total: int            # 0..4
    feedback: str         # what the mentor writes back
    queue: str            # the mentor's own answer (shown to the student only as a hint)


def grade(note: str, answer: Answer) -> Grade:
    """The mentor's rubric. Three criteria, so the feedback can say WHAT was wrong."""
    queue, cue, _ = mentor_solve(note)
    right = answer.queue == queue
    relied = set(words(answer.evidence)) & set(words(cue))
    points = {"queue": 2 if right else 0,                      # the outcome
              "evidence": 1 if relied else 0,               # right for the right reason
              "calibration": 1 if answer.sure == right else 0}  # sure when right, unsure when wrong
    notes = []
    if not right:
        notes.append(f"queue should be {queue}, not {answer.queue}")
    if not relied:
        notes.append(f"you leaned on '{answer.evidence[:30]}', the deciding words are '{cue}'")
    if not points["calibration"]:
        notes.append("you were sure and wrong" if answer.sure else "right, but you were not sure")
    return Grade(points, sum(points.values()), "; ".join(notes) or "all criteria met", queue)


@dataclass
class Curriculum:
    levels: tuple = (1, 2, 3)                    # easy -> hard
    mastery: float = MASTERY
    fixed_hint: str = ""                         # "" = fade with the score; or force one mode
    batch: int = 10                              # practice tasks per round
    max_rounds: int = 8                          # then move on anyway and report it
    seed: int = 0                                # change to draw different practice tasks

    def hint(self, quiz_score: float) -> str:
        """Scaffolding fades as the student improves: full help while it is
        lost, corrections only once it gets most tasks right."""
        return self.fixed_hint or ("point" if quiz_score < 0.5 else "after")

    def practice(self, level: int, rnd: int) -> list[dict]:
        return make_tasks(self.batch, level, seed=1000 * level + rnd + self.seed)

    def quiz(self, level: int) -> list[dict]:
        return make_tasks(20 if FAST else 40, level, seed=50 + level + self.seed)    # fixed, never practised


def pass_rate(student: StudentAgent, tasks: list[dict]) -> float:
    """Share of tasks with at least PASS_MARK rubric points. The student is always alone here."""
    return sum(grade(t["note"], student.act(t["note"])).total >= PASS_MARK for t in tasks) / len(tasks)


def practise_round(student: StudentAgent, tasks: list[dict], hint: str) -> tuple[int, list[Demo], int, Grade]:
    """One round: attempt, grade, learn. Returns (points, new examples, mentor answers given, weakest grade)."""
    earned, new, told, worst = 0, [], 0, None
    for t in tasks:
        g = grade(t["note"], student.act(t["note"]))
        earned += g.total
        if worst is None or g.total < worst.total:
            worst = g
        if hint == "point" or (hint == "after" and g.total < 4):
            new.append(Demo(t["note"], g.queue))       # the mentor shows the right answer
            told += 1
        elif hint == "alone" and g.total == 4:
            new.append(Demo(t["note"], g.queue))       # full marks alone: keep my own success
    return earned, new, told, worst


def train(student: StudentAgent, cur: Curriculum, verbose: bool = True) -> tuple[int, int]:
    """Run the curriculum. Returns (practice tasks used, answers the mentor had to give)."""
    used = told = 0
    for level in cur.levels:
        quiz = cur.quiz(level)
        score = pass_rate(student, quiz)
        if verbose:
            print(f"  level {level}  entry quiz {score:.0%}" + ("  already mastered, skip" if score >= cur.mastery else ""))
        rnd = 0
        while score < cur.mastery and rnd < cur.max_rounds:
            rnd += 1
            hint = cur.hint(score)
            tasks = cur.practice(level, rnd)
            earned, new, n_told, worst = practise_round(student, tasks, hint)
            used, told = used + len(tasks), told + n_told
            fresh = tuple(d for d in dict.fromkeys(new) if d not in student.bundle.examples)
            student.revise(examples=student.bundle.examples + fresh)
            score = pass_rate(student, quiz)
            if verbose:
                print(f"    round {rnd}  hint={hint:<5}  practice {earned:>2}/{4 * len(tasks)} pts  "
                      f"mentor told {n_told:>2}  +{len(fresh)} examples  quiz {score:.0%}"
                      + ("  MASTERED" if score >= cur.mastery else ""))
                if rnd == 1:
                    print(f"      feedback on the weakest answer: {worst.feedback}")
        if verbose and score < cur.mastery:
            print(f"    not mastered after {rnd} rounds: flag for the mentor, do not promote")
    return used, told


def main():
    exam = make_tasks(60 if FAST else 150, level=0, seed=99)

    print("THE RUBRIC ON TWO ANSWERS")
    student = StudentAgent("junior", Bundle(instructions=BETTER))
    for t in (make_tasks(8, 3, seed=4)[2], make_tasks(8, 3, seed=4)[5]):
        a = student.act(t["note"])
        g = grade(t["note"], a)
        print(f"  note    : {t['note']}\n  student : {a.queue} (sure={a.sure}), relied on '{a.evidence}'")
        print(f"  points  : {g.points} = {g.total}/4\n  feedback: {g.feedback}")

    print(f"\nCURRICULUM WITH FADING HINTS (move up at {MASTERY:.0%} on a quiz taken alone)")
    print(f"  before practice: exam pass rate {pass_rate(student, exam):.0%}, queue accuracy {accuracy(student, exam):.0%}")
    used, told = train(student, Curriculum(seed=200))        # a typical draw; the table below averages 10
    print(f"  after {used} practice tasks ({told} answers given by the mentor): exam pass rate "
          f"{pass_rate(student, exam):.0%}, queue accuracy {accuracy(student, exam):.0%}, "
          f"bundle v{student.bundle.version} with {len(student.bundle.examples)} examples")

    draws = 3 if FAST else 10
    print(f"\nSAME STUDENT, DIFFERENT TEACHING (average of {draws} draws of practice tasks)")
    plans = {"easy -> hard, fading hints": {},
             "easy -> hard, always point": {"fixed_hint": "point"},
             "easy -> hard, never a hint": {"fixed_hint": "alone"},
             "hard -> easy, fading hints": {"levels": (3, 2, 1)}}
    print(f"  {'plan':<27} {'tasks':>6} {'mentor answers':>15} {'exam pass':>10}")
    for name, kw in plans.items():
        rows = []
        for d in range(draws):
            s = StudentAgent("junior", Bundle(instructions=BETTER))
            n, m = train(s, Curriculum(seed=200 * d, **kw), verbose=False)
            rows.append((n, m, pass_rate(s, exam)))
        n, m, p = np.mean(rows, axis=0)
        print(f"  {name:<27} {n:>6.0f} {m:>15.0f} {p:>10.0%}")


if __name__ == "__main__":
    main()
