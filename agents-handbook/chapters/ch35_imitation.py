"""Chapter 35 - Stage 1, imitation: the student watches the mentor.

What it teaches
  1. The mentor solves tasks and RECORDS each one as a demonstration:
     input, the steps it took, the output. Only demonstrations that pass the
     metric are kept (the idea behind DSPy's BootstrapFewShot).
  2. The demonstrations go into the student's bundle as examples.
  3. Which examples the student sees matters. Three ways to choose them:
       random 8            the same 8 for every note
       diverse 8           8 that are as different from each other as possible
       retrieve per note   keep the whole library, look up the nearest ones
                           for each new note (the idea behind KNNFewShot)
  4. Accuracy is measured before and after on notes nobody taught from.

Honest note: the offline student is a deterministic stand-in for "frozen LLM +
prompt" (see ch34). render_prompt() shows what a real model would receive
from the same bundle. The numbers below are measured, not scripted: change
the seeds and they move.

Run:  python3 -m chapters.ch35_imitation
Try:  LIBRARY = 20 or 120; BUDGET = 4 or 16; or break the mentor (make
      mentor_solve return "auto" for every note) and watch the metric filter
      throw its demonstrations away.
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


LIBRARY = 60      # tasks the mentor demonstrates
BUDGET = 8        # demos that fit in a fixed prompt

BETTER = ("Route each claim note to one queue.\n"
          "auto: car van pickup motorbike windshield bumper mirror wheel\n"
          "property: house roof basement kitchen ceiling fence window carpet\n"
          "injury: hurt broke bitten stitches ankle wrist slipped fell\n"
          "travel: trip flight airline hotel suitcase bag station")


def record_demonstrations(tasks: list[dict]) -> list[Demo]:
    """Mentor solves each task; keep the trace only if the answer passes the metric."""
    kept = []
    for t in tasks:
        queue, _, steps = mentor_solve(t["note"])
        if queue == t["queue"]:                       # the metric: same queue as the reference
            kept.append(Demo(t["note"], queue, tuple(steps)))
    return kept


def pick_random(demos: list[Demo], k: int, seed: int) -> tuple:
    return tuple(random.Random(seed).sample(demos, k))


def pick_diverse(demos: list[Demo], k: int) -> tuple:
    """Farthest-point selection: keep adding the demo least similar to anything already chosen."""
    V = np.stack([vec(d.text) for d in demos])
    chosen = [0]
    while len(chosen) < k:
        nearest = (V @ V[chosen].T).max(axis=1)       # similarity to the closest chosen demo
        nearest[chosen] = np.inf                      # never pick the same one twice
        chosen.append(int(nearest.argmin()))
    return tuple(demos[i] for i in chosen)


def render_prompt(bundle: Bundle, note: str, k: int = 3) -> list[dict]:
    """What a real chat model would be sent: instructions, then the k most
    similar demonstrations as past turns, then the new note."""
    v = vec(note)
    near = sorted(bundle.examples, key=lambda d: -float(v @ vec(d.text)))[:k]
    msgs = [{"role": "system", "content": bundle.instructions}]
    for d in near:
        msgs += [{"role": "user", "content": d.text}, {"role": "assistant", "content": d.queue}]
    return msgs + [{"role": "user", "content": note}]


def by_level(student: StudentAgent, tasks: list[dict]) -> str:
    return "  ".join(f"L{lv} {accuracy(student, [t for t in tasks if t['level'] == lv]):.0%}" for lv in (1, 2, 3))


def main():
    exam = make_tasks(80 if FAST else 200, level=0, seed=99)    # held out: never demonstrated
    student = StudentAgent("junior", Bundle(instructions=BETTER))
    before = accuracy(student, exam)
    print(f"BEFORE (instructions only, bundle v{student.bundle.version}): {before:.1%}   {by_level(student, exam)}")

    print("\n1. THE MENTOR DEMONSTRATES")
    demos = record_demonstrations(make_tasks(LIBRARY, level=0, seed=7))
    print(f"   mentor solved {LIBRARY} tasks, {len(demos)} passed the metric and were recorded")
    d = next(x for x in demos if x.queue == "injury")
    print(f"   one demonstration\n     input : {d.text}\n     steps : {' -> '.join(d.steps)}\n     output: {d.queue}")

    print(f"\n2. WHICH {BUDGET} EXAMPLES? (same student, same exam)")
    seeds = range(5 if FAST else 20)
    scores = []
    for s in seeds:
        student.bundle = replace(student.bundle, examples=pick_random(demos, BUDGET, s))
        scores.append(accuracy(student, exam))
    print(f"   random {BUDGET}, {len(scores)} different draws : mean {np.mean(scores):.1%}  (worst {min(scores):.1%}, best {max(scores):.1%})")
    student.bundle = replace(student.bundle, examples=pick_diverse(demos, BUDGET))
    print(f"   diverse {BUDGET} (farthest-point)   : {accuracy(student, exam):.1%}")

    student.revise(examples=tuple(demos))             # keep the library, retrieve per note
    after = accuracy(student, exam)
    print(f"   whole library, 3 nearest per note: {after:.1%}   {by_level(student, exam)}")

    print("\n3. ONE NOTE, TRACED")
    t = next(x for x in exam if x["level"] == 2)
    a = student.act(t["note"])
    print(f"   note    : {t['note']}")
    for m in render_prompt(student.bundle, t["note"])[1:-1:2]:
        print(f"   nearest : {m['content']}")
    print(f"   student : {a.queue} (wanted {t['queue']}), matched words: '{a.evidence}', sure={a.sure}")

    print("\n4. HOW MUCH WATCHING IS ENOUGH?")
    for n in (8, 15, 30, 60):
        student.bundle = replace(student.bundle, examples=tuple(demos[:n]))
        print(f"   library of {n:>2}: {accuracy(student, exam):.1%}")

    print(f"\nAFTER (bundle v{student.bundle.version}): {before:.1%} -> {after:.1%}. "
          f"Level 3 is still weak: copying cannot teach the house rules it rarely saw.")


if __name__ == "__main__":
    main()
