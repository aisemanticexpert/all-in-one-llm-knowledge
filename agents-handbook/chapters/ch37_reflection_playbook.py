"""Chapter 37 - Stage 3, feedback: reflection and an evolving playbook.

What it teaches
  1. Reflection inside one task (the Reflexion idea): fail, write down in
     words what went wrong, try again with that note in view. The lesson
     helps the retry and is then lost.
  2. Keeping the lessons (the ACE idea): three roles around a playbook of
     short rules.
       generator   the student solves a task and says which rule it used
       reflector   compares the answer with the outcome, proposes a lesson
       curator     turns lessons into small edits (deltas):
                   ADD a rule, mark it HELPFUL or HARMFUL, DELETE it
     Plain Python applies the deltas. Nobody rewrites the whole playbook.
  3. Why not rewrite it? A rewriter told to "keep it short" drops rules
     (brevity bias), and repeated rewrites lose detail (context collapse).
     rewrite_short() is a crude stand-in for that, to show the mechanism.

Honest note: the student is the deterministic stand-in from ch34. The
reflector here is counting code, not an LLM: it proposes a word from the
failed note that went with the right queue every time it has been seen. Its
rules are statistical, so some are wrong, and the HARMFUL counter is what
removes them. Scores are measured on an exam the loop never trains on, and
part 4 repeats the whole run on ten different streams of training tasks.

Run:  python3 -m chapters.ch37_reflection_playbook
Try:  MIN_SUPPORT = 1 (rules from a single failure); MAX_RULES = 8;
      BATCHES = 20; or remove the HARMFUL branch in curate() and watch bad
      rules stay.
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


BATCHES, PER_BATCH = 10, 15      # 150 training tasks, the playbook is updated after every one
MAX_RULES = 24      # the playbook may not grow past this
MIN_SUPPORT = 2     # a word must have been seen this often before it can become a rule

BETTER = ("Route each claim note to one queue.\n"
          "auto: car van pickup motorbike windshield bumper mirror wheel\n"
          "property: house roof basement kitchen ceiling fence window carpet\n"
          "injury: hurt broke bitten stitches ankle wrist slipped fell\n"
          "travel: trip flight airline hotel suitcase bag station")


def junior() -> StudentAgent:
    """The student as stages 1 and 2 left it: instructions plus 40 mentor examples."""
    pool = make_tasks(40, level=0, seed=7)
    demos = tuple(Demo(t["note"], mentor_solve(t["note"])[0]) for t in pool)
    return StudentAgent("junior", Bundle(instructions=BETTER, examples=demos))


# ---------------------------------------------------------------- 1. reflection inside one task
def retry_with_reflection(student: StudentAgent, task: dict, trials: int = 3) -> tuple[bool, list[str]]:
    """The only signal is pass/fail. After a fail the student writes what it
    leaned on and is not allowed to lean on those words in the next trial."""
    memory, ignore = [], set()
    for n in range(1, trials + 1):
        visible = " ".join(w for w in words(task["note"]) if w not in ignore)
        a = student.act(visible)
        if a.queue == task["queue"]:
            return True, memory + [f"trial {n}: {a.queue}. Passed."]
        memory.append(f"trial {n}: I said {a.queue} because of '{a.evidence}'. Failed. Do not lean on that.")
        ignore |= set(words(a.evidence))
    return False, memory


# ---------------------------------------------------------------- 2. generator, reflector, curator
def generate(student: StudentAgent, note: str) -> Answer:
    """Generator: the student's normal answer. a.source says if a rule fired, a.evidence which one."""
    return student.act(note)


def reflect(note: str, answer: Answer, truth: str, seen: list, playbook: tuple) -> dict | None:
    """Reflector: after a miss, look for a word in this note that went with the
    right queue EVERY time it was seen, and was seen at least MIN_SUPPORT times.
    No such word yet? Then no lesson: one failure is not evidence."""
    if answer.queue == truth:
        return None
    have = {r.word for r in playbook}
    best = None
    for w in dict.fromkeys(words(note)):                  # keep note order, no repeats
        if w in SMALL or w in have:
            continue
        labels = [q for toks, q in seen if w in toks]
        if len(labels) >= MIN_SUPPORT and labels.count(truth) == len(labels):
            if best is None or len(labels) > best[0]:
                best = (len(labels), w)
    if best is None:
        return None
    return {"word": best[1], "queue": truth,
            "why": f"said {answer.queue}, should be {truth}; '{best[1]}' went with {truth} in all {best[0]} notes seen"}


def curate(answer: Answer, truth: str, lesson: dict | None) -> list[tuple]:
    """Curator: turn what happened into small edit operations."""
    ops = []
    if answer.source == "playbook":                       # a rule fired: was it right?
        ops.append(("HELPFUL" if answer.queue == truth else "HARMFUL", answer.evidence))
    if lesson:
        ops.append(("ADD", lesson["word"], lesson["queue"]))
    return ops


def apply_deltas(playbook: tuple, ops: list[tuple]) -> tuple:
    """Plain code edits the playbook. One rule changes at a time, the rest is untouched."""
    rules = {r.word: r for r in playbook}
    for op, word, *rest in ops:
        if op == "ADD" and word not in rules:
            rules[word] = Rule(word, rest[0])
        elif op == "HELPFUL" and word in rules:
            rules[word] = replace(rules[word], helpful=rules[word].helpful + 1)
        elif op == "HARMFUL" and word in rules:
            r = replace(rules[word], harmful=rules[word].harmful + 1)
            if 2 * r.harmful > r.helpful:
                del rules[word]                           # wrong more than a third of the time: DELETE
            else:
                rules[word] = r
    ranked = sorted(rules.values(), key=lambda r: -(r.helpful - r.harmful))   # most trusted first
    return tuple(ranked[:MAX_RULES])


def rewrite_short(playbook: tuple, keep: int = 4) -> tuple:
    """Stand-in for 'ask a model to rewrite the playbook briefly': only the top
    few rules survive and the counters are lost with the old text."""
    return tuple(Rule(r.word, r.queue) for r in playbook[:keep])


def run(mode: str, exam: list[dict], verbose: bool = True, stream: int = 0) -> StudentAgent:
    """Train on BATCHES x PER_BATCH tasks. stream picks a different set of training tasks."""
    student, seen = junior(), []
    if verbose:
        print(f"  {'batch':>5} {'tasks':>6} {'added':>6} {'deleted':>8} {'rules':>6} {'words':>6} {'exam':>6}")
        print(f"  {0:>5} {0:>6} {'':>6} {'':>8} {0:>6} {0:>6} {accuracy(student, exam):>6.1%}")
    for b in range(1, BATCHES + 1):
        added = deleted = 0
        for t in make_tasks(PER_BATCH, level=0, seed=500 + b + stream):
            truth = mentor_solve(t["note"])[0]            # the mentor's verdict is the outcome
            seen.append((set(words(t["note"])), truth))
            a = generate(student, t["note"])
            lesson = reflect(t["note"], a, truth, seen, student.bundle.playbook)
            before = {r.word for r in student.bundle.playbook}
            new = apply_deltas(student.bundle.playbook, curate(a, truth, lesson))
            after = {r.word for r in new}
            added, deleted = added + len(after - before), deleted + len(before - after)
            student.bundle = replace(student.bundle, playbook=new)
        if mode == "rewrite":
            student.bundle = replace(student.bundle, playbook=rewrite_short(student.bundle.playbook))
        student.revise()                                  # one bundle version per batch
        if verbose:
            n_words = sum(len(r.text().split()) for r in student.bundle.playbook)
            print(f"  {b:>5} {b * PER_BATCH:>6} {added:>6} {deleted:>8} {len(student.bundle.playbook):>6} "
                  f"{n_words:>6} {accuracy(student, exam):>6.1%}")
    return student


def main():
    exam = make_tasks(150, level=0, seed=99)             # held out: the loop never trains on it

    print("1. REFLECTION INSIDE ONE TASK (lessons are not kept)")
    student = junior()
    failed = [t for t in exam if student.act(t["note"]).queue != t["queue"]]
    results = [retry_with_reflection(student, t) for t in failed]
    fixed = sum(ok for ok, _ in results)
    print(f"  first try: {len(exam) - len(failed)}/{len(exam)} right. "
          f"Retrying the {len(failed)} failures with reflection fixed {fixed} of them.")
    t, (_, memory) = next((t, r) for t, r in zip(failed, results) if r[0])
    print(f"  note: {t['note']}")
    for line in memory:
        print(f"    {line}")
    print(f"  ask the same note again tomorrow: {student.act(t['note']).queue} (wanted {t['queue']}). Nothing was stored.")

    print("\n2. KEEP THE LESSONS: playbook edited by deltas")
    trained = run("deltas", exam)
    print("  the playbook now (rule, helpful, harmful):")
    for r in trained.bundle.playbook[:8]:
        print(f"    {r.text():<46} +{r.helpful} -{r.harmful}")
    if len(trained.bundle.playbook) > 8:
        print(f"    ... and {len(trained.bundle.playbook) - 8} more")
    examples_words = sum(len(d.text.split()) for d in trained.bundle.examples)
    rule_words = sum(len(r.text().split()) for r in trained.bundle.playbook)
    print(f"  size check: {len(trained.bundle.examples)} examples = {examples_words} words, "
          f"{len(trained.bundle.playbook)} rules = {rule_words} words")

    print("\n3. SAME LESSONS, BUT THE PLAYBOOK IS REWRITTEN SHORT AFTER EVERY BATCH")
    run("rewrite", exam)

    streams = (0, 37, 91) if FAST else (0, 37, 91, 123, 500, 777, 1000, 1234, 2000, 3000)
    print(f"\n4. NOT A LUCKY RUN? Final exam score over {len(streams)} different streams of training tasks")
    start = accuracy(junior(), exam)
    for mode in ("deltas", "rewrite"):
        finals = [accuracy(run(mode, exam, verbose=False, stream=s), exam) for s in streams]
        print(f"  {mode:<8} mean {np.mean(finals):.1%}   worst {min(finals):.1%}   best {max(finals):.1%}   (start {start:.1%})")


if __name__ == "__main__":
    main()
