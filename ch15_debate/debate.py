# file: ch15_debate/debate.py
"""Project 9: propose -> debate -> critique -> vote -> aggregate."""
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from llm import client, MODEL, STRONG_MODEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("debate")

PERSONAS = {
    "analyst": "You are a careful analyst. Reason step by step and "
               "double-check every calculation.",
    "skeptic": "You are a skeptic. Hunt for traps, hidden assumptions "
               "and the tempting-but-wrong answer.",
    "pragmatist": "You are a pragmatic engineer. Prefer the simplest "
                  "explanation that fits all the facts.",
}
MAX_ROUNDS = 3        # round 1 = independent proposals, then debate rounds
CONSENSUS = 1.0       # stop early when this share of agents agree


class Proposal(BaseModel):
    answer: str = Field(description="Only the final answer, as short as possible")
    reasoning: str = Field(description="Your key reasoning in under 80 words")
    confidence: float = Field(description="Probability you are right, 0.0-1.0")


class Score(BaseModel):
    agent: str
    correctness: int = Field(description="1-5: is the logic sound?")
    evidence: int = Field(description="1-5: are the facts and steps checked?")
    clarity: int = Field(description="1-5: is it clear and complete?")
    comment: str


class Critique(BaseModel):
    scores: list[Score]


class Verdict(BaseModel):
    final_answer: str
    confidence: float = Field(description="0.0-1.0")
    rationale: str
    dissent: str = Field(description="Summary of minority views, or 'none'")


def ask(model: str, system: str, user: str, schema):
    """One structured-output call. Raises if the model refuses."""
    completion = client.chat.completions.parse(
        model=model, response_format=schema,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}])
    msg = completion.choices[0].message
    if msg.parsed is None:
        raise ValueError(f"no parsed output: {msg.refusal}")
    return msg.parsed


def show(props: dict[str, Proposal]) -> str:
    return "\n\n".join(
        f"[{n}] answer: {p.answer} (confidence {p.confidence:.2f})\n"
        f"reasoning: {p.reasoning}" for n, p in props.items())


def propose(name: str, question: str, previous: dict | None) -> Proposal:
    user = f"Question: {question}"
    if previous:  # debate round: see everyone's last proposal
        user += ("\n\nProposals from the previous round (yours included):\n"
                 f"{show(previous)}\n\nCritically examine them. Change your "
                 "answer ONLY if another argument is actually correct; "
                 "otherwise defend yours and point out the flaw.")
    p = ask(MODEL, PERSONAS[name], user, Proposal)
    p.confidence = min(max(p.confidence, 0.0), 1.0)  # clamp bad values
    return p


def run_round(question: str, previous: dict | None) -> dict[str, Proposal]:
    """All debaters answer in parallel (the calls are I/O-bound)."""
    with ThreadPoolExecutor(max_workers=len(PERSONAS)) as pool:
        futures = {n: pool.submit(propose, n, question, previous)
                   for n in PERSONAS}
        return {n: f.result() for n, f in futures.items()}


def normalize(answer: str) -> str:
    """Map equivalent answers to one key: '5 cents.', '5.0', '$5' -> '5'."""
    text = re.sub(r"[^a-z0-9.%]+", " ", answer.lower()).strip(" .")
    number = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[a-z% ]*", text)
    if number:  # a number followed only by a unit word
        return f"{float(number.group(1)):g}"
    return re.sub(r"^(the|a|an) ", "", text)


def tally(props: dict[str, Proposal], weights: dict[str, float]) -> Counter:
    votes = Counter()
    for name, p in props.items():
        votes[normalize(p.answer)] += weights[name]
    return votes


def share(votes: Counter, answer: str) -> float:
    total = sum(votes.values())
    return votes[normalize(answer)] / total if total else 0.0


def critique(question: str, props: dict[str, Proposal]) -> dict[str, float]:
    """A stronger critic scores every proposal; returns weights in 0..1."""
    result = ask(STRONG_MODEL,
                 "You are a strict reviewer. Score each proposal on the "
                 "rubric. Judge the reasoning, not the popularity.",
                 f"Question: {question}\n\n{show(props)}", Critique)
    weights = {n: 0.2 for n in props}  # small floor for unscored agents
    for s in result.scores:
        if s.agent in weights:
            weights[s.agent] = (s.correctness + s.evidence + s.clarity) / 15
            log.info("critic %-10s %d/%d/%d %s", s.agent, s.correctness,
                     s.evidence, s.clarity, s.comment[:60])
    return weights


def debate(question: str) -> dict:
    props, history = None, []
    for rnd in range(1, MAX_ROUNDS + 1):
        props = run_round(question, props)
        history.append(props)
        majority = tally(props, {n: 1.0 for n in props})
        top, count = majority.most_common(1)[0]
        log.info("round %d votes %s", rnd, dict(majority))
        if count / len(props) >= CONSENSUS:
            log.info("consensus on %r after round %d", top, rnd)
            break
    weights = critique(question, props)
    votes = {
        "majority": tally(props, {n: 1.0 for n in props}),
        "confidence": tally(props, {n: p.confidence for n, p in props.items()}),
        "critic": tally(props, weights),
    }
    for kind, v in votes.items():
        log.info("%-10s vote -> %s", kind, v.most_common(1)[0][0])
    vote_table = {kind: dict(v) for kind, v in votes.items()}
    verdict = ask(STRONG_MODEL,
                  "You are the aggregator. Synthesize the debate into one "
                  "answer. Weigh the critic scores; do not just count heads.",
                  f"Question: {question}\n\nFinal proposals:\n{show(props)}"
                  f"\n\nCritic weights: {weights}\nVotes: {vote_table}", Verdict)
    # Calibrate: blend the model's own confidence with real agreement.
    agreement = share(votes["critic"], verdict.final_answer)
    calibrated = round(0.6 * agreement + 0.4 * verdict.confidence, 2)
    return {"answer": verdict.final_answer, "confidence": calibrated,
            "rounds": len(history), "dissent": verdict.dissent,
            "rationale": verdict.rationale}


if __name__ == "__main__":
    q = ("A bat and a ball cost $1.10 in total. The bat costs $1.00 more "
         "than the ball. How many cents does the ball cost?")
    result = debate(q)
    print(f"\nFINAL: {result['answer']}  (confidence {result['confidence']})")
    print(f"rounds used: {result['rounds']}")
    print(f"rationale: {result['rationale']}")
    print(f"dissent: {result['dissent']}")
