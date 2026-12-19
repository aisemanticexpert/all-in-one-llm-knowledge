"""Chapter 35 - Multi-agent system: coordinator + clarification agent + parallel
workers + a coworker reviewer + a citation pass, with token accounting.

The flow (the orchestrator-worker pattern used by deep-research systems):

  user question
     -> TRIAGE        is it clear enough?  simple / comparison / complex?
     -> CLARIFY       if vague: ask 2-3 targeted questions, then REWRITE the task
     -> PLAN          coordinator splits the task into independent sub-tasks
     -> WORKERS       run in parallel threads, each with its OWN context window,
                      its own tool (search_docs) and a short brief
     -> SYNTHESIZE    coordinator merges the condensed findings
     -> REVIEW        a coworker (peer, not a boss) critiques the draft
     -> CITE          a citation pass attaches [doc-id] to every sentence
     -> report + token bill

Why it costs more: every worker burns tokens exploring, and only a short
result comes back. Anthropic measured ~4x the tokens of chat for one agent and
~15x for multi-agent. You buy breadth and parallel speed with tokens.

Offline: MockLLM cannot really plan, so each step tries the LLM first and falls
back to a small rule so you can watch the plumbing. Set LLM_PROVIDER to use a
real model (see common/llm.py) and the LLM's answers take over.

Run:  python3 -m chapters.ch35_multi_agent
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from common.corpus import DOCS
from common.embeddings import get_embedder
from common.llm import MockLLM, get_llm

EMB = get_embedder()
DOC_VECS = EMB.encode([d["title"] + ". " + d["text"] for d in DOCS])


# ---------------------------------------------------------------- accounting
@dataclass
class Meter:
    """Counts tokens per agent. ~4 characters per token is the usual rule of thumb."""
    by_agent: dict = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, agent: str, text: str) -> None:
        with self.lock:
            self.by_agent[agent] = self.by_agent.get(agent, 0) + max(1, len(text) // 4)

    def total(self) -> int:
        return sum(self.by_agent.values())


METER = Meter()
LLM = get_llm()


def call_llm(agent: str, messages: list[dict], **kw):
    """Every LLM call goes through here so the bill is honest."""
    METER.add(agent, "".join(m["content"] for m in messages))
    resp = LLM.chat(messages, **kw)
    METER.add(agent, resp.text)
    return resp


# ---------------------------------------------------------------- the one tool
def search_docs(query: str, k: int = 2) -> list[dict]:
    scores = DOC_VECS @ EMB.encode(query)
    return [{**DOCS[i], "score": float(scores[i])} for i in scores.argsort()[::-1][:k]]


# ---------------------------------------------------------------- triage + clarification
VAGUE = re.compile(r"\b(it|this|that|they|stuff|things|everything)\b", re.I)


def triage(question: str) -> dict:
    """Decide (a) does it need clarification, (b) how much effort to spend."""
    words = re.findall(r"[a-z]+", question.lower())
    needs = len(words) < 6 or bool(VAGUE.search(question))
    if re.search(r"\b(compare|vs|versus|difference)\b", question, re.I):
        effort = "comparison"          # 2-4 workers
    elif len(words) > 18 or " and " in question:
        effort = "complex"             # more workers
    else:
        effort = "simple"              # 1 worker, a few tool calls
    return {"needs_clarification": needs, "effort": effort}


def clarification_agent(question: str, answer_fn) -> str:
    """Ask targeted questions, collect answers, rewrite into a precise brief.

    answer_fn(i, question) stands in for the human (in a UI it is a chat turn)."""
    schema = {"type": "object", "properties": {"questions": {"type": "array"}}}
    resp = call_llm("clarifier", [
        {"role": "system", "content": "You find what is ambiguous in a research request. "
                                      "Return JSON with 2-3 short questions. Ask only what changes the answer."},
        {"role": "user", "content": question}], json_schema=schema)
    try:
        qs = json.loads(resp.text).get("questions") or []
    except json.JSONDecodeError:
        qs = []
    if not qs:   # MockLLM fallback: the two questions that usually matter here
        qs = ["Which line of business: homeowners or personal auto?",
              "Do you want definitions only, or worked numbers too?"]
    answers = {q: answer_fn(i, q) for i, q in enumerate(qs)}
    for q, a in answers.items():
        print(f"   clarify? {q}\n   user  -> {a}")
    # Instruction rewrite: use ONLY what the user said, invent nothing.
    brief = (question.rstrip("?.") + ". Scope: " + "; ".join(answers.values()) + ".")
    METER.add("clarifier", brief)
    return brief


# ---------------------------------------------------------------- coordinator planning
def plan(task: str, effort: str) -> list[dict]:
    """Split into independent sub-tasks with a clear brief each
    (objective, output format, tool, boundaries)."""
    n = {"simple": 1, "comparison": 3, "complex": 4}[effort]
    resp = call_llm("coordinator", [
        {"role": "system", "content": f"Split the task into at most {n} independent sub-tasks. "
                                      "Return JSON {\"subtasks\": [...]} of short search questions."},
        {"role": "user", "content": task}], json_schema={"type": "object",
                                                         "properties": {"subtasks": {"type": "array"}}})
    try:
        subs = json.loads(resp.text).get("subtasks") or []
    except json.JSONDecodeError:
        subs = []
    if not subs:   # MockLLM fallback: one sub-task per topic the task mentions
        topics = {"deductible": "How do deductibles work, including hurricane deductibles?",
                  "flood": "Is flood covered by a homeowners policy?",
                  "auto": "What do personal auto split limits mean?",
                  "reserve": "How are claim reserves and incurred loss calculated?",
                  "subrogation": "What is subrogation?"}
        subs = [q for k, q in topics.items() if k in task.lower()] or [task]
    return [{"objective": s, "output": "2 sentences + source ids",
             "tool": "search_docs", "boundaries": "knowledge base only, max 2 searches"}
            for s in subs[:n]]


# ---------------------------------------------------------------- worker
def extract(objective: str, hits: list[dict], n: int = 2) -> str:
    """Offline stand-in for the worker's LLM: pick the n sentences of the
    retrieved passages that are closest to the objective (extractive answer)."""
    sents = [s for h in hits for s in re.split(r"(?<=[.!?])\s+", h["text"]) if len(s) > 25]
    q = stems(objective)
    scores = EMB.encode(sents) @ EMB.encode(objective)
    scores = [sc + 0.15 * len(q & stems(s)) for sc, s in zip(scores, sents)]   # + keyword overlap
    best = sorted(sorted(range(len(sents)), key=lambda i: -scores[i])[:n])     # keep original order
    return " ".join(sents[i] for i in best)


STOP = {"the", "a", "an", "is", "are", "how", "do", "does", "what", "and", "of", "to", "by", "in", "for"}


def stems(text: str) -> set[str]:
    """Crude stemming so 'covers'/'covered' and 'policy'/'policies' match."""
    out = set()
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        w = re.sub(r"ies$", "y", w)
        w = re.sub(r"(ed|es|s)$", "", w) if len(w) > 4 else w
        out.add(w)
    return out


def worker(i: int, brief: dict) -> dict:
    """A worker has its own fresh context. Only the condensed finding returns."""
    name = f"worker-{i}"
    hits = search_docs(brief["objective"], k=2)
    context = "\n".join(f"[{h['id']}] {h['text']}" for h in hits)
    messages = [{"role": "system", "content": "Answer the objective from the context only. Cite ids."},
                {"role": "user", "content": f"Question: {brief['objective']}\nContext: {context}"}]
    if isinstance(LLM, MockLLM):          # offline: extractive answer, same token bill
        METER.add(name, "".join(m["content"] for m in messages))
        finding = extract(brief["objective"], hits)
        METER.add(name, finding)
    else:
        finding = call_llm(name, messages).text
    return {"worker": name, "objective": brief["objective"], "finding": finding,
            "sources": [h["id"] for h in hits]}


# ---------------------------------------------------------------- coworker review + citations
def coworker_review(draft: list[dict]) -> list[str]:
    """A PEER agent: same level as the coordinator, no authority over it.
    It critiques; the coordinator decides what to do with the critique."""
    issues = []
    for f in draft:
        if "don't know" in f["finding"].lower():
            issues.append(f"'{f['objective']}' has no supported answer: drop it or search again.")
        if not f["sources"]:
            issues.append(f"'{f['objective']}' has no sources.")
    METER.add("coworker", json.dumps(draft) + " ".join(issues))
    return issues


def cite(findings: list[dict]) -> str:
    """Citation pass: every SENTENCE gets the source it overlaps most."""
    by_id = {d["id"]: stems(d["text"]) for d in DOCS}
    lines = []
    for f in findings:
        parts = []
        for sent in re.split(r"(?<=[.!?])\s+", f["finding"]):
            best = max(f["sources"], key=lambda s: len(stems(sent) & by_id[s]))
            parts.append(f"{sent} [{best}]")
        lines.append("- " + " ".join(parts))
    METER.add("citer", "\n".join(lines))
    return "\n".join(lines)


# ---------------------------------------------------------------- coordinator
SIMULATED_USER = ["homeowners, including the hurricane deductible", "worked numbers too"]


def coordinator(question: str, answer_fn=lambda i, q: SIMULATED_USER[i % 2]) -> str:
    t = triage(question)
    print(f"1. triage   -> {t}")
    task = clarification_agent(question, answer_fn) if t["needs_clarification"] else question
    print(f"2. brief    -> {task}")
    briefs = plan(task, t["effort"])
    print(f"3. plan     -> {len(briefs)} sub-task(s)")
    for b in briefs:
        print(f"   - {b['objective']}")
    with ThreadPoolExecutor(max_workers=4) as pool:          # fan-out
        findings = list(pool.map(lambda ib: worker(*ib), enumerate(briefs, 1)))
    print(f"4. workers  -> {len(findings)} findings (parallel)")
    issues = coworker_review(findings)                       # peer critique
    print(f"5. coworker -> {issues or 'no issues'}")
    kept = [f for f in findings if "don't know" not in f["finding"].lower()]
    report = cite(kept)                                      # citation pass
    print("6. report:\n" + report)
    return report


def main() -> None:
    q1 = "Explain how deductibles and flood cover work, and how claim reserves are calculated"
    print("=== complex question ===")
    coordinator(q1)
    print("\n=== vague question (clarification agent kicks in) ===")
    coordinator("Tell me about deductibles")

    chat_cost = max(1, len(q1) // 4) + 60        # one prompt + one answer
    print(f"\ntoken bill by agent: {METER.by_agent}")
    print(f"multi-agent total ~{METER.total()} tokens vs ~{chat_cost} for a single chat turn "
          f"(~{METER.total() / chat_cost:.0f}x). Real systems measured ~15x.")


if __name__ == "__main__":
    main()
