# file: ch08_rag_citations/rag_agent.py
"""Project 2: a RAG agent that cites its sources and knows when to doubt itself."""
import re
from typing import Callable

import numpy as np
from pydantic import BaseModel, Field

from llm import client, embed, MODEL

MIN_SIMILARITY = 0.40   # best retrieval score must reach this (calibrate on your data)
MIN_CONFIDENCE = 0.60   # model's self-reported confidence must reach this

# ---------- 1. Knowledge base: chunks with ids and source metadata ----------
CHUNKS = [
    {"id": "PAY-4.1", "source": "Payments Handbook, section 4.1",
     "text": "Outgoing domestic wire transfers above USD 25,000 require approval "
             "from a branch manager. Transfers up to USD 25,000 can be released "
             "by any certified teller."},
    {"id": "PAY-4.3", "source": "Payments Handbook, section 4.3",
     "text": "International wires are screened against sanctions lists before "
             "release. Screening normally completes within 2 business hours."},
    {"id": "CARD-2.2", "source": "Card Operations Manual, section 2.2",
     "text": "Customers can dispute a card transaction within 60 days of the "
             "statement date. A provisional credit is issued within 10 business "
             "days while the dispute is investigated."},
    {"id": "KYC-1.4", "source": "KYC Policy, section 1.4",
     "text": "Existing customers classified as high risk must have their KYC "
             "documents refreshed every 12 months. Medium risk customers are "
             "refreshed every 36 months."},
]


class VectorStore:
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        m = np.array(embed([c["text"] for c in chunks]))
        self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)

    def search(self, query: str, k: int = 3) -> list[tuple[dict, float]]:
        q = np.array(embed([query])[0])
        scores = self.matrix @ (q / np.linalg.norm(q))  # cosine similarity
        best = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in best]


# ---------- 2. Structured answer with citations ----------
class Citation(BaseModel):
    chunk_id: str = Field(description="id of the chunk, e.g. PAY-4.1")
    quote: str = Field(description="a short phrase copied word for word from it")


class GroundedAnswer(BaseModel):
    answer: str
    citations: list[Citation]
    confidence: float = Field(description="0.0-1.0: how fully the sources "
                              "support the answer")
    answerable: bool = Field(description="false if the sources do not answer it")


SYSTEM = ("You answer bank employees' questions using ONLY the labelled sources. "
          "Cite every fact with the chunk id and an exact quote. If the sources "
          "do not answer the question, set answerable to false. Never guess.")


def generate(question: str, chunks: list[dict]) -> GroundedAnswer:
    context = "\n\n".join(f"[{c['id']}] ({c['source']})\n{c['text']}"
                          for c in chunks)
    prompt = f"Sources:\n{context}\n\nQuestion: {question}"
    completion = client.chat.completions.parse(
        model=MODEL, response_format=GroundedAnswer,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": prompt}])
    msg = completion.choices[0].message
    if msg.parsed is None:  # refusal: treat as "cannot answer"
        return GroundedAnswer(answer=msg.refusal or "No answer.", citations=[],
                              confidence=0.0, answerable=False)
    return msg.parsed


# ---------- 3. Verify citations and score confidence ----------
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_citations(ans: GroundedAnswer, chunks: list[dict]) -> list[str]:
    by_id = {c["id"]: c for c in chunks}
    problems = []
    for cit in ans.citations:
        chunk = by_id.get(cit.chunk_id)
        if chunk is None:
            problems.append(f"cited unknown chunk '{cit.chunk_id}'")
        elif _norm(cit.quote) not in _norm(chunk["text"]):
            problems.append(f"quote not found in {cit.chunk_id}: '{cit.quote}'")
    if ans.answerable and not ans.citations:
        problems.append("answer has no citations")
    return problems


def low_confidence_reasons(top_score: float, ans: GroundedAnswer,
                           problems: list[str]) -> list[str]:
    reasons = list(problems)
    if top_score < MIN_SIMILARITY:
        reasons.append(f"weak retrieval (best score {top_score:.2f})")
    if ans.confidence < MIN_CONFIDENCE:
        reasons.append(f"model confidence only {ans.confidence:.2f}")
    if not ans.answerable:
        reasons.append("model says the sources do not answer the question")
    return reasons


# ---------- 4. Pluggable web-search fallback (mock by default) ----------
def mock_web_search(query: str) -> list[dict]:
    """Stand-in for Tavily, SerpAPI or a search-enabled model."""
    if "instant" in query.lower():
        return [{"id": "WEB-1", "source": "https://example.org/eu-instant-payments",
                 "text": "Under the EU Instant Payments Regulation, euro area "
                         "payment providers had to be able to send instant credit "
                         "transfers by 9 October 2025."}]
    return []


def answer(question: str, store: VectorStore,
           search_fn: Callable[[str], list[dict]] = mock_web_search) -> dict:
    hits = store.search(question)
    chunks, top_score = [c for c, _ in hits], hits[0][1]
    ans = generate(question, chunks)
    reasons = low_confidence_reasons(top_score, ans, verify_citations(ans, chunks))
    status = "OK" if not reasons else "LOW_CONFIDENCE"
    if reasons:  # low confidence: try the web before giving up
        web_chunks = search_fn(question)
        if web_chunks:
            web_ans = generate(question, web_chunks)
            web_reasons = low_confidence_reasons(
                1.0, web_ans, verify_citations(web_ans, web_chunks))
            if not web_reasons:  # the web answer passed every check
                ans, chunks, status = web_ans, web_chunks, "OK_FROM_WEB"
    ids = {c["id"]: c["source"] for c in chunks}
    return {"answer": ans.answer, "status": status, "flags": reasons,
            "sources": [f"{c.chunk_id}: {ids.get(c.chunk_id, '?')}"
                        for c in ans.citations]}


if __name__ == "__main__":
    kb = VectorStore(CHUNKS)
    for q in ["Can a teller release a USD 18,000 domestic wire on their own?",
              "When did EU banks have to support sending instant payments?"]:
        result = answer(q, kb)
        print(f"\nQ: {q}")
        for key, value in result.items():
            print(f"  {key}: {value}")
