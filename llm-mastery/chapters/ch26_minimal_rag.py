"""Chapter 26 - See RAG working: every stage printed.

What it teaches
  RAG = look things up first, then answer from what you found.
  Two pipelines:
    INGEST (offline, once per document change):
        load -> chunk -> embed -> store (vector + text + metadata)
    QUERY (online, every question):
        question -> embed -> similarity search (top-k) -> abstain check
        -> build prompt with numbered sources -> LLM -> answer + citations

Run:  python3 -m chapters.ch26_minimal_rag
      python3 -m chapters.ch26_minimal_rag "your own question"

Offline: HashEmbedder (384 dims) + MockLLM. On your laptop swap in real parts:
    EMBED_MODEL=BAAI/bge-small-en-v1.5  LLM_PROVIDER=ollama LLM_MODEL=llama3.2
A FAISS IndexFlatIP on unit vectors does exactly what `search()` does below.
"""
from __future__ import annotations

import re
import sys

import numpy as np

from common.corpus import DOCS
from common.embeddings import get_embedder
from common.llm import get_llm

TOP_K = 3
MIN_SCORE = 0.20        # below this the best chunk is probably irrelevant -> abstain


def say(stage: str):
    print(f"\n{'=' * 8} {stage} {'=' * (60 - len(stage))}")


# ------------------------------------------------------------ ingest
def chunk(doc: dict, window: int = 2, stride: int = 1) -> list[dict]:
    """Sentence windows: 2 sentences per chunk, sliding by 1 (= 1 sentence overlap)."""
    sents = re.split(r"(?<=[.!?])\s+", doc["text"].strip())
    out = []
    for i in range(0, max(len(sents) - window + 1, 1), stride):
        out.append({"id": f"{doc['id']}#{len(out)}", "doc": doc["id"], "title": doc["title"],
                    "text": " ".join(sents[i:i + window])})
    return out


def ingest(embedder):
    say("1. CHUNK")
    chunks = [c for d in DOCS for c in chunk(d)]
    print(f"{len(DOCS)} documents -> {len(chunks)} chunks (2 sentences each, 1 sentence overlap)")
    print("example:", chunks[3]["id"], "|", chunks[3]["text"][:90], "...")

    say("2. EMBED")
    X = embedder.encode([c["text"] for c in chunks])          # one vector per chunk
    print(f"matrix shape {X.shape} = {X.shape[0]} chunks x {X.shape[1]} dimensions")
    print("first chunk vector, first 6 numbers:", np.round(X[0, :6], 3))
    print(f"each vector has length (L2 norm) {np.linalg.norm(X[0]):.2f}, so dot product = cosine")
    print(f"memory: {X.shape[0]} x {X.shape[1]} x 4 bytes = {X.nbytes:,} bytes "
          f"(10M chunks at 1024 dims would be ~41 GB)")

    say("3. STORE")
    print("vector store = matrix X + list of {id, doc, title, text}  (FAISS / pgvector / Neo4j in production)")
    return chunks, X


# ------------------------------------------------------------ query
def search(q_vec, X, k=TOP_K):
    scores = X @ q_vec                    # cosine similarity with EVERY chunk (exact search)
    order = np.argsort(-scores)
    return order[:k], scores


def answer(question: str, chunks, X, embedder, llm):
    say("4. EMBED THE QUESTION (same model as the chunks!)")
    q = embedder.encode(question)
    print(f'"{question}"\n -> vector of {q.shape[0]} numbers, first 6: {np.round(q[:6], 3)}')

    say("5. SEARCH: cosine score against all chunks")
    top, scores = search(q, X)
    for rank, i in enumerate(top, 1):
        print(f"  #{rank}  score {scores[i]:.3f}  {chunks[i]['id']:<10} {chunks[i]['text'][:58]}...")
    worst = int(np.argmin(scores))
    print(f"  (lowest: {scores[worst]:.3f} {chunks[worst]['id']} - shows what 'unrelated' looks like)")

    if scores[top[0]] < MIN_SCORE:
        say("6. ABSTAIN")
        print(f"best score {scores[top[0]]:.3f} < {MIN_SCORE} -> answer \"I don't know\" without calling the LLM")
        return "I don't know. Our documents do not cover that."

    say("6. BUILD THE PROMPT (this is exactly what the LLM sees)")
    sources = "\n".join(f"[{n}] ({chunks[i]['id']}) {chunks[i]['text']}" for n, i in enumerate(top, 1))
    prompt = ("Answer ONLY from the context and cite sources like [1]. "
              "If the context does not contain the answer, say \"I don't know\".\n"
              f"Customer asks: {question}\nContext:\n{sources}")
    print(prompt)
    print(f"~{int(len(prompt.split()) * 1.3)} tokens")

    say("7. GENERATE + CITE")
    text = llm.complete(prompt).strip()
    text = re.sub(r"^\[\d+\]\s*\([^)]*\)\s*", "", text)        # strip a copied source tag
    cited = [n for n, i in enumerate(top, 1) if text[:40] in chunks[i]["text"]]
    final = f"{text} [{cited[0]}]" if cited else text
    print("answer:", final)
    return final


def main():
    embedder, llm = get_embedder(), get_llm()
    print(f"embedder={type(embedder).__name__} ({embedder.dim} dims), llm={llm.name}")
    chunks, X = ingest(embedder)

    question = sys.argv[1] if len(sys.argv) > 1 else \
        "What is the hurricane deductible for a 400,000 dollar dwelling limit?"
    answer(question, chunks, X, embedder, llm)

    say("WITHOUT RAG (same question, no context)")
    print(llm.complete(question), "  <- nothing to ground on: a real model would guess from memory")

    answer("Does my pet insurance pay for dental cleaning?", chunks, X, embedder, llm)


if __name__ == "__main__":
    main()
