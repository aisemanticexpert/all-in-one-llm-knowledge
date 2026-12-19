"""Chapter 30 - Evaluating a RAG system from scratch.

Test the two halves separately:
  retriever  -> recall@k, hit rate, MRR, nDCG@k        (needs only chunk ids)
  generator  -> faithfulness, answer relevancy,          (needs the answer)
                context precision, context recall       (needs a reference)

The generation metrics here are simple word-overlap versions of the RAGAS
ideas so you can read every line. RAGAS itself uses an LLM judge:
    from ragas.metrics.collections import Faithfulness   # path changes by version
    score = await Faithfulness(llm=judge).ascore(user_input=q, response=a,
                                                 retrieved_contexts=ctxs)
(ragas 0.4: evaluate() is deprecated, call metric.ascore()).

Run:  python3 -m chapters.ch30_rag_eval
"""
from __future__ import annotations

import math
import re

import numpy as np

from common.corpus import DOCS, QA
from common.embeddings import HashEmbedder

EMB = HashEmbedder(384)
STOP = set("a an the of to for is in on and or what does do how which it by be with as at from this that".split())
DOC_VECS = EMB.encode([d["text"] for d in DOCS])


def cwords(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}


# ---------------- retrieval metrics ----------------
def recall_at_k(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / max(len(relevant), 1)


def mrr(ranked, relevant):
    for i, d in enumerate(ranked, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k=5):
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:k]) if d in relevant)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg else 0.0


# ---------------- generation metrics (word-overlap versions) ----------------
def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def faithfulness(answer, contexts, thr=0.6):
    """share of answer sentences whose content words are mostly in the contexts"""
    ctx = set().union(*(cwords(c) for c in contexts))
    sents = sentences(answer)
    ok = [len(cwords(s) & ctx) / (len(cwords(s)) + 1e-9) >= thr for s in sents]
    return sum(ok) / max(len(sents), 1)


def answer_relevancy(question, answer):
    return float(EMB.encode(question) @ EMB.encode(answer))


def context_precision(ranked_ids, relevant):
    """mean of precision@i at every rank i that holds a relevant chunk"""
    hits, total = 0, 0.0
    for i, d in enumerate(ranked_ids, 1):
        if d in relevant:
            hits += 1
            total += hits / i
    return total / max(hits, 1)


def context_recall(reference, contexts):
    ref, ctx = cwords(reference), set().union(*(cwords(c) for c in contexts))
    return len(ref & ctx) / max(len(ref), 1)


def retrieve(q, k=3):
    s = DOC_VECS @ EMB.encode(q)
    return [DOCS[i] for i in np.argsort(-s)[:k]]


def answer_from(q, docs):
    """stand-in generator: best-overlapping sentence of the top docs"""
    cands = [s for d in docs for s in sentences(d["text"])]
    return max(cands, key=lambda s: len(cwords(q) & cwords(s)))


# harder, paraphrased questions: no shared keywords with the source text
EXTRA = [
    {"q": "Who pays me back when a broken dishwasher starts a fire?", "a": "the insurer recovers from the manufacturer at fault", "doc": "clm-003"},
    {"q": "Why can't the model read my whole 2,000 page manual?", "a": "the context window limits how many tokens it attends to", "doc": "llm-004"},
    {"q": "How do I stop the bot from making things up?", "a": "ground answers in retrieved sources, ask for citations, allow I don't know", "doc": "llm-005"},
]


def main(k: int = 3):
    rows = []
    QA_ALL = QA + EXTRA
    print(f"{'question':<46}{'R@3':>5}{'MRR':>6}{'nDCG':>6}{'Faith':>7}{'AnsRel':>7}{'CtxP':>6}{'CtxR':>6}")
    for ex in QA_ALL:
        docs = retrieve(ex["q"], k)
        ids = [d["id"] for d in docs]
        rel = {ex["doc"]}
        ctx = [d["text"] for d in docs]
        ans = answer_from(ex["q"], docs)
        r = dict(recall=recall_at_k(ids, rel, k), mrr=mrr(ids, rel), ndcg=ndcg_at_k(ids, rel, k),
                 faith=faithfulness(ans, ctx), arel=answer_relevancy(ex["q"], ans),
                 cprec=context_precision(ids, rel), crec=context_recall(ex["a"], ctx))
        rows.append(r)
        print(f"{ex['q'][:44]:<46}{r['recall']:>5.2f}{r['mrr']:>6.2f}{r['ndcg']:>6.2f}"
              f"{r['faith']:>7.2f}{r['arel']:>7.2f}{r['cprec']:>6.2f}{r['crec']:>6.2f}")
    avg = {m: np.mean([r[m] for r in rows]) for m in rows[0]}
    print("-" * 89)
    print(f"{'AVERAGE':<46}{avg['recall']:>5.2f}{avg['mrr']:>6.2f}{avg['ndcg']:>6.2f}"
          f"{avg['faith']:>7.2f}{avg['arel']:>7.2f}{avg['cprec']:>6.2f}{avg['crec']:>6.2f}")
    bad = [QA_ALL[i]["q"] for i, r in enumerate(rows) if r["recall"] < 1]
    print("\nRetrieval misses to inspect:", bad or "none")
    print("Rule: fix retrieval first (recall, MRR). A generator cannot cite what was never retrieved.")


if __name__ == "__main__":
    main()
