---
name: rag-answer-with-citations
description: Answer a question only from retrieved passages and cite a source id after every sentence. Use when the user asks a factual question about policies, coverage, claims or LLM concepts that the knowledge base can answer, or asks for sources.
metadata:
  version: "1.0"
---
# Answer with citations

1. Search the knowledge base with the user's question (top 3 passages).
2. Write the answer using only those passages. Put the passage id in square
   brackets after each sentence, like [pol-002].
3. Run `python scripts/check_citations.py '<answer>' '<ids comma separated>'`.
   If it reports an uncited sentence or an unknown id, fix the answer.
4. If the passages do not contain the answer, say "I don't know from the
   knowledge base" and stop. Do not answer from memory.
