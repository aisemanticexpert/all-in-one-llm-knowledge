# Chapter 8: Project 2: RAG Agent with Citation Grounding

Companion code for Chapter 8 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `rag_agent.py` | Answers with verified citations, low-confidence flags and a pluggable web fallback. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch08_rag_citations
python rag_agent.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch08_rag_citations/rag_agent.py
```

Optional real web search: `pip install tavily-python` and set `TAVILY_API_KEY` (see the book).

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
