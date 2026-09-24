# Chapter 6: Embeddings, Vector Search and RAG Fundamentals

Companion code for Chapter 6 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `chunking.py` | Fixed-size and heading-based chunking. | No |
| `vector_store.py` | A tiny NumPy vector store (library used by the other files). | No |
| `fake_embed.py` | An offline stand-in for embed() - hashed bag of words. | No |
| `policies.py` | The sample company policies. | No |
| `mini_rag.py` | End-to-end mini RAG over the policies. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch06_rag
python chunking.py
python mini_rag.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch06_rag/chunking.py
docker compose run --rm book python ch06_rag/mini_rag.py
```

For the offline store demo and recall@k evaluation, see the code in sections 6.6 and 6.9 of the book; they reuse these modules.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
