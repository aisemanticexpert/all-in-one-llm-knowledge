# Chapter 2: Tokens, Embeddings and the Transformer

Companion code for Chapter 2 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `count_tokens.py` | Count tokens with tiktoken (downloads the vocabulary once, needs internet). | No |
| `cosine.py` | Cosine similarity and the king - man + woman analogy with toy vectors. | No |
| `attention.py` | Scaled dot-product self-attention from scratch in NumPy. | No |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch02_transformer
python count_tokens.py
python cosine.py
python attention.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch02_transformer/count_tokens.py
docker compose run --rm book python ch02_transformer/cosine.py
docker compose run --rm book python ch02_transformer/attention.py
```

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
