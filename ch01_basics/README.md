# Chapter 1: What Is a Large Language Model?

Companion code for Chapter 1 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `bigram.py` | A 40-line bigram language model that predicts the next word. | No |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch01_basics
python bigram.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch01_basics/bigram.py
```

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
