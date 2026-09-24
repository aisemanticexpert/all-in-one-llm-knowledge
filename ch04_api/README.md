# Chapter 4: Talking to an LLM: The OpenAI API and Prompt Engineering

Companion code for Chapter 4 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `hello.py` | Your first API call. | Yes |
| `chat_loop.py` | A chat loop that resends history (type quit to exit). | Yes |
| `stream.py` | Streaming tokens as they are generated. | Yes |
| `retry.py` | Exponential backoff with jitter around chat(). | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch04_api
python hello.py
python chat_loop.py
python stream.py
python retry.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch04_api/hello.py
docker compose run --rm book python ch04_api/chat_loop.py
docker compose run --rm book python ch04_api/stream.py
docker compose run --rm book python ch04_api/retry.py
```

The shared helper `llm.py` introduced in this chapter lives in the repository root.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
