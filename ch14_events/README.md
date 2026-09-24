# Chapter 14: Project 8: Event-Triggered Automation Agent

Companion code for Chapter 14 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `app.py` | FastAPI webhook server + worker: HMAC, idempotency, retries, dead letters. | Yes |
| `send_events.py` | Sends signed test events (duplicate, forged, poison, flaky) to the server. | No |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch14_events
uvicorn app:app --port 8000
python send_events.py
```

With Docker, from the repository root:

```bash
docker compose up events   # then, in a second terminal: docker compose run --rm book python ch14_events/send_events.py
```

Run the two commands in two terminals. Docker: `docker compose up events`, then `docker compose run --rm book python ch14_events/send_events.py`. Needs SQLite 3.35+ (bundled with Python 3.11+ on most systems).

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
