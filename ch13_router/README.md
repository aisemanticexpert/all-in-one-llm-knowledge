# Chapter 13: Project 7: Cost-Aware Agent Router

Companion code for Chapter 13 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `router.py` | Token budgets, complexity routing, confidence cascade and a cost report. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch13_router
python router.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch13_router/router.py
```

Creates `router_calls.db` in this folder.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
