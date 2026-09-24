# Chapter 15: Project 9: Multi-Agent Debate System

Companion code for Chapter 15 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `debate.py` | Three debaters, a critic, three voting schemes and a calibrated aggregator. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch15_debate
python debate.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch15_debate/debate.py
```

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
