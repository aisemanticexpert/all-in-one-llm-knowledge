# Chapter 9: Project 3: ReAct Planning Agent

Companion code for Chapter 9 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `react_agent.py` | ReAct loop with step/token/time budgets, self-critique and graceful degradation. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch09_react
python react_agent.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch09_react/react_agent.py
```

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
