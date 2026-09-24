# Chapter 10: Project 4: Multi-Tool Orchestration Agent

Companion code for Chapter 10 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `toolkit.py` | Tool registry, capability routing and conflict resolution (library). | No |
| `orchestrator.py` | Permission-scoped, parallel tool orchestration demo. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch10_orchestration
python orchestrator.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch10_orchestration/orchestrator.py
```

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
