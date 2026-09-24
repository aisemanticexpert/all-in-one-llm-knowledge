# Chapter 17: Project 11: Production Agent with Observability

Companion code for Chapter 17 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `observability.py` | Tracer, cost, dashboards, loop detection and alerting (library). | No |
| `app.py` | Support agent with canary routing and automatic rollback. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch17_production
python app.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch17_production/app.py
```

Creates `traces.jsonl` and `registry.json`. Optional real tracing with Arize Phoenix or LangSmith is described in section 17.4 of the book.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
