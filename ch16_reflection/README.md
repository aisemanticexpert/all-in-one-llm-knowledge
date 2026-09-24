# Chapter 16: Project 10: Self-Reflection Agent with Auto-Eval

Companion code for Chapter 16 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `reflect.py` | Generate SQL, check it, judge it, turn critique into constraints, log metrics. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch16_reflection
python reflect.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch16_reflection/reflect.py
```

Creates `reflection_log.jsonl` in this folder.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
