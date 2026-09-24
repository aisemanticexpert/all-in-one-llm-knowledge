# Chapter 7: Project 1: Structured Output Agent

Companion code for Chapter 7 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `claims_agent.py` | Extract validated insurance claims from emails; retries and JSON failure logs. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch07_structured
python claims_agent.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch07_structured/claims_agent.py
```

Creates `validation_failures.jsonl` in this folder.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
