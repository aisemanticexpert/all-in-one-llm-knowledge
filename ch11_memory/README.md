# Chapter 11: Project 5: Memory-Enabled Conversational Agent

Companion code for Chapter 11 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `memory_agent.py` | Short-term buffer, rolling summary and SQLite long-term memory. Interactive: /forget <topic>, /quit. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch11_memory
python memory_agent.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch11_memory/memory_agent.py
```

Creates `memories.db` in this folder.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
