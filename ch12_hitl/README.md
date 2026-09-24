# Chapter 12: Project 6: Human-in-the-Loop Approval Agent

Companion code for Chapter 12 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `approval_agent.py` | Refund agent that pauses for approval and keeps a hash-chained audit log. Interactive. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch12_hitl
python approval_agent.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch12_hitl/approval_agent.py
```

Creates `refund_desk.db` in this folder.

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
