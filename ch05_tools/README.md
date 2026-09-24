# Chapter 5: Tool Calling: From Chatbot to Agent

Companion code for Chapter 5 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `tools.py` | A mock weather tool and a safe calculator (runs offline). | No |
| `agent.py` | The complete tool-calling loop with a max-steps guard. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch05_tools
python tools.py
python agent.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch05_tools/tools.py
docker compose run --rm book python ch05_tools/agent.py
```

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
