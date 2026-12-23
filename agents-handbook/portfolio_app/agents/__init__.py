"""One file per agent. Each file holds the agent's system prompt (PROMPT), its
prompt version, its tool list (TOOLS, kept as short as the job allows) and a
run() function. `_runtime.run_agent` executes any of them, offline or online."""
