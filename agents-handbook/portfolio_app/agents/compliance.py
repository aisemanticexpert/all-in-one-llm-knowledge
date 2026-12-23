"""Compliance agent: PASS or FAIL against the IPS and the house limits.

The verdict is computed by tools.check_rules, in code. The agent's only
freedom is how it words the reasons. The coordinator reads the verdict from
the workspace record, never from this agent's text, so a model that writes
"PASS" over a failed check changes nothing.
"""
from __future__ import annotations

from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "compliance/1.0.0"
PROMPT = """You are the compliance agent. Call check_compliance once.
Reply with the verdict exactly as the tool returned it (PASS or FAIL), then one line per failed rule
with the rule and the measured value. If nothing failed, say how many rules were checked.
You cannot waive, soften or reinterpret a rule, and you do not suggest trades.
Education, not investment advice."""
TOOLS = [T.check_compliance]


def run() -> AgentRun:
    ws = T.current()

    def final(_messages) -> str:
        c = ws.compliance
        if c.passed:
            return f"PASS: all {len(c.checks)} rules hold (round {c.round})."
        return f"FAIL (round {c.round}): " + "; ".join(f"{x.rule}: {x.detail}" for x in c.failures())

    return run_agent("compliance", PROMPT, PROMPT_VERSION, TOOLS, "Check the current proposal.",
                     [{"tool": "check_compliance", "args": {}}, final], required=("compliance",))
