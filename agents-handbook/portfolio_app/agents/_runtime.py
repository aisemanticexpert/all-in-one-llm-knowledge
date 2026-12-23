"""How every agent in the app is executed.

One Agent loop (common/agent.py), two possible brains:

  offline  ScriptedLLM plays the model. Its script is written by ordinary
           Python rules in the agent's file, so a run is free, repeatable and
           needs no key. The tools still run for real.
  online   LLM_PROVIDER / LLM_MODEL are set, so a real model reads the same
           system prompt and decides the same tool calls itself.

Safety net for the online path: after the model finishes, the workspace must
hold the records this agent is responsible for. If it does not (the model
skipped a tool, stopped early, hit the step limit), the scripted policy runs
instead and the audit line says so. A model that misbehaves costs a retry, not
a wrong portfolio.
"""
from __future__ import annotations

from dataclasses import dataclass

from common.agent import Agent, RunResult, ScriptedLLM
from portfolio_app import tools as T


@dataclass
class AgentRun:
    agent: str
    note: str                 # the agent's final message
    result: RunResult
    mode: str                 # "scripted", a model name, or "<model> -> scripted fallback"

    def tool_lines(self) -> list[str]:
        return [str(s.detail) for s in self.result.steps if s.kind == "tool"]


def run_agent(name: str, prompt: str, version: str, tools: list, task: str, script: list,
              required: tuple[str, ...] = (), max_steps: int = 6) -> AgentRun:
    ws = T.current()
    for key in required:                       # a stale record from an earlier round must not count
        setattr(ws, key, None)
    mode, res = "scripted", None
    if ws.llm is not None:
        res = Agent(name, prompt, tools, llm=ws.llm, max_steps=max_steps).run(task)
        done = res.stopped == "final" and all(getattr(ws, k) is not None for k in required)
        mode = getattr(ws.llm, "model", "") or ws.llm.name
        if not done:
            mode, res = f"{mode} -> scripted fallback", None
            for key in required:
                setattr(ws, key, None)
    if res is None:
        res = Agent(name, prompt, tools, llm=ScriptedLLM(script), max_steps=max_steps).run(task)
    if ws.audit is not None:
        calls = [str(s.detail) for s in res.steps if s.kind == "model"]
        ws.audit.record(agent=name, action="; ".join(calls) or "answer", inputs={"task": task, "prompt": prompt},
                        outputs={"note": res.output, "tokens": res.tokens, "stopped": res.stopped},
                        model=mode, prompt_version=version)
    return AgentRun(name, res.output, res, mode)
