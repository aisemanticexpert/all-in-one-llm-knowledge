"""A small agent runtime shared by the chapters (the one Chapter 5 builds step by step).

    Agent  = instructions (system message) + tools + a loop around an LLM
    Tool   = a Python function + a JSON schema the model can read
    run()  = call model -> run requested tools -> feed results back -> repeat

It works with any `common.llm` client. `ScriptedLLM` replays a fixed list of
replies so an example behaves the same on every machine and costs nothing.
"""
from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, get_type_hints

from common.llm import BaseLLM, LLMResponse, get_llm

_JSON_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable[..., Any]
    writes: bool = False          # True = changes the outside world; guard it

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def __call__(self, **kwargs) -> Any:
        return self.fn(**kwargs)


def tool(fn: Callable | None = None, *, name: str | None = None, writes: bool = False):
    """Turn a typed, documented function into a Tool.

        @tool
        def get_price(ticker: str) -> float:
            '''Latest close for a ticker.'''
    """
    def wrap(f: Callable) -> Tool:
        hints = get_type_hints(f)
        props, required = {}, []
        for pname, p in inspect.signature(f).parameters.items():
            props[pname] = {"type": _JSON_TYPES.get(hints.get(pname, str), "string")}
            if p.default is inspect.Parameter.empty:
                required.append(pname)
        schema = {"type": "object", "properties": props, "required": required}
        return Tool(name or f.__name__, (f.__doc__ or "").strip(), schema, f, writes)
    return wrap(fn) if fn else wrap


class ScriptedLLM(BaseLLM):
    """Replays prepared replies in order. Each item is either a string (final
    text), a dict {"tool": name, "args": {...}} (one tool call), or a callable
    taking the message list and returning one of those."""
    name = "scripted"

    def __init__(self, script: list):
        self.script, self.i, self.calls = list(script), 0, []

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512, json_schema=None):
        self.calls.append([dict(m) for m in messages])
        step = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        if callable(step):
            step = step(messages)
        usage = {"prompt_tokens": sum(len(str(m["content"]).split()) for m in messages),
                 "completion_tokens": len(str(step).split())}
        if isinstance(step, dict) and "tool" in step:
            return LLMResponse("", [{"name": step["tool"], "arguments": step.get("args", {})}], usage, self.name)
        if isinstance(step, (dict, list)):
            step = json.dumps(step)
        return LLMResponse(str(step), [], usage, self.name)


@dataclass
class Step:
    kind: str                     # "model" | "tool" | "final" | "stop"
    detail: Any
    ms: float = 0.0


@dataclass
class RunResult:
    output: str
    messages: list[dict]
    steps: list[Step] = field(default_factory=list)
    tokens: int = 0
    stopped: str = "final"        # final | max_steps | denied

    def trace(self) -> str:
        out = []
        for i, s in enumerate(self.steps, 1):
            out.append(f"{i:>2}. {s.kind:<5} {str(s.detail)[:100]}")
        return "\n".join(out)


@dataclass
class Agent:
    name: str
    instructions: str
    tools: list[Tool] = field(default_factory=list)
    llm: BaseLLM | None = None
    max_steps: int = 8
    approve: Callable[[Tool, dict], bool] | None = None   # asked before any tool with writes=True

    def run(self, task: str, history: list[dict] | None = None) -> RunResult:
        llm = self.llm or get_llm()
        by_name = {t.name: t for t in self.tools}
        messages = [{"role": "system", "content": self.instructions}, *(history or []),
                    {"role": "user", "content": task}]
        res = RunResult("", messages)
        for _ in range(self.max_steps):
            t0 = time.perf_counter()
            reply = llm.chat(messages, tools=[t.spec() for t in self.tools] or None)
            res.tokens += sum(v for v in reply.usage.values() if isinstance(v, (int, float)))
            if not reply.tool_calls:                         # no tool wanted = the answer
                messages.append({"role": "assistant", "content": reply.text})
                res.steps.append(Step("final", reply.text, (time.perf_counter() - t0) * 1e3))
                res.output = reply.text
                return res
            for call in reply.tool_calls:
                res.steps.append(Step("model", f"call {call['name']}({call['arguments']})"))
                messages.append({"role": "assistant", "content": json.dumps({"tool_call": call})})
                t = by_name.get(call["name"])
                if t is None:
                    obs = f"error: unknown tool {call['name']}"
                elif t.writes and self.approve and not self.approve(t, call["arguments"]):
                    obs = "denied: a human did not approve this action"
                    res.stopped = "denied"
                else:
                    try:
                        obs = t(**call["arguments"])
                    except Exception as e:                   # the model should see errors and recover
                        obs = f"error: {type(e).__name__}: {e}"
                obs = obs if isinstance(obs, str) else json.dumps(obs, default=str)
                res.steps.append(Step("tool", f"{call['name']} -> {obs}"))
                messages.append({"role": "tool", "content": obs})
        res.stopped = "max_steps"
        res.steps.append(Step("stop", f"hit max_steps={self.max_steps}"))
        res.output = "Stopped: step limit reached before a final answer."
        return res

    def as_tool(self, description: str | None = None) -> Tool:
        """Expose this agent to another agent as a single tool (agents-as-tools)."""
        def call(task: str) -> str:
            return self.run(task).output
        return Tool(self.name, description or self.instructions[:120],
                    {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}, call)


if __name__ == "__main__":
    @tool
    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b

    agent = Agent("calc", "You are a careful calculator. Use tools for arithmetic.", [add],
                  llm=ScriptedLLM([{"tool": "add", "args": {"a": 2, "b": 3}}, "2 + 3 = 5"]))
    r = agent.run("What is 2 + 3?")
    print(r.output)
    print(r.trace())
