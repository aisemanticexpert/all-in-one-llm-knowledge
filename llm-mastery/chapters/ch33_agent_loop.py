"""Chapter 33 - Agents 101: a ReAct agent loop from scratch.

Agent = LLM (decides) + tools (act) + loop (observe -> think -> act) + memory.
The model NEVER runs a tool. It returns a structured tool call; this code runs
it and feeds the result back. The loop stops when:
  1. the model answers without asking for a tool   (natural stop / end_turn)
  2. the step budget is used up                    (max_steps)
  3. a tool is marked dangerous and no human approved it

Demo 1 uses MockLLM (offline, picks a tool by keyword overlap).
Demo 2 uses ScriptedLLM: a replay of what a real model does on a 2-tool task,
so you can read every message of a multi-step ReAct trajectory.
With LLM_PROVIDER set (openai / anthropic / ollama) demo 1 uses a real model.

Run:  python3 -m chapters.ch33_agent_loop
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from common.llm import BaseLLM, LLMResponse, get_llm

# ------------------------------------------------------------ tools
POLICIES = {"POL-77": {"holder": "Maria Lopez", "deductible": 1000, "limit": 400000, "status": "active"}}
CLAIMS = {"CLM-101": {"policy": "POL-77", "loss": 13500}}


@dataclass
class Tool:
    name: str
    description: str            # written for the model: what, when, input format
    parameters: dict            # JSON Schema of the arguments
    fn: Callable
    dangerous: bool = False     # needs human approval (payments, deletes, emails)

    def spec(self) -> dict:     # what the model sees: never the Python function
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


TOOLS = {t.name: t for t in [
    Tool("get_policy", "Look up an insurance policy by its id, e.g. POL-77. Returns holder, deductible, limit.",
         {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
         lambda id: POLICIES.get(id, {"error": f"no policy {id}"})),
    Tool("get_claim", "Look up a claim by its id, e.g. CLM-101. Returns policy id and loss amount.",
         {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
         lambda id: CLAIMS.get(id, {"error": f"no claim {id}"})),
    Tool("pay_claim", "Send a payment for a claim. Irreversible.",
         {"type": "object", "properties": {"id": {"type": "string"}, "amount": {"type": "number"}},
          "required": ["id", "amount"]},
         lambda id, amount: {"paid": amount, "claim": id}, dangerous=True),
]}


# ------------------------------------------------------------ memory
@dataclass
class Memory:
    short_term: list = field(default_factory=list)    # this conversation (goes into the prompt)
    long_term: dict = field(default_factory=dict)     # survives across sessions (a DB in real life)
    episodes: list = field(default_factory=list)      # past runs, reusable as few-shot examples


def observation(llm: BaseLLM, name: str, result) -> dict:
    """Tool result goes back as the next message. OpenAI-style APIs need a
    tool_call_id for role='tool'; to stay provider-agnostic we send it as a
    user turn there. MockLLM and our Anthropic adapter accept role='tool'."""
    role = "user" if llm.name == "openai_compat" else "tool"
    return {"role": role, "content": f"Observation from {name}: {json.dumps(result)}"}


def run_agent(llm: BaseLLM, task: str, mem: Memory, max_steps: int = 6,
              approve: Callable[[str, dict], bool] = lambda n, a: False, verbose=True) -> str:
    system = ("You are a claims assistant. Think step by step. Use a tool when you need a fact. "
              "When you have the answer, reply in plain text without calling a tool.")
    msgs = [{"role": "system", "content": system}, *mem.short_term, {"role": "user", "content": task}]
    specs = [t.spec() for t in TOOLS.values()]
    for step in range(1, max_steps + 1):
        resp = llm.chat(msgs, tools=specs, temperature=0)
        if not resp.tool_calls:                                   # 1. natural stop
            if verbose:
                print(f"  step {step}: FINAL  {resp.text}")
            mem.short_term += [{"role": "user", "content": task}, {"role": "assistant", "content": resp.text}]
            mem.episodes.append({"task": task, "steps": step, "answer": resp.text})
            return resp.text
        msgs.append({"role": "assistant", "content": resp.text or json.dumps(resp.tool_calls)})
        for call in resp.tool_calls:
            tool = TOOLS.get(call["name"])
            if tool is None:
                result = {"error": f"unknown tool {call['name']}"}           # let the model self-correct
            elif tool.dangerous and not approve(tool.name, call["arguments"]):
                result = {"error": "human approval required, action not taken"}  # 3. guard
            else:
                try:
                    result = tool.fn(**call["arguments"])
                except Exception as e:                                        # bad args -> tell the model
                    result = {"error": str(e)}
            if verbose:
                print(f"  step {step}: ACT    {call['name']}({call['arguments']}) -> {result}")
            msgs.append(observation(llm, call["name"], result))
    return "Stopped: step budget used up."                                   # 2. max_steps


class ScriptedLLM(BaseLLM):
    """Replays a fixed list of responses: a recording of a real model's ReAct run."""
    name = "scripted"

    def __init__(self, script: list[LLMResponse]):
        self.script = list(script)

    def chat(self, messages, tools=None, **kw):
        return self.script.pop(0) if self.script else LLMResponse("(script ended)")


def main():
    llm = get_llm()
    print(f"Demo 1 ({llm.name}): one tool call, then answer")
    run_agent(llm, "What is the deductible on policy POL-77?", Memory())

    print("\nDemo 2 (scripted ReAct trajectory): claim -> policy -> compute -> try to pay")
    script = [
        LLMResponse("Thought: I need the claim first.", [{"name": "get_claim", "arguments": {"id": "CLM-101"}}]),
        LLMResponse("Thought: the claim is on POL-77, get the deductible.",
                    [{"name": "get_policy", "arguments": {"id": "POL-77"}}]),
        LLMResponse("Thought: 13,500 - 1,000 = 12,500. Pay it.",
                    [{"name": "pay_claim", "arguments": {"id": "CLM-101", "amount": 12500}}]),
        LLMResponse("Payable is 12,500 (loss 13,500 minus 1,000 deductible). "
                    "Payment needs human approval, so it was not sent."),
    ]
    mem = Memory()
    run_agent(ScriptedLLM(script), "How much should we pay on CLM-101? Pay it.", mem)
    print("  episodic memory:", mem.episodes)

    print("\nDemo 3: a model that never stops -> step budget")
    looping = ScriptedLLM([LLMResponse("", [{"name": "get_claim", "arguments": {"id": "CLM-101"}}])] * 10)
    print("  ->", run_agent(looping, "loop forever", Memory(), max_steps=3, verbose=False))


if __name__ == "__main__":
    main()
