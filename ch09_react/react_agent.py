# file: ch09_react/react_agent.py
"""Project 3: a ReAct agent with budgets, self-critique and graceful degradation."""
import itertools
import json
import logging
import time
from dataclasses import dataclass, field

import openai
from pydantic import BaseModel, Field

from llm import client, MODEL

log = logging.getLogger("react")  # our own logger, so library logs stay quiet
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())
REFLECT_EVERY = 3     # inject a reflection prompt every N steps
MAX_CRITIQUES = 1     # how many times the critic may send a draft back
MAX_TOOL_ERRORS = 3   # consecutive tool errors before we stop


@dataclass
class AgentResult:
    status: str  # "complete" or "partial: <reason>"
    answer: str
    steps: int
    tokens: int
    trace: list = field(default_factory=list)


# ---------- Tools (mock back-office systems) ----------
class Step(BaseModel):
    thought: str = Field(description="One sentence: why you take this action now")


class GetOrder(Step):
    """Get an order's status, customer tier and tracking id."""
    order_id: str


class TrackShipment(Step):
    """Get the carrier's latest status for a tracking id."""
    tracking_id: str


class CompensationPolicy(Step):
    """Look up the compensation rule for a loyalty tier and a delay in days."""
    tier: str
    delay_days: int


_carrier_calls = itertools.count()  # counts calls to the flaky carrier API


def track_shipment(tracking_id: str) -> dict:
    if next(_carrier_calls) == 0:  # the very first call times out
        raise TimeoutError("carrier API did not respond in 5s")
    return {"tracking_id": tracking_id, "status": "held at depot",
            "reason": "incomplete address", "delay_days": 4}


def compensation_policy(tier: str, delay_days: int) -> dict:
    pct = {"gold": 15, "silver": 10}.get(tier.lower(), 5)
    return {"voucher_percent": pct if delay_days >= 3 else 0, "free_reship": True}


TOOLS_IMPL = {  # name -> (argument model, function)
    "get_order": (GetOrder, lambda order_id: {
        "order_id": order_id, "status": "shipped", "customer_tier": "gold",
        "tracking_id": "TRK-889", "promised": "2026-09-18"}),
    "track_shipment": (TrackShipment, track_shipment),
    "compensation_policy": (CompensationPolicy, compensation_policy),
}
TOOLS = [openai.pydantic_function_tool(m, name=n) for n, (m, _) in TOOLS_IMPL.items()]


def run_tool(name: str, raw_args: str) -> str:
    """Run a tool and return the observation. Errors are observations too."""
    try:
        model, func = TOOLS_IMPL[name]
        args = model.model_validate_json(raw_args).model_dump(exclude={"thought"})
        return json.dumps(func(**args))
    except Exception as e:  # unknown tool, bad args, or the tool itself failed
        return f"ERROR: {type(e).__name__}: {e}"


# ---------- Self-critique ----------
class Critique(BaseModel):
    meets_goal: bool
    issues: list[str]


def critique(goal: str, draft: str, trace: list) -> tuple[Critique, int]:
    evidence = "\n".join(t["observation"] for t in trace)
    completion = client.chat.completions.parse(
        model=MODEL, response_format=Critique, messages=[
            {"role": "system", "content": "You are a strict reviewer. Does the "
             "draft answer every part of the goal, using only facts from the "
             "observations? List concrete issues (empty list if none)."},
            {"role": "user", "content": f"GOAL:\n{goal}\n\nOBSERVATIONS:\n"
             f"{evidence}\n\nDRAFT:\n{draft}"}])
    verdict = completion.choices[0].message.parsed or Critique(  # None = refusal
        meets_goal=True, issues=[])
    return verdict, completion.usage.total_tokens


SYSTEM = ("You are an operations agent for an online store. Work step by step: "
          "think, call ONE tool, read the observation, repeat. If a tool fails, "
          "retry once or work around it. When done, reply with the final answer.")


def run_agent(goal: str, max_steps: int = 8, max_tokens: int = 40_000,
              max_seconds: float = 120.0) -> AgentResult:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": goal}]
    trace, cache = [], {}
    tokens, errors_in_row, critiques = 0, 0, 0
    start, stop_reason = time.monotonic(), "step limit reached"
    for step in range(1, max_steps + 1):
        if tokens > max_tokens or time.monotonic() - start > max_seconds:
            stop_reason = "token or time budget exhausted"
            break
        if step > 1 and (step - 1) % REFLECT_EVERY == 0:  # periodic reflection
            messages.append({"role": "user", "content": "Reflect: what do you know "
                             "so far, what is missing, and should your plan change?"})
        resp = client.chat.completions.create(  # one action per step, as in ReAct
            model=MODEL, messages=messages, tools=TOOLS, parallel_tool_calls=False)
        tokens += resp.usage.total_tokens
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:  # a draft final answer: critique before accepting
            verdict, used = critique(goal, msg.content or "", trace)
            tokens += used
            log.info("[step %d] Critique: ok=%s issues=%s", step,
                     verdict.meets_goal, verdict.issues)
            if verdict.meets_goal or critiques >= MAX_CRITIQUES:
                status = "complete" if verdict.meets_goal else "complete, unverified"
                return AgentResult(status, msg.content or "", step, tokens, trace)
            critiques += 1
            messages.append({"role": "user", "content": "A reviewer found issues: "
                             f"{verdict.issues}. Fix them, using tools if needed."})
            continue
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            thought = args.pop("thought", "")
            key = tc.function.name + json.dumps(args, sort_keys=True)
            if key in cache:  # loop detection: this exact call already succeeded
                obs = f"NOTE: you already made this call. Result was: {cache[key]}"
            else:
                obs = run_tool(tc.function.name, tc.function.arguments)
                if not obs.startswith("ERROR"):
                    cache[key] = obs
            errors_in_row = errors_in_row + 1 if obs.startswith("ERROR") else 0
            log.info("[step %d] Thought: %s\n  Action: %s(%s)\n  Observation: %s",
                     step, thought, tc.function.name, args, obs)
            trace.append({"step": step, "action": tc.function.name, "observation": obs})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": obs})
        if errors_in_row >= MAX_TOOL_ERRORS:
            stop_reason = "repeated tool errors"
            break
    return degrade(messages, stop_reason, step, tokens, trace)


def degrade(messages, reason: str, steps: int, tokens: int, trace) -> AgentResult:
    """Out of budget or stuck: return the best honest partial answer."""
    messages.append({"role": "user", "content": f"STOP ({reason}). Do not call "
                     "tools. Give your best partial answer and list what is "
                     "still unknown."})
    answer = ""
    try:
        resp = client.chat.completions.create(model=MODEL, messages=messages,
                                              tools=TOOLS, tool_choice="none")
        answer = resp.choices[0].message.content or ""
        tokens += resp.usage.total_tokens
    except openai.OpenAIError as e:
        log.warning("Summary call failed: %s", e)
    if not answer:  # even the summary failed: hand back the raw facts
        answer = "Facts gathered: " + "; ".join(t["observation"] for t in trace)
    return AgentResult(f"partial: {reason}", answer, steps, tokens, trace)


if __name__ == "__main__":
    goal = ("Order A1043 has not arrived and the customer is upset. Find out why, "
            "and recommend compensation according to our policy.")
    result = run_agent(goal)
    print(f"\nSTATUS: {result.status} | steps={result.steps} tokens={result.tokens}")
    print(result.answer)
