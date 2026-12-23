"""Chapter 19 - OpenAI Agents SDK: Agent, Runner, tools, handoffs, guardrails, sessions, tracing.

What it teaches
  The SDK has a small set of nouns. This file runs each of them for real on
  the installed package (openai-agents 0.29.0):
    1. Agent + Runner.run_sync           the loop is inside Runner
    2. @tool (alias of function_tool)    a Python function becomes a FunctionTool
    3. handoffs=[...]                    control moves to another agent
    4. agent.as_tool(...)                the manager keeps control
    5. output_type=PydanticModel         the final answer is a validated object
    6. input / output guardrails         a tripwire raises an exception
    7. SQLiteSession                     the SDK stores and replays the history
    8. tracing                           spans printed by a local processor

How it runs offline
  The SDK lets you pass any object that implements agents.Model as
  Agent(model=...). ScriptedModel below returns prepared ModelResponse
  objects, so Runner, tools, handoffs, guardrails, sessions and tracing are
  the real SDK code and only the language model is replaced. Trace export to
  the OpenAI dashboard is switched off; spans go to a local printer instead.
  With a real key you would delete model=... (or pass a model name) and set
  OPENAI_API_KEY. That path was NOT run here.

Run:  python3 -m chapters.ch19_openai_agents_sdk

To experiment:
  * in part 3, change the scripted call to "transfer_to_math_desk" (no such
    handoff) and read the error the SDK gives the run;
  * in part 6, pass run_in_parallel=False to @input_guardrail: the agent's
    model is then never called when the tripwire fires;
  * in part 7, drop session=... from the second run: the model sees 1 item.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any

from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText
from pydantic import BaseModel

from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrailTripwireTriggered,
    Model,
    ModelResponse,
    OutputGuardrailTripwireTriggered,
    RunContextWrapper,
    Runner,
    SQLiteSession,
    Usage,
    function_tool,
    input_guardrail,
    output_guardrail,
    set_trace_processors,
    trace,
)
from agents.decorators import tool                      # the name the current quickstart uses
from agents.tracing import TracingProcessor

CLOSES = {"ALFA": 120.0, "BANK": 96.0, "GOLD": 61.5}    # made-up tickers, made-up prices


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


# ------------------------------------------------------------ the offline model
class ScriptedModel(Model):
    """Replays prepared replies. One instance per agent.

    A reply is either a str (a final text answer) or a tuple
    (tool_name, args_dict), which the Runner treats exactly like a function
    call from a real model. A handoff is also a function call: its name is
    transfer_to_<agent name in snake case>.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []            # what the SDK sent us, for inspection

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
        n_items = 1 if isinstance(input, str) else len(input)
        self.calls.append({"system": system_instructions, "items": n_items,
                           "tools": [t.name for t in tools],
                           "handoffs": [h.tool_name for h in handoffs]})
        if not self.replies:
            raise RuntimeError("script exhausted: the run made more model calls than replies")
        reply = self.replies.pop(0)
        k = len(self.calls)
        if isinstance(reply, tuple):
            name, args = reply
            item = ResponseFunctionToolCall(type="function_call", id=f"fc_{k}", call_id=f"call_{id(self) % 9973}_{k}",
                                            name=name, arguments=json.dumps(args), status="completed")
        else:
            item = ResponseOutputMessage(
                type="message", id=f"msg_{k}", role="assistant", status="completed",
                content=[ResponseOutputText(type="output_text", text=reply, annotations=[])])
        # Token counts are invented but fixed, so the usage totals below are reproducible.
        usage = Usage(requests=1, input_tokens=40 * n_items, output_tokens=12, total_tokens=40 * n_items + 12)
        return ModelResponse(output=[item], usage=usage, response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError("this chapter uses Runner.run / run_sync only")


# ------------------------------------------------------------ a local trace printer
class PrintSpans(TracingProcessor):
    """Receives every trace and span the SDK creates and prints one line each.

    set_trace_processors([PrintSpans()]) REPLACES the default processor, which
    is the one that uploads to the OpenAI dashboard. So nothing leaves the
    machine and the trace is still visible.
    """

    def __init__(self):
        self.on = False

    def on_trace_start(self, trace_):
        if self.on:
            print(f"  trace  {trace_.name}")

    def on_trace_end(self, trace_):
        pass

    def on_span_start(self, span):
        pass

    def on_span_end(self, span):
        if not self.on:
            return
        d = span.span_data.export()
        label = d.get("name") or d.get("to_agent") or ""
        print(f"    span {d['type']:<10} {label}")

    def shutdown(self):
        pass

    def force_flush(self):
        pass


PRINTER = PrintSpans()


# ------------------------------------------------------------ tools
@tool
def get_close(ticker: str) -> float:
    """Latest close for a ticker.

    Args:
        ticker: Upper-case symbol such as ALFA.
    """
    return CLOSES[ticker]


@function_tool(name_override="pct_change")              # the older name; same function object as @tool
def percent_change(old: float, new: float) -> float:
    """Percent change from old to new."""
    return round((new - old) / old * 100, 2)


# ------------------------------------------------------------ parts
def part1_agent_and_runner():
    say("1. Agent + Runner.run_sync")
    model = ScriptedModel("An agent is a model that calls tools in a loop until the task is done.")
    agent = Agent(name="Assistant", instructions="Answer in one sentence.", model=model)
    result = Runner.run_sync(agent, "What is an agent?")
    print("final_output :", result.final_output)
    print("last_agent   :", result.last_agent.name)
    print("model saw    :", model.calls[0])


def part2_tools():
    say("2. @tool: a function becomes a FunctionTool")
    print("type         :", type(get_close).__name__, "| tool is function_tool:", tool is function_tool)
    print("name         :", get_close.name, "/", percent_change.name)
    print("description  :", get_close.description)
    print("schema       :", json.dumps(get_close.params_json_schema["properties"]))
    model = ScriptedModel(("get_close", {"ticker": "BANK"}), ("get_close", {"ticker": "ALFA"}),
                          ("pct_change", {"old": 96.0, "new": 120.0}),
                          "ALFA closed 25.0% above BANK (120.0 vs 96.0).")
    agent = Agent(name="Quote desk", instructions="Use the tools. Never guess a price.",
                  tools=[get_close, percent_change], model=model)
    result = Runner.run_sync(agent, "How far is ALFA above BANK?", max_turns=6)
    for item in result.new_items:                       # everything the run produced, in order
        if item.type == "tool_call_item":
            print(f"  call    {item.raw_item.name}({item.raw_item.arguments})")
        elif item.type == "tool_call_output_item":
            print(f"  output  {item.output}")
        elif item.type == "message_output_item":
            print(f"  message {result.final_output}")
    u = result.context_wrapper.usage
    print(f"usage        : {u.requests} requests, {u.input_tokens} in, {u.output_tokens} out (scripted counts)")


def part3_handoff():
    say("3. handoffs: control moves, last_agent changes")
    risk_model = ScriptedModel("Risk desk: GOLD is 61.5; a 10% position limit applies.")
    risk = Agent(name="Risk desk", handoff_description="Position limits and risk questions.",
                 instructions="Answer risk questions.", model=risk_model)
    quotes = Agent(name="Quote desk", handoff_description="Prices.", instructions="Give prices.",
                   tools=[get_close], model=ScriptedModel("unused"))
    triage_model = ScriptedModel(("transfer_to_risk_desk", {}))
    triage = Agent(name="Triage", instructions="Route each question to the right desk.",
                   handoffs=[risk, quotes], model=triage_model)
    result = Runner.run_sync(triage, "What is the limit on GOLD?")
    print("triage was offered :", triage_model.calls[0]["handoffs"])
    print("items              :", [i.type for i in result.new_items])
    print("final_output       :", result.final_output)
    print("last_agent         :", result.last_agent.name)
    print("risk desk saw      :", risk_model.calls[0]["items"], "input items (the whole conversation so far)")


def part4_agent_as_tool():
    say("4. agent.as_tool: the manager keeps control")
    analyst_model = ScriptedModel("BANK: 96.0, below its 20-day average.")
    analyst = Agent(name="Analyst", instructions="Describe one ticker in a line.", model=analyst_model)
    manager_model = ScriptedModel(("ask_analyst", {"input": "Describe BANK"}),
                                  "Summary for the client: BANK trades at 96.0, below its 20-day average.")
    manager = Agent(name="Manager", instructions="Delegate research, then write the summary yourself.",
                    tools=[analyst.as_tool(tool_name="ask_analyst", tool_description="Ask the analyst about one ticker.")],
                    model=manager_model)
    result = Runner.run_sync(manager, "Give me a line on BANK.")
    print("final_output  :", result.final_output)
    print("last_agent    :", result.last_agent.name, "(unchanged: a tool call is not a handoff)")
    print("analyst saw   :", analyst_model.calls[0]["items"], "input item (only the tool input, not the chat)")


class Verdict(BaseModel):
    ticker: str
    setup: str
    confidence: float


def part5_output_type():
    say("5. output_type: the final answer is a validated object")
    model = ScriptedModel(json.dumps({"ticker": "ALFA", "setup": "breakout_20d", "confidence": 0.6}))
    agent = Agent(name="Scanner", instructions="Return a verdict.", output_type=Verdict, model=model)
    result = Runner.run_sync(agent, "Check ALFA")
    print("type          :", type(result.final_output).__name__)
    print("final_output  :", result.final_output)
    bad = Agent(name="Scanner", instructions="Return a verdict.", output_type=Verdict,
                model=ScriptedModel("ALFA looks fine"))
    try:
        Runner.run_sync(bad, "Check ALFA")
    except Exception as e:                              # plain text does not parse as Verdict
        print("plain text    :", type(e).__name__)


@input_guardrail
async def no_orders(ctx: RunContextWrapper[None], agent: Agent, user_input) -> GuardrailFunctionOutput:
    """Runs on the first user input. A real one would often call a small, cheap agent."""
    text = user_input if isinstance(user_input, str) else json.dumps(user_input)
    hit = any(w in text.lower() for w in ("buy ", "sell ", "place an order"))
    return GuardrailFunctionOutput(output_info={"order_request": hit}, tripwire_triggered=hit)


@output_guardrail
async def no_promises(ctx: RunContextWrapper[None], agent: Agent, output) -> GuardrailFunctionOutput:
    """Runs on the final output of the last agent."""
    hit = "guaranteed" in str(output).lower()
    return GuardrailFunctionOutput(output_info={"promise": hit}, tripwire_triggered=hit)


def part6_guardrails():
    say("6. guardrails: a tripwire raises an exception")

    def desk(reply):                                    # a fresh scripted model per run
        return Agent(name="Research desk", instructions="Research only. Never trade.",
                     input_guardrails=[no_orders], output_guardrails=[no_promises], model=ScriptedModel(reply))

    ok = Runner.run_sync(desk("ALFA is at a 20-day closing high."), "Is ALFA breaking out?")
    print("clean run        :", ok.final_output)
    print("guardrail result :", ok.input_guardrail_results[0].output.output_info,
          ok.output_guardrail_results[0].output.output_info)
    try:
        Runner.run_sync(desk("unused"), "Buy 500 ALFA at market")
    except InputGuardrailTripwireTriggered as e:
        print("input tripwire   :", type(e).__name__, e.guardrail_result.output.output_info)
    try:
        Runner.run_sync(desk("ALFA is a guaranteed winner."), "Is ALFA breaking out?")
    except OutputGuardrailTripwireTriggered as e:
        print("output tripwire  :", type(e).__name__, e.guardrail_result.output.output_info)


def part7_sessions():
    say("7. sessions: the SDK stores and replays history")
    model = ScriptedModel("ALFA closed at 120.0.", "You asked about ALFA.")
    agent = Agent(name="Assistant", instructions="Be brief.", model=model)
    session = SQLiteSession("user_123")                 # in-memory SQLite; pass a path as 2nd arg to keep it

    async def two_turns():
        r1 = await Runner.run(agent, "Where did ALFA close?", session=session)
        r2 = await Runner.run(agent, "Which ticker did I ask about?", session=session)
        return r1, r2, await session.get_items()

    r1, r2, items = asyncio.run(two_turns())
    print("turn 1 :", r1.final_output, "| model saw", model.calls[0]["items"], "item")
    print("turn 2 :", r2.final_output, "| model saw", model.calls[1]["items"], "items (2 stored + 1 new)")
    print("stored :", [i.get("role") for i in items])
    print("manual alternative: Runner.run(agent, r1.to_input_list() + [new_user_message])")


def part8_tracing():
    say("8. tracing: one trace, a span per step (printed locally)")
    PRINTER.on = True
    risk = Agent(name="Risk desk", instructions="Answer risk questions.",
                 model=ScriptedModel(("get_close", {"ticker": "GOLD"}), "GOLD is 61.5; limit 10%."), tools=[get_close])
    triage = Agent(name="Triage", instructions="Route.", handoffs=[risk],
                   model=ScriptedModel(("transfer_to_risk_desk", {})))
    with trace("handbook-demo"):                        # groups several runs under one trace; optional
        Runner.run_sync(triage, "What is the limit on GOLD?")
    PRINTER.on = False
    print("  (the default processor would upload these to platform.openai.com/traces;")
    print("   set_tracing_disabled(True) or OPENAI_AGENTS_DISABLE_TRACING=1 turns tracing off)")


def main():
    # Replace the default exporter BEFORE any run, so no span is ever sent over the network.
    set_trace_processors([PRINTER])
    part1_agent_and_runner()
    part2_tools()
    part3_handoff()
    part4_agent_as_tool()
    part5_output_type()
    part6_guardrails()
    part7_sessions()
    part8_tracing()


if __name__ == "__main__":
    main()
