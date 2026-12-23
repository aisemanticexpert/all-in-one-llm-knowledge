"""Chapter 12 - Structured output and runtime context.

What it teaches
  Two things a program around an agent always needs.
  A. An answer it can use without parsing prose: response_format=<schema>.
     The agent returns a validated object under result["structured_response"].
       1. a Pydantic model as the schema
       2. what the model is really asked to do (ToolStrategy: call a tool named
          after the schema) and what ProviderStrategy does instead
       3. a wrong answer: the validation error goes back and the model retries
       4. tools and structured output in the same agent
  B. Data that belongs to THIS call and must not sit in the prompt: the user
     id, limits, a database handle. context_schema + invoke(..., context=...).
       5. ToolRuntime: what a tool can read (context, state, store, tool_call_id)
       6. two users, one agent, each sees only their own holdings
       7. the model never saw the user id: proof from the tool schema
       8. a system prompt built per request from context (@dynamic_prompt)

Run:  python3 -m chapters.ch12_structured_output      (needs Python 3.11+)

What ran for real here
  All of it, on langchain 1.7.1 / langgraph 1.3.6, with a fake chat model that
  replays replies written in this file. Schema validation, the retry, the store
  and the runtime injection are the real library code. ProviderStrategy ran
  against the fake too (it parsed JSON text from the reply); with a real model
  it uses the provider's native JSON-schema mode, which was not exercised here.

Experiments
  * Make the first scripted Trade valid and count the messages again.
  * Pass ToolStrategy(Trade, handle_errors=False) and read the exception.
  * Call invoke() without context= and read the error.
  * Add a field `note: str | None = None` to Trade and print the schema.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from typing import Literal

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt, wrap_model_call
from langchain.agents.structured_output import ProviderStrategy, ToolStrategy
from langchain.messages import AIMessage, HumanMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel, Field

warnings.simplefilter("ignore")


class ToolFake(GenericFakeChatModel):
    """Fake chat model that accepts bind_tools and records the tool names."""

    def bind_tools(self, tools, **kwargs):
        names = [t["function"]["name"] if isinstance(t, dict) else t.name for t in tools]
        self.__dict__.setdefault("bound", []).append(names)
        return self


def fake(*replies):
    return ToolFake(messages=iter(list(replies)))


def call(name: str, args: dict, id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id, "type": "tool_call"}])


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


# ------------------------------------------------------------------ A. schema
class Trade(BaseModel):
    """One trade instruction taken from the user's text."""

    ticker: str = Field(description="upper-case symbol, e.g. ALFA")
    side: Literal["buy", "sell"]
    qty: int = Field(gt=0, description="number of shares")


def structured_basic():
    say("1. response_format=Trade")
    model = fake(call("Trade", {"ticker": "ALFA", "side": "buy", "qty": 10}))
    agent = create_agent(model, tools=[], response_format=Trade)
    result = agent.invoke({"messages": [HumanMessage("please buy ten ALFA")]})
    trade = result["structured_response"]
    print("keys of result      :", list(result))
    print("structured_response :", repr(trade))
    print("use it like an object:", trade.qty * 2, "| as a dict:", trade.model_dump())
    return model, result


def what_the_model_saw(model, result):
    say("2. what happened underneath (ToolStrategy)")
    print("tools bound to the model:", model.bound[-1], "<- the schema, dressed as a tool")
    for m in result["messages"]:
        print(f"  {m.type:6} {m.content or m.tool_calls}")
    props = Trade.model_json_schema()["properties"]
    print("schema sent as the tool's parameters:", json.dumps(props)[:150], "...")

    # ProviderStrategy: no fake tool. The reply's text must be JSON for the schema.
    agent = create_agent(fake(AIMessage(content='{"ticker": "BANK", "side": "sell", "qty": 3}')),
                         tools=[], response_format=ProviderStrategy(Trade))
    r = agent.invoke({"messages": [HumanMessage("sell three BANK")]})
    print("ProviderStrategy(Trade) ->", repr(r["structured_response"]), "| messages:", [m.type for m in r["messages"]])


def structured_retry():
    say("3. a wrong answer is sent back and retried")
    model = fake(call("Trade", {"ticker": "ALFA", "side": "hold", "qty": -1}),
                 call("Trade", {"ticker": "ALFA", "side": "buy", "qty": 10}, id="call_2"))
    agent = create_agent(model, tools=[], response_format=ToolStrategy(Trade))  # handle_errors=True
    result = agent.invoke({"messages": [HumanMessage("buy ten ALFA")]})
    error_text = result["messages"][2].content
    print("try 1: side='hold', qty=-1")
    print("  tool message back to the model:", error_text.splitlines()[0][:76])
    for line in error_text.splitlines()[1:]:
        if line.startswith(("side", "qty")) or "Input should" in line:
            print("   ", line.strip()[:90])
    print("try 2:", repr(result["structured_response"]))

    strict = create_agent(fake(call("Trade", {"ticker": "ALFA", "side": "hold", "qty": -1})),
                          tools=[], response_format=ToolStrategy(Trade, handle_errors=False))
    try:
        strict.invoke({"messages": [HumanMessage("buy ten ALFA")]})
    except Exception as e:
        print("handle_errors=False ->", type(e).__name__, "(raised to your code, no retry)")
    return result


# ------------------------------------------------------------------ B. context
@dataclass
class Ctx:
    """Facts about THIS call. Your code fills it in. The model never sees it."""

    user_id: str
    max_qty: int = 100


STORE = InMemoryStore()
STORE.put(("holdings", "u42"), "ALFA", {"qty": 30})
STORE.put(("holdings", "u42"), "GOLD", {"qty": 12})
STORE.put(("holdings", "u7"), "BANK", {"qty": 5})


@tool
def my_holdings(runtime: ToolRuntime[Ctx]) -> str:
    """List the shares the current user holds."""
    user = runtime.context.user_id  # from invoke(..., context=Ctx(...))
    items = runtime.store.search(("holdings", user))  # the store given to create_agent(store=...)
    rows = ", ".join(f"{i.key} {i.value['qty']}" for i in items) or "nothing"
    return (f"{user} holds {rows} "
            f"[messages so far={len(runtime.state['messages'])}, tool_call_id={runtime.tool_call_id}]")


@dynamic_prompt
def limits_prompt(request: ModelRequest) -> str:
    # Runs before every model call. Its return value is the system prompt.
    return f"You are a paper-trading assistant. Never order more than {request.runtime.context.max_qty} shares."


def runtime_context():
    say("4. ToolRuntime: what a tool can read")
    fields = list(ToolRuntime.__dataclass_fields__)
    print("ToolRuntime fields:", fields)
    print("my_holdings.args  :", my_holdings.args, "<- runtime is hidden from the model")

    say("5. two users, one agent definition")
    prompts = []

    @wrap_model_call
    def spy(request, handler):  # records what the model is really sent
        prompts.append((request.system_prompt, [m.content for m in request.messages]))
        return handler(request)

    def build():
        return create_agent(fake(call("my_holdings", {}), AIMessage(content="Listed.")),
                            tools=[my_holdings], context_schema=Ctx, store=STORE,
                            middleware=[limits_prompt, spy])

    out = {}
    for ctx in (Ctx(user_id="u42"), Ctx(user_id="u7", max_qty=20)):
        r = build().invoke({"messages": [HumanMessage("what do I hold?")]}, context=ctx)
        out[ctx.user_id] = r["messages"][2].content
        print(f"  context={ctx}\n    tool -> {out[ctx.user_id]}")

    say("6. what the model was sent")
    for system_prompt, msgs in (prompts[0], prompts[2]):
        print("  system:", system_prompt, "| messages:", msgs)
    print("  'u42' in anything the model saw before the tool ran:",
          any("u42" in str(p) for p in (prompts[0], prompts[2])))

    try:
        build().invoke({"messages": [HumanMessage("what do I hold?")]})
    except Exception as e:
        print("invoke() without context= ->", type(e).__name__ + ":", e)
    return out


def tools_plus_structured():
    say("7. tool call first, structured answer last")
    model = fake(call("my_holdings", {}),
                 call("Trade", {"ticker": "ALFA", "side": "sell", "qty": 30}, id="call_2"))
    agent = create_agent(model, tools=[my_holdings], context_schema=Ctx, store=STORE,
                         response_format=ToolStrategy(Trade, tool_message_content="Trade captured."))
    r = agent.invoke({"messages": [HumanMessage("sell all my ALFA")]}, context=Ctx(user_id="u42"))
    print("tools bound :", model.bound[-1])
    print("messages    :", [m.type for m in r["messages"]], "| last:", repr(r["messages"][-1].content))
    print("result      :", repr(r["structured_response"]))
    return r


def main():
    model, result = structured_basic()
    assert isinstance(result["structured_response"], Trade)
    what_the_model_saw(model, result)
    assert structured_retry()["structured_response"].side == "buy"
    out = runtime_context()
    assert "ALFA 30" in out["u42"] and "BANK 5" in out["u7"] and "ALFA" not in out["u7"]
    assert tools_plus_structured()["structured_response"].qty == 30
    print("\nOK")


if __name__ == "__main__":
    main()
