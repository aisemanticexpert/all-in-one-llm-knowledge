"""Chapter 10 - LangChain basics.

What it teaches
  LangChain gives every chat model the same four things, whatever the vendor:
      1. one way to build it        init_chat_model("provider:model")
      2. one set of message classes  SystemMessage, HumanMessage, AIMessage, ToolMessage
      3. one way to call it         .invoke()  .stream()  .batch()
      4. one way to describe tools  @tool  +  model.bind_tools([...])
  This file walks through each one and prints what the objects really contain,
  then runs the tool loop BY HAND: the model asks for a tool, your code runs it,
  a ToolMessage carries the result back, the model answers. Chapter 11 hands
  that loop to create_agent.

Run:  python3 -m chapters.ch10_langchain_basics      (needs Python 3.11+)

What ran for real here
  Everything prints from the installed langchain 1.7.1 / langchain-core 1.9.6.
  The model is a FAKE that replays replies written in this file, so no network
  and no API key are needed. init_chat_model() and bind_tools() are also shown
  on a real ChatOpenAI object built with a dummy key: building it and binding
  tools are local steps. Only .invoke() on that object would need a real key.

Experiments
  * Delete the docstring of last_close and run again (the @tool line fails).
  * Change the type hint `days: int` to `days: str` and print last_close.args.
  * Change the id in the ToolMessage so it no longer matches the tool call.
  * Add a third scripted reply and call model.invoke() once more.
"""
from __future__ import annotations

import json
import warnings

from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from common.market import get_prices

warnings.simplefilter("ignore")


class ToolFake(GenericFakeChatModel):
    """Offline stand-in for a chat model.

    GenericFakeChatModel replays the messages you give it, one per call. It has
    no bind_tools(), so anything that binds tools raises NotImplementedError.
    A real model uses bind_tools to send the tool schemas to the provider; the
    fake has no provider, so returning self is the honest equivalent.
    """

    def bind_tools(self, tools, **kwargs):
        return self


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


# ------------------------------------------------------------------ the tool
@tool
def last_close(ticker: str, days: int = 1) -> str:
    """Return the most recent daily closing prices for one ticker.

    Use it when the user asks what a stock closed at. Tickers are upper case,
    for example ALFA or BANK. Prices come from a synthetic teaching market.
    """
    prices = get_prices()
    if ticker not in prices.tickers:
        # The model reads this text, so say what to do next.
        return f"unknown ticker {ticker!r}. Known examples: {', '.join(prices.tickers[:5])}"
    col = prices.tickers.index(ticker)
    rows = [f"{prices.dates[-i]}: {prices.close[-i, col]:.2f}" for i in range(days, 0, -1)]
    return f"{ticker} " + "; ".join(rows)


# ------------------------------------------------------------------ sections
def show_init_chat_model():
    say("1. init_chat_model('provider:model')")
    # A dummy key is enough to BUILD the object. No request leaves the machine.
    model = init_chat_model("openai:gpt-4o-mini", api_key="not-a-real-key", temperature=0)
    print("init_chat_model('openai:gpt-4o-mini')  ->", type(model).__name__)
    print("  model_name =", model.model_name, "| temperature =", model.temperature)
    same = init_chat_model("gpt-4o-mini", model_provider="openai", api_key="not-a-real-key")
    print("init_chat_model('gpt-4o-mini', model_provider='openai') ->", type(same).__name__)
    other = init_chat_model("anthropic:claude-sonnet-4-5", api_key="not-a-real-key")
    print("init_chat_model('anthropic:claude-sonnet-4-5') ->", type(other).__name__)
    try:
        init_chat_model("mistralai:some-model")
    except ImportError as e:
        print("provider package missing ->", type(e).__name__ + ":", str(e).split(". ")[0])
    try:
        init_chat_model("nosuch:abc")
    except ValueError as e:
        print("unknown provider         ->", type(e).__name__ + ":", str(e).splitlines()[0])
    return model


def show_messages():
    say("2. the four message classes")
    msgs = [
        SystemMessage("You answer in one short sentence."),
        HumanMessage("What did ALFA close at?"),
        AIMessage(content="", tool_calls=[{"name": "last_close", "args": {"ticker": "ALFA"}, "id": "call_1"}]),
        ToolMessage(content="ALFA 2026-12-18: 149.86", tool_call_id="call_1", name="last_close"),
        AIMessage("ALFA closed at 149.86."),
    ]
    for m in msgs:
        extra = ""
        if isinstance(m, AIMessage) and m.tool_calls:
            extra = f"  tool_calls={m.tool_calls}"
        if isinstance(m, ToolMessage):
            extra = f"  tool_call_id={m.tool_call_id!r} status={m.status!r}"
        print(f"{type(m).__name__:14} type={m.type!r:9} content={m.content!r}{extra}")

    print("\nfields of an AIMessage :", list(msgs[2].model_dump().keys()))
    print("fields of a ToolMessage:", list(msgs[3].model_dump().keys()))

    mixed = AIMessage(content="Checking.", tool_calls=[{"name": "last_close", "args": {"ticker": "ALFA"}, "id": "call_1"}])
    print("\n.content        ->", repr(mixed.content))
    print(".text           ->", mixed.text)
    print(".content_blocks ->", mixed.content_blocks)
    return msgs


def show_invoke_stream_batch():
    say("3. invoke / stream / batch")
    # One scripted reply is used up by each model call, in order.
    model = GenericFakeChatModel(messages=iter([
        "A ticker is a short code for a listed share.",
        "Closing price is the last traded price of the day.",
        "reply to question one",
        "reply to question two",
    ]))

    reply = model.invoke([SystemMessage("Be brief."), HumanMessage("What is a ticker?")])
    print("invoke ->", type(reply).__name__, "|", reply.content)
    # A plain string is shorthand for [HumanMessage(string)].

    print("stream -> ", end="")
    whole = None
    for chunk in model.stream("What is a closing price?"):
        print(f"[{chunk.content}]", end="")
        whole = chunk if whole is None else whole + chunk  # chunks add up
    print(f"\n          {type(chunk).__name__} pieces add up to: {whole.content!r}")

    # batch runs the inputs in parallel threads. max_concurrency=1 keeps the
    # fake's replies in order; a real model keeps input order by itself.
    replies = model.batch(["question one", "question two"], config={"max_concurrency": 1})
    print("batch  ->", [r.content for r in replies])


def show_tool():
    say("4. @tool: a function becomes a tool")
    print("type        :", type(last_close).__name__)
    print("name        :", last_close.name)
    print("description :", last_close.description.splitlines()[0], "...")
    print("args        :", json.dumps(last_close.args))
    print("\ncall with a dict of args    ->", last_close.invoke({"ticker": "ALFA", "days": 2}))
    as_msg = last_close.invoke({"name": "last_close", "args": {"ticker": "BANK"}, "id": "call_7", "type": "tool_call"})
    print("call with a tool-call dict  ->", type(as_msg).__name__, f"tool_call_id={as_msg.tool_call_id!r} content={as_msg.content!r}")
    try:
        last_close.invoke({"days": 2})
    except Exception as e:  # pydantic ValidationError: the schema is enforced before your code runs
        print("call without 'ticker'       ->", type(e).__name__ + ":", str(e).splitlines()[1], str(e).splitlines()[2].strip()[:14])
    try:
        @tool
        def no_docstring(x: int) -> int:
            return x
    except ValueError as e:
        print("@tool on a function with no docstring ->", e)


def show_bind_tools(real_model):
    say("5. bind_tools: what the model is told")
    bound = real_model.bind_tools([last_close])
    sent = bound.kwargs["tools"][0]
    print("bind_tools returns:", type(bound).__name__, "(a copy of the model that carries the tool list)")
    print("sent with every request:")
    print(json.dumps({"type": sent["type"], "function": {
        "name": sent["function"]["name"],
        "description": sent["function"]["description"].splitlines()[0] + " ...",
        "parameters": sent["function"]["parameters"]}}, indent=1))
    forced = real_model.bind_tools([last_close], tool_choice="any")
    print("tool_choice='any' becomes", repr(forced.kwargs["tool_choice"]), "for this provider: the model must call a tool")
    try:
        GenericFakeChatModel(messages=iter([])).bind_tools([last_close])
    except NotImplementedError:
        print("stock fake model .bind_tools() -> NotImplementedError (hence ToolFake)")


def manual_tool_loop():
    say("6. the tool loop by hand")
    # Reply 1 is what a real model sends when it decides to use the tool.
    # Reply 2 is its answer after it has read the result.
    model = ToolFake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "last_close", "args": {"ticker": "ALFA", "days": 2},
                                           "id": "call_1", "type": "tool_call"}]),
        AIMessage(content="ALFA closed at 149.86 on 2026-12-18, up from 145.42 the day before."),
    ])).bind_tools([last_close])
    tools_by_name = {last_close.name: last_close}

    messages = [SystemMessage("Use tools for prices. Never guess a price."),
                HumanMessage("What did ALFA close at over the last two days?")]
    for step in range(1, 6):  # a budget, so a confused model cannot loop forever
        ai = model.invoke(messages)
        messages.append(ai)  # the request must stay in the history
        if not ai.tool_calls:
            print(f"step {step}: model answered -> {ai.content}")
            break
        for call in ai.tool_calls:
            print(f"step {step}: model asks   -> {call['name']}({call['args']})  id={call['id']}")
            result = tools_by_name[call["name"]].invoke(call)  # returns a ToolMessage
            print(f"        you ran it   -> {result.content}")
            messages.append(result)

    print("\nfinal history:")
    for m in messages:
        print(f"  {m.type:6} {(m.content or str(m.tool_calls))[:70]}")
    return messages


def main():
    real_model = show_init_chat_model()
    show_messages()
    show_invoke_stream_batch()
    show_tool()
    show_bind_tools(real_model)
    history = manual_tool_loop()
    assert [m.type for m in history] == ["system", "human", "ai", "tool", "ai"]
    print("\nOK: system -> human -> ai(tool_calls) -> tool -> ai")


if __name__ == "__main__":
    main()
