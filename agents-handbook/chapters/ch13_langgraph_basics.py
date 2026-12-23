"""Chapter 13 - LangGraph basics: state, reducers, nodes, edges, conditional edges.

What it teaches
  A LangGraph program is three things:
      State  : one shared dict (a TypedDict) that every node reads
      Nodes  : plain functions  state -> partial update (a small dict)
      Edges  : which node runs next (fixed, or chosen by a router function)
  Part 1  a reducer decides how a node's update is merged into a key:
          no reducer = overwrite, operator.add = concatenate, add_messages = append by id.
  Part 2  what goes wrong without a reducer (lost history, and a hard error
          when two nodes write the same key in one step).
  Part 3  a loop with a conditional edge, and the graph drawn as Mermaid text.
  Part 4  the ReAct agent built by hand as a 2-node graph (model, tools, should_continue).
  Part 5  the same run through create_agent: same message sequence.

Run:  python3 -m chapters.ch13_langgraph_basics

Everything runs for real on the installed langgraph and langchain. Only the chat
model is fake: ToolFake replays scripted AIMessages, so no API key and no network.
To use a real model, replace script() with init_chat_model("provider:model").

To experiment:
  * remove `Annotated[..., operator.add]` from `log` in Part 1 and watch the log shrink to 1 item;
  * in Part 3 change `state["n"] < 2` to `< 50` and read the GraphRecursionError;
  * in Part 4 delete the edge ("tools" -> "model") and see the run stop after the tool.
"""
from __future__ import annotations

import operator
import warnings
from typing import Annotated, Literal

from typing_extensions import TypedDict

from langchain.agents import create_agent
from langchain.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.errors import GraphRecursionError, InvalidUpdateError
from langgraph.graph import END, START, MessagesState, StateGraph, add_messages

warnings.simplefilter("ignore")

CLOSES = {"ALFA": 120.0, "BANK": 96.0, "GOLD": 61.5}      # made-up tickers, made-up prices


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


class ToolFake(GenericFakeChatModel):
    """The stock fake model cannot bind tools. A real model needs the schemas; a script does not."""

    def bind_tools(self, tools, **kwargs):
        return self


def script():
    """A fresh scripted model: first reply asks for a tool, second reply is the answer.
    The iterator is used up by one run, so every run needs a new one."""
    return ToolFake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "get_close", "args": {"ticker": "ALFA"},
                                           "id": "call_1", "type": "tool_call"}]),
        AIMessage(content="ALFA closed at 120.0."),
    ]))


@tool
def get_close(ticker: str) -> float:
    """Latest close for a ticker."""
    return CLOSES[ticker]


# ------------------------------------------------------------ part 1: reducers
class S(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]   # append, or replace a message with the same id
    log: Annotated[list[str], operator.add]               # old + new (list concatenation)
    n: int                                                # no reducer: the new value replaces the old one


def a(state: S):
    # A node returns ONLY the keys it wants to change, never the whole state.
    return {"log": ["a"], "n": state["n"] + 1}


def b(state: S):
    return {"log": ["b"], "messages": [AIMessage("from b")]}


def route(state: S) -> Literal["b", "__end__"]:
    """A router reads the state and returns the NAME of the next node. It must not change the state."""
    return "b" if state["n"] < 2 else END


def build_loop():
    g = StateGraph(S)
    g.add_node("a", a)
    g.add_node("b", b)
    g.add_edge(START, "a")                                   # where the run begins
    g.add_conditional_edges("a", route, {"b": "b", END: END})  # after a: ask route() where to go
    g.add_edge("b", "a")                                     # the loop back
    return g.compile()                                       # checks the wiring, returns a runnable


def part1_reducers():
    say("1. state, reducers, a loop")
    app = build_loop()
    out = app.invoke({"messages": [HumanMessage("hi")], "log": [], "n": 0})
    print("log      :", out["log"], "   (operator.add kept every write)")
    print("n        :", out["n"], "                 (no reducer: last write wins)")
    print("messages :", [(m.type, m.content) for m in out["messages"]])
    print("ids added:", all(m.id for m in out["messages"]), "(add_messages gives every message an id)")
    return app


# ------------------------------------------------------------ part 2: without a reducer
class NoReducer(TypedDict):
    log: list[str]


class WithReducer(TypedDict):
    log: Annotated[list[str], operator.add]


def part2_without_reducer():
    say("2. the same nodes without a reducer")

    def first(state):
        return {"log": ["first"]}

    def second(state):
        return {"log": ["second"]}

    def chain(schema):
        g = StateGraph(schema)
        g.add_node("first", first)
        g.add_node("second", second)
        g.add_edge(START, "first")
        g.add_edge("first", "second")
        g.add_edge("second", END)
        return g.compile()

    print("one after the other, no reducer  :", chain(NoReducer).invoke({"log": []})["log"], " <- 'first' is gone")
    print("one after the other, operator.add:", chain(WithReducer).invoke({"log": []})["log"])

    def parallel(schema):
        # Two edges out of START: both nodes run in the SAME step and both write `log`.
        g = StateGraph(schema)
        g.add_node("first", first)
        g.add_node("second", second)
        g.add_edge(START, "first")
        g.add_edge(START, "second")
        g.add_edge("first", END)
        g.add_edge("second", END)
        return g.compile()

    try:
        parallel(NoReducer).invoke({"log": []})
    except InvalidUpdateError as e:
        print("in parallel, no reducer          : InvalidUpdateError:", str(e).split("\n")[0][:74])
    print("in parallel, operator.add        :", parallel(WithReducer).invoke({"log": []})["log"])


# ------------------------------------------------------------ part 3: drawing + the step limit
def part3_draw(app):
    say("3. the graph as Mermaid text")
    print(app.get_graph().draw_mermaid())
    print("(a dotted arrow -.-> is a conditional edge, a solid arrow --> is a fixed edge)")

    try:
        # recursion_limit counts steps. This graph needs more than 3 steps, so the run is stopped.
        app.invoke({"messages": [], "log": [], "n": 0}, {"recursion_limit": 3})
    except GraphRecursionError as e:
        print("\nrecursion_limit=3 ->", type(e).__name__ + ":", str(e)[:60] + "...")


# ------------------------------------------------------------ part 4: ReAct by hand
def build_react(model):
    tools_by_name = {get_close.name: get_close}
    llm = model.bind_tools([get_close])          # a real model receives the tool schemas here

    def model_node(state: MessagesState):
        """Think: send the whole history to the model, append its reply."""
        return {"messages": [llm.invoke(state["messages"])]}

    def tool_node(state: MessagesState):
        """Act: run every tool call in the last AI message, append one ToolMessage per call."""
        results = []
        for call in state["messages"][-1].tool_calls:
            value = tools_by_name[call["name"]].invoke(call["args"])
            results.append(ToolMessage(content=str(value), tool_call_id=call["id"]))
        return {"messages": results}

    def should_continue(state: MessagesState) -> Literal["tools", "__end__"]:
        """The loop's stop test: a reply with tool calls means keep going."""
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(MessagesState)                # MessagesState = {"messages": Annotated[list, add_messages]}
    g.add_node("model", model_node)
    g.add_node("tools", tool_node)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", should_continue, ["tools", END])
    g.add_edge("tools", "model")                 # observation goes back to the model
    return g.compile()


def show(messages):
    for m in messages:
        calls = f"  tool_calls={[(c['name'], c['args']) for c in m.tool_calls]}" if getattr(m, "tool_calls", None) else ""
        print(f"  {m.type:<6}| {m.content!r}{calls}")


def part4_react_by_hand():
    say("4. ReAct agent as a 2-node graph")
    app = build_react(script())
    out = app.invoke({"messages": [HumanMessage("What did ALFA close at?")]})
    show(out["messages"])

    print("\n  one line per step (stream_mode='updates'):")
    for step in build_react(script()).stream({"messages": [HumanMessage("What did ALFA close at?")]},
                                             stream_mode="updates"):
        for node, update in step.items():
            print(f"    node {node:<6} wrote {len(update['messages'])} message ({update['messages'][0].type})")
    return [m.type for m in out["messages"]]


# ------------------------------------------------------------ part 5: create_agent
def part5_create_agent(hand_types):
    say("5. the same agent from create_agent")
    agent = create_agent(script(), tools=[get_close], system_prompt="Answer with numbers from the tools.")
    out = agent.invoke({"messages": [HumanMessage("What did ALFA close at?")]})
    show(out["messages"])
    types = [m.type for m in out["messages"]]
    print("\n  nodes in create_agent's graph:", [n for n in agent.get_graph().nodes if not n.startswith("__")])
    print("  same message sequence as the hand-built graph:", types == hand_types)


def main():
    app = part1_reducers()
    part2_without_reducer()
    part3_draw(app)
    hand = part4_react_by_hand()
    part5_create_agent(hand)


if __name__ == "__main__":
    main()
