"""Chapter 11 - create_agent and middleware.

What it teaches
  Chapter 10 ran the tool loop by hand. create_agent() builds that loop for you
  and returns a compiled LangGraph graph with two nodes, `model` and `tools`.
  Everything you would have edited inside the loop is done with MIDDLEWARE:
  small objects whose hooks run at fixed points of every turn.
    1. the signature of create_agent, read from the installed package
    2. one run: input {"messages": [...]}, output dict, the path through the graph
    3. the order in which the six hooks fire (one middleware, then two)
    4. a custom middleware: count model calls, block an oversized order
    5. human in the loop: pause before a tool, resume with approve / reject
    6. built-ins that ran here: call limits, PII, summarisation, retry, fallback
    7. create_react_agent: what the deprecation warning says

Run:  python3 -m chapters.ch11_create_agent      (needs Python 3.11+)

What ran for real here
  All of it, on langchain 1.7.1 / langgraph 1.3.6, with a fake chat model that
  replays replies written in this file. Tools, middleware, interrupts,
  checkpoints, retries and the fallback are the real library code. With a real
  model you change one line: model="provider:model" (and set its API key).

Experiments
  * Swap the order of the two middlewares in hook_order_two() and read the log.
  * Change qty in the scripted tool call of custom_middleware() to 50.
  * Resume the paused run with {"type": "reject", "message": "..."}.
  * Set run_limit=1 in ModelCallLimitMiddleware.
"""
from __future__ import annotations

import inspect
import warnings

from langchain.agents import AgentState, create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolCallLimitMiddleware,
    ToolRetryMiddleware,
)
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

warnings.simplefilter("ignore")


class ToolFake(GenericFakeChatModel):
    """Fake chat model that accepts bind_tools (the stock fakes raise)."""

    def bind_tools(self, tools, **kwargs):
        return self


def fake(*replies):
    """A model that returns these replies, one per model call."""
    return ToolFake(messages=iter(list(replies)))


def call(name: str, args: dict, id: str = "call_1") -> AIMessage:
    """What a model sends when it decides to use a tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id, "type": "tool_call"}])


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


def trail(messages) -> str:
    return " -> ".join(m.type + ("(tool_calls)" if getattr(m, "tool_calls", None) else "") for m in messages)


# ------------------------------------------------------------------ tools
@tool
def place_order(ticker: str, qty: int) -> str:
    """Place a PAPER order (no real money) for qty shares of ticker."""
    return f"paper order placed: {qty} {ticker}"


ATTEMPTS = {"n": 0}


@tool
def quote(ticker: str) -> str:
    """Return a quote. Fails twice, then works (to show retries)."""
    ATTEMPTS["n"] += 1
    if ATTEMPTS["n"] < 3:
        raise ConnectionError("quote service timed out")
    return f"{ticker} 149.86 (attempt {ATTEMPTS['n']})"


# ------------------------------------------------------------------ sections
def show_signature():
    say("1. create_agent signature")
    for name, p in inspect.signature(create_agent).parameters.items():
        default = "" if p.default is inspect.Parameter.empty else f" = {p.default!r}"
        kind = "  (keyword only)" if p.kind is p.KEYWORD_ONLY else ""
        print(f"  {name}{default}{kind}")
    print("AgentState keys:", list(AgentState.__annotations__))


def one_run():
    say("2. one run")
    agent = create_agent(
        fake(call("place_order", {"ticker": "ALFA", "qty": 5}), AIMessage(content="Bought 5 ALFA on paper.")),
        tools=[place_order],
        system_prompt="You are a paper-trading assistant.",
        name="trader",
    )
    print("returns :", type(agent).__name__, "| nodes:", list(agent.get_graph().nodes))
    result = agent.invoke({"messages": [{"role": "user", "content": "buy 5 ALFA"}]})
    print("result  :", type(result).__name__, "with keys", list(result))
    print("messages:", trail(result["messages"]))
    print("answer  :", result["messages"][-1].content)
    print("the system prompt is NOT stored in messages:", "system" not in [m.type for m in result["messages"]])

    print("same run, streamed with stream_mode='updates' (one item per node):")
    agent = create_agent(
        fake(call("place_order", {"ticker": "ALFA", "qty": 5}), AIMessage(content="Bought 5 ALFA on paper.")),
        tools=[place_order])
    for update in agent.stream({"messages": [HumanMessage("buy 5 ALFA")]}, stream_mode="updates"):
        for node, change in update.items():
            print(f"  node {node:6} added {[m.type for m in change['messages']]}")


class Trace(AgentMiddleware):
    """Writes the name of each hook to a list as it fires."""

    def __init__(self, log: list, label: str = ""):
        super().__init__()
        self.log, self.label = log, label

    @property
    def name(self) -> str:  # two instances in one agent need different names
        return f"Trace{self.label}"

    def before_agent(self, state, runtime):
        self.log.append(self.label + "before_agent")

    def before_model(self, state, runtime):
        self.log.append(self.label + "before_model")

    def wrap_model_call(self, request, handler):
        self.log.append(self.label + "wrap_model_call[in]")
        response = handler(request)  # the model is called HERE
        self.log.append(self.label + "wrap_model_call[out]")
        return response

    def after_model(self, state, runtime):
        self.log.append(self.label + "after_model")

    def wrap_tool_call(self, request, handler):
        self.log.append(self.label + "wrap_tool_call[in]")
        result = handler(request)  # the tool is run HERE
        self.log.append(self.label + "wrap_tool_call[out]")
        return result

    def after_agent(self, state, runtime):
        self.log.append(self.label + "after_agent")


def hook_order_one():
    say("3a. hook order, one middleware, one tool call")
    log: list[str] = []
    agent = create_agent(
        fake(call("place_order", {"ticker": "ALFA", "qty": 5}), AIMessage(content="done")),
        tools=[place_order], middleware=[Trace(log)])
    agent.invoke({"messages": [HumanMessage("buy 5 ALFA")]})
    for i, line in enumerate(log, 1):
        print(f"  {i:2}. {line}")
    print("nodes:", list(agent.get_graph().nodes))
    return log


def hook_order_two():
    say("3b. hook order, two middlewares: middleware=[A, B]")
    log: list[str] = []
    agent = create_agent(fake(AIMessage(content="done")), tools=[],
                         middleware=[Trace(log, "A."), Trace(log, "B.")])
    agent.invoke({"messages": [HumanMessage("hello")]})
    print("  " + "\n  ".join(log))
    return log


class OrderState(AgentState):
    model_calls: int  # an extra state key owned by the middleware below


class OrderGuard(AgentMiddleware[OrderState]):
    """Counts model calls and refuses orders above a size limit."""

    state_schema = OrderState

    def __init__(self, max_qty: int):
        super().__init__()
        self.max_qty = max_qty

    def before_model(self, state, runtime):
        # Returning a dict UPDATES state. Returning None changes nothing.
        return {"model_calls": state.get("model_calls", 0) + 1}

    def wrap_tool_call(self, request, handler):
        tc = request.tool_call  # {"name": ..., "args": {...}, "id": ...}
        if tc["name"] == "place_order" and tc["args"]["qty"] > self.max_qty:
            # Not calling handler() means the tool never runs. The model still
            # needs a ToolMessage with the same id, or the next call is invalid.
            return ToolMessage(content=f"blocked: qty {tc['args']['qty']} is over the limit {self.max_qty}",
                               tool_call_id=tc["id"], name=tc["name"], status="error")
        return handler(request)


def custom_middleware():
    say("4. a custom middleware (state key + tool guard)")
    agent = create_agent(
        fake(call("place_order", {"ticker": "ALFA", "qty": 500}),
             AIMessage(content="I could not place it: 500 is above the 100-share limit.")),
        tools=[place_order], middleware=[OrderGuard(max_qty=100)])
    result = agent.invoke({"messages": [HumanMessage("buy 500 ALFA")]})
    tool_msg = result["messages"][2]
    print("tool message:", repr(tool_msg.content), "| status:", tool_msg.status)
    print("answer      :", result["messages"][-1].content)
    print("model_calls :", result["model_calls"], "(a state key added by the middleware)")
    return result


def human_in_the_loop():
    say("5. human in the loop: approve, then reject")
    hitl = HumanInTheLoopMiddleware(interrupt_on={"place_order": {"allowed_decisions": ["approve", "reject"]}})

    def build(final_text):
        return create_agent(
            fake(call("place_order", {"ticker": "ALFA", "qty": 5}), AIMessage(content=final_text)),
            tools=[place_order], middleware=[hitl],
            checkpointer=InMemorySaver())  # the paused run is saved here

    agent = build("Order placed.")
    config = {"configurable": {"thread_id": "desk-1"}}  # names the saved run
    paused = agent.invoke({"messages": [HumanMessage("buy 5 ALFA")]}, config)
    request = paused["__interrupt__"][0].value
    print("paused. messages so far:", trail(paused["messages"]))
    print("  action_requests:", [{k: a[k] for k in ("name", "args")} for a in request["action_requests"]])
    print("  review_configs :", request["review_configs"])
    print("  waiting at     :", agent.get_state(config).next)
    done = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    print("approve ->", trail(done["messages"]), "| tool said:", repr(done["messages"][2].content))

    agent = build("I did not place the order.")
    config = {"configurable": {"thread_id": "desk-2"}}
    agent.invoke({"messages": [HumanMessage("buy 5 ALFA")]}, config)
    done = agent.invoke(Command(resume={"decisions": [{"type": "reject", "message": "not today"}]}), config)
    print("reject  ->", trail(done["messages"]), "| tool said:", repr(done["messages"][2].content))
    return done


def built_ins():
    say("6. built-in middleware that ran here")
    many_calls = [call("place_order", {"ticker": "ALFA", "qty": 1}, id=f"c{i}") for i in range(6)]

    agent = create_agent(fake(*many_calls), tools=[place_order],
                         middleware=[ModelCallLimitMiddleware(run_limit=2)])
    r = agent.invoke({"messages": [HumanMessage("keep buying")]})
    print("ModelCallLimit(run_limit=2) ->", repr(r["messages"][-1].content))

    agent = create_agent(fake(*many_calls[:2], AIMessage(content="stopping")), tools=[place_order],
                         middleware=[ToolCallLimitMiddleware(run_limit=1)])
    r = agent.invoke({"messages": [HumanMessage("keep buying")]})
    print("ToolCallLimit(run_limit=1)  ->", repr(r["messages"][4].content))

    for strategy in ("redact", "mask", "hash"):
        agent = create_agent(fake(AIMessage(content="ok")), tools=[],
                             middleware=[PIIMiddleware("email", strategy=strategy)])
        r = agent.invoke({"messages": [HumanMessage("write to ann@example.com")]})
        print(f"PII('email', strategy={strategy!r:8}) ->", repr(r["messages"][0].content))
    try:
        agent = create_agent(fake(AIMessage(content="ok")), tools=[],
                             middleware=[PIIMiddleware("email", strategy="block")])
        agent.invoke({"messages": [HumanMessage("write to ann@example.com")]})
    except Exception as e:
        print("PII('email', strategy='block'  ) ->", type(e).__name__ + ":", e)

    # Summarisation: when the thread has 4+ messages, replace the old ones with
    # a summary written by a second (cheap) model and keep the newest 2.
    agent = create_agent(
        fake(*[AIMessage(content=f"answer {i}") for i in (1, 2, 3)]), tools=[],
        checkpointer=InMemorySaver(),
        middleware=[SummarizationMiddleware(model=fake(AIMessage(content="User asked two price questions.")),
                                            trigger=("messages", 4), keep=("messages", 2))])
    config = {"configurable": {"thread_id": "long-chat"}}
    for i in (1, 2, 3):
        r = agent.invoke({"messages": [HumanMessage(f"question {i}")]}, config)
        print(f"Summarization turn {i}: {len(r['messages'])} messages, first = {r['messages'][0].content[:60]!r}")

    agent = create_agent(fake(call("quote", {"ticker": "ALFA"}), AIMessage(content="ALFA is 149.86.")),
                         tools=[quote],
                         middleware=[ToolRetryMiddleware(max_retries=2, initial_delay=0.01, jitter=False)])
    r = agent.invoke({"messages": [HumanMessage("quote ALFA")]})
    print("ToolRetry(max_retries=2)    ->", repr(r["messages"][2].content))

    class DownModel(ToolFake):
        def _generate(self, *args, **kwargs):
            raise RuntimeError("503 from provider")

    agent = create_agent(DownModel(messages=iter([])), tools=[],
                         middleware=[ModelFallbackMiddleware(fake(AIMessage(content="answer from the backup model")))])
    r = agent.invoke({"messages": [HumanMessage("hello")]})
    print("ModelFallback(backup)       ->", repr(r["messages"][-1].content))


def react_agent_deprecation():
    say("7. create_react_agent is deprecated")
    from langgraph.prebuilt import create_react_agent

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        create_react_agent(fake(AIMessage(content="x")), tools=[])
    print(caught[0].category.__name__ + ":", caught[0].message)
    warnings.simplefilter("ignore")


def main():
    show_signature()
    one_run()
    log = hook_order_one()
    assert log[0] == "before_agent" and log[-1] == "after_agent" and log.count("before_model") == 2
    log2 = hook_order_two()
    assert log2.index("A.before_model") < log2.index("B.before_model")
    assert log2.index("B.after_model") < log2.index("A.after_model")
    assert custom_middleware()["model_calls"] == 2
    assert "rejected" in human_in_the_loop()["messages"][2].content
    built_ins()
    react_agent_deprecation()
    print("\nOK")


if __name__ == "__main__":
    main()
