"""Chapter 16 - Multi-agent in LangGraph: three ways to wire agents together.

What it teaches
  A. Subagents as tools. A coordinator made with create_agent has tools, and
     each tool runs another agent. The coordinator sees one tool result, not
     the subagent's working messages (context isolation).
  B. Handoffs. A tool returns Command(goto=..., update=..., graph=Command.PARENT)
     and control jumps to a sibling agent node. The agents share one message list.
  C. A hand-built supervisor graph. A router node picks the next worker with
     Command(goto=...); every worker reports back to the router.
  D. The prebuilt packages langgraph-supervisor (create_supervisor) and
     langgraph-swarm (create_swarm), which still run on langgraph 1.3.

Run:  python3 -m chapters.ch16_langgraph_multi_agent

Everything here is the real langchain 1.7 / langgraph 1.3 code path. Only the
chat model is scripted (ToolFake), so the run is offline and repeatable. With
a real model you would write create_agent("provider:model", ...) and delete
the scripts; that path needs an API key and was not run here.

To experiment:
  * part A: return the subagent's whole message list from the tool instead of
    the last message and watch the coordinator's context grow;
  * part B: remove graph=Command.PARENT and watch the handoff fail: the goto
    target is looked up inside the triage agent, no node "risk_desk" exists
    there, the jump is dropped with a log line and triage's model is called again;
  * part C: script the router to answer "scanner" forever: MAX_HOPS stops it.
"""
from __future__ import annotations

import warnings
from typing import Literal

from langchain.agents import create_agent
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command

CLOSES = {"ALFA": 120.0, "BANK": 96.0, "GOLD": 61.5}     # made-up tickers, made-up prices
SEEN: dict[str, list[int]] = {}                            # label -> messages in each model call
MAX_HOPS = 6


class ToolFake(GenericFakeChatModel):
    """Scripted chat model. The stock fake models cannot bind tools, so we accept and ignore them."""

    label: str = ""

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        SEEN.setdefault(self.label, []).append(len(messages))   # how much context this agent was given
        return super()._generate(messages, *args, **kwargs)


def fake(label: str, *replies) -> ToolFake:
    return ToolFake(messages=iter(list(replies)), label=label)


def call(name: str, args: dict, id: str = "call_1") -> AIMessage:
    """What a model returns when it decides to call a tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id, "type": "tool_call"}])


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


def show(messages):
    for m in messages:
        who = f"{m.type}({m.name})" if getattr(m, "name", None) else m.type
        if m.type == "ai" and m.tool_calls:
            body = " + ".join(f"{t['name']}({t['args']})" for t in m.tool_calls)
        else:
            body = m.content
        print(f"  {who:<34} {body}")


@tool
def get_close(ticker: str) -> float:
    """Latest close for a ticker."""
    return CLOSES[ticker]


# ------------------------------------------------------------ A. subagents as tools
def part_a():
    say("A. subagents as tools")
    researcher = create_agent(
        fake("researcher", call("get_close", {"ticker": "ALFA"}), call("get_close", {"ticker": "BANK"}, "call_2"),
             AIMessage(content="ALFA 120.0, BANK 96.0. ALFA is 25% higher.")),
        tools=[get_close], system_prompt="You look up prices and report numbers.", name="researcher")

    @tool
    def research(question: str) -> str:
        """Ask the research subagent a question about prices. Give it everything it needs: it cannot see this chat."""
        result = researcher.invoke({"messages": [{"role": "user", "content": question}]})
        print(f"    [inside the tool] researcher produced {len(result['messages'])} messages")
        return result["messages"][-1].content            # only the final message goes back up

    coordinator = create_agent(
        fake("coordinator", call("research", {"question": "Compare the latest closes of ALFA and BANK."}),
             AIMessage(content="ALFA closed 25% above BANK (120.0 vs 96.0).")),
        tools=[research], system_prompt="You coordinate. Delegate lookups to research.", name="coordinator")

    out = coordinator.invoke({"messages": [HumanMessage("Which is higher, ALFA or BANK?")]})
    show(out["messages"])
    print(f"  coordinator state: {len(out['messages'])} messages; model calls saw {SEEN['coordinator']} messages")
    print(f"  researcher model calls saw {SEEN['researcher']} messages (system + its own thread only)")


# ------------------------------------------------------------ B. handoffs with Command
def make_handoff(agent_name: str, description: str):
    """Build a tool that moves control to a sibling agent node in the parent graph."""

    @tool(f"transfer_to_{agent_name}", description=description)
    def handoff(runtime: ToolRuntime) -> Command:
        last_ai = runtime.state["messages"][-1]          # the AIMessage that asked for this transfer
        receipt = ToolMessage(f"Transferred to {agent_name}", tool_call_id=runtime.tool_call_id)
        return Command(
            goto=agent_name,                             # which node runs next
            graph=Command.PARENT,                        # look that node up one level above this agent
            update={"messages": [last_ai, receipt]},     # what to add to the PARENT state
        )

    return handoff


def part_b():
    say("B. handoffs: Command(goto, update, graph=PARENT)")
    to_risk = make_handoff("risk_desk", "Hand off to the risk desk for limits and exposure questions.")
    triage = create_agent(fake("triage", call("transfer_to_risk_desk", {})), tools=[to_risk],
                          system_prompt="Route the user to the right desk.", name="triage")
    risk_desk = create_agent(fake("risk_desk", AIMessage(content="Risk desk: GOLD is within the 10% position limit.")),
                             tools=[], system_prompt="You answer risk questions.", name="risk_desk")

    g = StateGraph(MessagesState)
    g.add_node("triage", triage, destinations=("risk_desk",))   # destinations only draws the edge in diagrams
    g.add_node("risk_desk", risk_desk)
    g.add_edge(START, "triage")
    g.add_edge("risk_desk", END)
    app = g.compile()

    out = app.invoke({"messages": [HumanMessage("Am I over the limit on GOLD?")]})
    show(out["messages"])
    print(f"  risk_desk model saw {SEEN['risk_desk']} messages: system + the shared history (no isolation)")
    print("  the tool the model sees:", to_risk.name, "| args:", list(to_risk.tool_call_schema.model_json_schema().get("properties", {})))


# ------------------------------------------------------------ C. hand-built supervisor graph
class TeamState(MessagesState):
    hops: int                                             # a counter so a confused router cannot loop forever


def part_c():
    say("C. hand-built supervisor: a router node + workers")
    router_model = fake("router", "scanner", "risk", "FINISH")
    scanner = create_agent(fake("scanner", AIMessage(content="ALFA: breakout_20d. BANK: no setup.")),
                           tools=[], system_prompt="You scan charts.", name="scanner")
    risk = create_agent(fake("risk", AIMessage(content="ALFA position would be 4% of the book. Inside limits.")),
                        tools=[], system_prompt="You check limits.", name="risk")
    workers = {"scanner": scanner, "risk": risk}

    def supervisor(state: TeamState) -> Command[Literal["scanner", "risk", "__end__"]]:
        if state.get("hops", 0) >= MAX_HOPS:
            return Command(goto=END)
        # A real router would use structured output (a Literal field). The script answers with one word.
        choice = router_model.invoke(
            [{"role": "system", "content": "Reply with one word: scanner, risk or FINISH."}] + state["messages"]).content
        print(f"  router -> {choice}")
        if choice not in workers:
            return Command(goto=END)
        return Command(goto=choice, update={"hops": state.get("hops", 0) + 1})

    def worker_node(name: str):
        def node(state: TeamState) -> Command[Literal["supervisor"]]:
            brief = state["messages"][0].content          # the worker gets the task, not the whole team chat
            result = workers[name].invoke({"messages": [HumanMessage(brief)]})
            report = AIMessage(content=result["messages"][-1].content, name=name)
            return Command(goto="supervisor", update={"messages": [report]})
        return node

    g = StateGraph(TeamState)
    g.add_node("supervisor", supervisor)
    g.add_node("scanner", worker_node("scanner"))
    g.add_node("risk", worker_node("risk"))
    g.add_edge(START, "supervisor")                       # every other edge comes from a Command
    app = g.compile()

    out = app.invoke({"messages": [HumanMessage("Should ALFA go on the watchlist?")]})
    show(out["messages"])
    print(f"  hops={out['hops']}; router calls saw {SEEN['router']} messages; scanner saw {SEEN['scanner']}, risk saw {SEEN['risk']}")


# ------------------------------------------------------------ D. the prebuilt packages
def part_d():
    say("D. prebuilt: create_supervisor and create_swarm")
    from langgraph_supervisor import create_supervisor
    from langgraph_swarm import create_handoff_tool, create_swarm

    maths = create_agent(fake("maths", AIMessage(content="25.0")), tools=[], name="math_expert")
    sup_model = fake("sup", call("transfer_to_math_expert", {}), AIMessage(content="ALFA is 25% above BANK."))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                   # the package still imports a deprecated helper
        sup = create_supervisor([maths], model=sup_model, prompt="You route work.").compile()
        out = sup.invoke({"messages": [HumanMessage("120 vs 96, percent?")]})
    print("create_supervisor trace:")
    show(out["messages"])

    alice = create_agent(fake("alice", call("transfer_to_bob", {})), tools=[create_handoff_tool(agent_name="bob")], name="alice")
    bob = create_agent(fake("bob", AIMessage(content="Bob here: the order book is closed today.")),
                       tools=[create_handoff_tool(agent_name="alice")], name="bob")
    swarm = create_swarm([alice, bob], default_active_agent="alice").compile(checkpointer=InMemorySaver())
    out = swarm.invoke({"messages": [HumanMessage("Is the order book open?")]}, {"configurable": {"thread_id": "t1"}})
    print("create_swarm trace:")
    show(out["messages"])
    print("  active_agent after the run:", out["active_agent"], "(the next user turn starts at bob)")


def main():
    part_a()
    part_b()
    part_c()
    part_d()


if __name__ == "__main__":
    main()
