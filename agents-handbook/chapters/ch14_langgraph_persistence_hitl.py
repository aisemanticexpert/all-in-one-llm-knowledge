"""Chapter 14 - Persistence, human-in-the-loop, streaming, time travel.

What it teaches
  compile(checkpointer=...) makes the graph save its state after every step.
  One saved state is a checkpoint; a chain of them under one thread_id is a thread.
  Part 1  memory for free: the same thread_id continues the conversation,
          a new thread_id starts empty, no checkpointer remembers nothing.
  Part 2  SqliteSaver: the thread survives a "restart" (new connection, new graph object).
  Part 3  get_state and get_state_history: read the checkpoints.
  Part 4  time travel: replay from an old checkpoint, and fork it with update_state.
  Part 5  interrupt() + Command(resume=...): an approval gate before a write action.
  Part 6  stream modes: values, updates, messages, custom; the v2 output format.
  Part 7  Store: long-term memory shared across threads.

Run:  python3 -m chapters.ch14_langgraph_persistence_hitl

Everything runs for real on the installed langgraph. The chat model is a scripted
fake (no API key, no network). SQLite writes to a temp folder that is deleted at the end.

To experiment:
  * Part 1: use thread_id "t1" for all three calls and count the messages;
  * Part 5: answer {"approve": False} and check that OUTBOX stays empty;
  * Part 5: move OUTBOX.append(...) above interrupt() and see the email sent before approval;
  * Part 6: pass stream_mode=["updates", "custom"] without version="v2" and compare the shapes.
"""
from __future__ import annotations

import operator
import os
import sqlite3
import tempfile
import warnings
from dataclasses import dataclass
from typing import Annotated, Literal

from typing_extensions import TypedDict

from langchain.messages import AIMessage, HumanMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, interrupt

warnings.simplefilter("ignore")


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


def thread(tid: str) -> dict:
    """The config that names a thread. The checkpointer files every checkpoint under this id."""
    return {"configurable": {"thread_id": tid}}


# ------------------------------------------------------------ a tiny chat graph
def build_chat(replies, checkpointer=None):
    model = GenericFakeChatModel(messages=iter(replies))     # scripted replies, one per model call

    def chat(state: MessagesState):
        seen = len(state["messages"])                        # how much history the model receives
        reply = model.invoke(state["messages"])
        return {"messages": [AIMessage(f"{reply.content} (I saw {seen} messages)")]}

    g = StateGraph(MessagesState)
    g.add_node("chat", chat)
    g.add_edge(START, "chat")
    g.add_edge("chat", END)
    return g.compile(checkpointer=checkpointer)


def part1_memory():
    say("1. thread_id = memory for free")
    app = build_chat(["Hello Asha.", "Your name is Asha.", "I do not know your name."], InMemorySaver())
    app.invoke({"messages": [HumanMessage("My name is Asha.")]}, thread("t1"))
    r2 = app.invoke({"messages": [HumanMessage("What is my name?")]}, thread("t1"))
    r3 = app.invoke({"messages": [HumanMessage("What is my name?")]}, thread("t2"))
    print("thread t1, turn 2:", r2["messages"][-1].content)
    print("thread t2, turn 1:", r3["messages"][-1].content)

    plain = build_chat(["Hello.", "Who are you?"])           # no checkpointer
    plain.invoke({"messages": [HumanMessage("My name is Asha.")]})
    r = plain.invoke({"messages": [HumanMessage("What is my name?")]})
    print("no checkpointer  :", r["messages"][-1].content)


def part2_sqlite(tmp: str):
    say("2. SqliteSaver survives a restart")
    path = os.path.join(tmp, "threads.sqlite")

    conn = sqlite3.connect(path, check_same_thread=False)    # graphs may run nodes on other threads
    app = build_chat(["Noted."], SqliteSaver(conn))
    app.invoke({"messages": [HumanMessage("Remember: no energy stocks.")]}, thread("client-7"))
    conn.close()                                             # the "process" ends here

    conn = sqlite3.connect(path, check_same_thread=False)    # a new process would start here
    app = build_chat(["You said: no energy stocks."], SqliteSaver(conn))
    out = app.invoke({"messages": [HumanMessage("What did I ask for?")]}, thread("client-7"))
    print("after reopening the file:", out["messages"][-1].content)
    print("file on disk:", os.path.basename(path), os.path.getsize(path), "bytes")
    conn.close()


# ------------------------------------------------------------ a 2-step graph to inspect and rewind
class Report(TypedDict):
    ticker: str
    price: float
    note: str
    log: Annotated[list[str], operator.add]


RUNS: list[str] = []                                          # which nodes really executed


def fetch(state: Report):
    RUNS.append("fetch")
    get_stream_writer()({"progress": f"fetching {state['ticker']}"})   # shows up under stream_mode="custom"
    return {"price": 120.0, "log": ["fetch"]}


def write(state: Report):
    RUNS.append("write")
    return {"note": f"{state['ticker']} closed at {state['price']}", "log": ["write"]}


def build_report(checkpointer=None):
    g = StateGraph(Report)
    g.add_node("fetch", fetch)
    g.add_node("write", write)
    g.add_edge(START, "fetch")
    g.add_edge("fetch", "write")
    g.add_edge("write", END)
    return g.compile(checkpointer=checkpointer)


def part3_history():
    say("3. get_state and get_state_history")
    app = build_report(InMemorySaver())
    cfg = thread("r1")
    app.invoke({"ticker": "ALFA", "log": []}, cfg)

    snap = app.get_state(cfg)                                 # the latest checkpoint of this thread
    print("latest: next =", snap.next, "| note =", repr(snap.values["note"]))
    print("history (newest first):")
    history = list(app.get_state_history(cfg))
    for s in history:
        cid = s.config["configurable"]["checkpoint_id"]
        print(f"  step {s.metadata['step']:>2}  source={s.metadata['source']:<6} next={str(s.next):<14}"
              f" price={s.values.get('price')}  id=...{cid[-6:]}")
    return app, cfg, history


def part4_time_travel(app, cfg, history):
    say("4. time travel: replay and fork")
    before_write = next(s for s in history if s.next == ("write",))   # the checkpoint just before `write`

    RUNS.clear()
    # input None + a config that carries checkpoint_id = "continue from that checkpoint".
    out = app.invoke(None, before_write.config)
    print("replay from step 1 : nodes that ran =", RUNS, "| note =", repr(out["note"]))

    RUNS.clear()
    # update_state writes a NEW checkpoint (a fork) with the changed value and returns its config.
    forked = app.update_state(before_write.config, {"price": 99.0})
    out = app.invoke(None, forked)
    print("fork with price=99 : nodes that ran =", RUNS, "| note =", repr(out["note"]))
    print("checkpoints in the thread now:", len(list(app.get_state_history(cfg))),
          "(old ones are kept; the thread's latest state is the fork)")


# ------------------------------------------------------------ approval gate
class Mail(TypedDict):
    to: str
    body: str
    approved: bool
    status: str


OUTBOX: list[str] = []                                        # stands in for a real email system
PREPARED = {"count": 0}


def draft(state: Mail):
    return {"body": f"Dear {state['to']}, your Q4 report is attached."}


def approval(state: Mail):
    PREPARED["count"] += 1                                    # code above interrupt() runs AGAIN on resume
    answer = interrupt({"question": "Send this email?", "to": state["to"], "body": state["body"]})
    # First run: interrupt() saves the state and stops the graph right here.
    # Resume run: the node starts again from its top and interrupt() returns the human's answer.
    return {"approved": bool(answer["approve"])}


def after_approval(state: Mail) -> Literal["send", "cancel"]:
    return "send" if state["approved"] else "cancel"


def send(state: Mail):
    OUTBOX.append(f"to={state['to']}: {state['body']}")       # the write action, in its own node, after the gate
    return {"status": "sent"}


def cancel(state: Mail):
    return {"status": "cancelled by reviewer"}


def build_mail(checkpointer):
    g = StateGraph(Mail)
    for name, fn in [("draft", draft), ("approval", approval), ("send", send), ("cancel", cancel)]:
        g.add_node(name, fn)
    g.add_edge(START, "draft")
    g.add_edge("draft", "approval")
    g.add_conditional_edges("approval", after_approval, ["send", "cancel"])
    g.add_edge("send", END)
    g.add_edge("cancel", END)
    return g.compile(checkpointer=checkpointer)               # resuming an interrupt needs a checkpointer


def part5_interrupt():
    say("5. interrupt() and Command(resume=...)")
    app = build_mail(InMemorySaver())
    cfg = thread("mail-1")

    first = app.invoke({"to": "client-7"}, cfg)
    pause = first["__interrupt__"][0]
    print("paused. payload shown to the human:", pause.value)
    print("get_state(cfg).next =", app.get_state(cfg).next, "| outbox so far:", OUTBOX)

    final = app.invoke(Command(resume={"approve": True}), cfg)        # same thread_id: continue that run
    print("resumed. status =", final["status"], "| outbox:", OUTBOX)
    print("code above interrupt() ran", PREPARED["count"], "times (once per attempt of the node)")

    second = thread("mail-2")
    app.invoke({"to": "client-8"}, second)
    rejected = app.invoke(Command(resume={"approve": False}), second)
    print("rejected run: status =", rejected["status"], "| outbox size still", len(OUTBOX))

    v2 = app.invoke({"to": "client-9"}, thread("mail-3"), version="v2")
    print('version="v2":', type(v2).__name__, "-> .value keys", sorted(v2.value), "| .interrupts", len(v2.interrupts))

    bare = build_mail(None)                                   # no checkpointer
    bare.invoke({"to": "client-7"})                           # the pause still happens...
    try:
        bare.invoke(Command(resume={"approve": True}))        # ...but nothing was saved to resume from
    except RuntimeError as e:
        print("without a checkpointer:", type(e).__name__ + ":", e)


# ------------------------------------------------------------ streaming
def part6_streaming():
    say("6. stream modes")
    app = build_report()
    start = {"ticker": "BANK", "log": []}

    print('stream_mode="values"  (the whole state after every step)')
    for chunk in app.stream(start, stream_mode="values"):
        print("   ", chunk)
    print('stream_mode="updates" (only what each node returned)')
    for chunk in app.stream(start, stream_mode="updates"):
        print("   ", chunk)
    print('stream_mode="custom"  (what a node sent through get_stream_writer())')
    for chunk in app.stream(start, stream_mode="custom"):
        print("   ", chunk)
    print('a list of modes: every chunk becomes (mode, data)')
    for chunk in app.stream(start, stream_mode=["updates", "custom"]):
        print("   ", chunk)
    print('version="v2": every chunk is a dict with type / ns / data, whatever the mode')
    for chunk in app.stream(start, stream_mode=["updates", "custom"], version="v2"):
        print("   ", chunk)

    print('stream_mode="messages" (model tokens as they arrive, with metadata)')
    chat = build_stream_chat()
    pieces = []
    for chunk, meta in chat.stream({"messages": [HumanMessage("status?")]}, stream_mode="messages"):
        pieces.append(chunk.content)
    print("    tokens:", pieces, "| from node:", meta["langgraph_node"])


def build_stream_chat():
    model = GenericFakeChatModel(messages=iter(["report is ready"]))

    def chat(state: MessagesState):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("chat", chat)
    g.add_edge(START, "chat")
    g.add_edge("chat", END)
    return g.compile()


# ------------------------------------------------------------ long-term memory
@dataclass
class Ctx:
    user_id: str                                              # run-time context: who is calling


def remember(state: MessagesState, runtime: Runtime[Ctx]):
    ns = ("prefs", runtime.context.user_id)                   # namespace = a folder path, one per user
    text = state["messages"][-1].content
    if text.startswith("remember:"):
        fact = text.split(":", 1)[1].strip()
        runtime.store.put(ns, f"fact-{len(runtime.store.search(ns)) + 1}", {"fact": fact})
        return {"messages": [AIMessage("saved")]}
    facts = [item.value["fact"] for item in runtime.store.search(ns)]
    return {"messages": [AIMessage(f"I know: {facts}")]}


def part7_store():
    say("7. Store: memory across threads")
    g = StateGraph(MessagesState, context_schema=Ctx)
    g.add_node("remember", remember)
    g.add_edge(START, "remember")
    g.add_edge("remember", END)
    store = InMemoryStore()
    app = g.compile(checkpointer=InMemorySaver(), store=store)

    app.invoke({"messages": [HumanMessage("remember: no energy stocks")]}, thread("monday"), context=Ctx("asha"))
    out = app.invoke({"messages": [HumanMessage("what do you know?")]}, thread("friday"), context=Ctx("asha"))
    print("new thread, same user :", out["messages"][-1].content)
    out = app.invoke({"messages": [HumanMessage("what do you know?")]}, thread("friday-2"), context=Ctx("ravi"))
    print("new thread, other user:", out["messages"][-1].content)
    item = store.search(("prefs", "asha"))[0]
    print("stored item           :", item.namespace, item.key, item.value)


def main():
    part1_memory()
    with tempfile.TemporaryDirectory() as tmp:
        part2_sqlite(tmp)
    app, cfg, history = part3_history()
    part4_time_travel(app, cfg, history)
    part5_interrupt()
    part6_streaming()
    part7_store()


if __name__ == "__main__":
    main()
