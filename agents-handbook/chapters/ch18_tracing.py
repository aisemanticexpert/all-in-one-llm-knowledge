"""Chapter 18 - Tracing and debugging: read the run before you touch the prompt.

What it teaches
  A trace is the tree of everything one request did. Each node of the tree
  is a run (LangSmith's word) or span (OpenTelemetry's word): a model call,
  a tool call or a graph step, with its inputs, outputs, start and end time,
  token counts and error. This file builds a small tracer from LangChain
  callbacks, prints the tree, and then uses four traces to find four
  classic agent bugs: a bad argument, a wrong tool, a loop, context bloat.

Run:  python3 -m chapters.ch18_tracing

What ran for real here
  * LocalTracer on a real create_agent graph with a scripted model. The
    callbacks are the same events LangSmith's own tracer receives.
  * agent.stream(..., stream_mode="updates"), the cheapest trace there is.
  * @traceable from the installed langsmith package, with tracing switched
    OFF (LANGSMITH_TRACING=false), so the function runs and nothing is sent.
  NOT run: sending a trace to LangSmith. It needs LANGSMITH_API_KEY and
  network access. The three env vars are printed, not exercised.
  Token counts are scripted numbers attached to the fake replies. Latency is
  measured, but a scripted model answers in microseconds, so the tools sleep
  a few milliseconds to give the column something to show.

To experiment:
  * raise BLOAT_TOKENS and watch finding 4 disappear;
  * add on_retriever_start / on_retriever_end to LocalTracer and trace a RAG step;
  * set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to see the same tree in LangSmith.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

os.environ["LANGSMITH_TRACING"] = "false"      # this file must never try to reach the network

from langchain.agents import create_agent                                        # noqa: E402
from langchain.messages import AIMessage, HumanMessage                           # noqa: E402
from langchain.tools import tool                                                 # noqa: E402
from langchain_core.callbacks import BaseCallbackHandler                         # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langsmith import traceable                                                  # noqa: E402

CLOSES = {"ALFA": 120.0, "BANK": 96.0, "GOLD": 61.5}     # made-up tickers, made-up prices
NEWS = {"ALFA": "ALFA opens a second plant. " * 40}       # a long tool result, to show context bloat
LOOP_REPEATS = 3                                           # same tool + same args this many times = a loop
BLOAT_TOKENS = 1500                                        # input tokens in one model call that we call "bloat"


class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def reply(text: str, tokens_in: int, tokens_out: int = 12) -> AIMessage:
    return AIMessage(content=text, usage_metadata={"input_tokens": tokens_in, "output_tokens": tokens_out,
                                                   "total_tokens": tokens_in + tokens_out})


def call(name: str, args: dict, id: str, tokens_in: int, tokens_out: int = 18) -> AIMessage:
    m = reply("", tokens_in, tokens_out)
    m.tool_calls = [{"name": name, "args": args, "id": id, "type": "tool_call"}]
    return m


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


@tool
def get_close(ticker: str) -> str:
    """Latest close for a ticker (upper case, for example ALFA)."""
    time.sleep(0.02)
    if ticker not in CLOSES:
        # Return the error as text: the model can read it and correct itself on the next step.
        return f"ERROR unknown ticker {ticker!r}. Known: {sorted(CLOSES)}"
    return str(CLOSES[ticker])


@tool
def get_news(ticker: str) -> str:
    """Recent headlines for a ticker. Long text. Not a price source."""
    time.sleep(0.03)
    return NEWS.get(ticker, "no news")


# ------------------------------------------------------------ the tracer
@dataclass
class Run:
    """One node of the trace tree. LangSmith calls it a run, OpenTelemetry a span."""
    id: str
    parent: str | None
    kind: str                       # chain | llm | tool
    name: str
    inputs: str = ""
    outputs: str = ""
    error: str = ""
    start: float = 0.0
    end: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    children: list["Run"] = field(default_factory=list)

    @property
    def ms(self) -> float:
        return (self.end - self.start) * 1000


class LocalTracer(BaseCallbackHandler):
    """Builds the run tree from callback events. Every event carries run_id and parent_run_id."""

    def __init__(self):
        self.runs: dict[str, Run] = {}
        self.root: Run | None = None

    def _start(self, run_id, parent_run_id, kind, name, inputs):
        run = Run(str(run_id), str(parent_run_id) if parent_run_id else None, kind, name, inputs, start=time.perf_counter())
        self.runs[run.id] = run
        if run.parent in self.runs:
            self.runs[run.parent].children.append(run)
        elif self.root is None:
            self.root = run

    def _end(self, run_id, outputs="", error=""):
        run = self.runs[str(run_id)]
        run.end, run.outputs, run.error = time.perf_counter(), outputs, error

    # graph steps ("chains"): the agent itself, then its model node and tools node
    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, **kw):
        self._start(run_id, parent_run_id, "chain", kw.get("name") or "chain", "")

    def on_chain_end(self, outputs, *, run_id, **kw):
        self._end(run_id)

    def on_chain_error(self, error, *, run_id, **kw):
        self._end(run_id, error=repr(error))

    # model calls
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, **kw):
        self._start(run_id, parent_run_id, "llm", "chat_model", f"{len(messages[0])} messages")

    def on_llm_end(self, response, *, run_id, **kw):
        msg = response.generations[0][0].message
        usage = msg.usage_metadata or {}
        out = " + ".join(f"{t['name']}({t['args']})" for t in msg.tool_calls) or msg.content
        self._end(run_id, out)
        run = self.runs[str(run_id)]
        run.tokens_in, run.tokens_out = usage.get("input_tokens", 0), usage.get("output_tokens", 0)

    # tool calls
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kw):
        self._start(run_id, parent_run_id, "tool", serialized.get("name", "tool"), str(kw.get("inputs") or input_str))

    def on_tool_end(self, output, *, run_id, **kw):
        self._end(run_id, str(getattr(output, "content", output)))

    def on_tool_error(self, error, *, run_id, **kw):
        self._end(run_id, error=str(error).splitlines()[0])

    # reading the tree
    def flat(self, kind: str) -> list[Run]:
        return sorted((r for r in self.runs.values() if r.kind == kind), key=lambda r: r.start)

    def show(self):
        def walk(run: Run, depth: int):
            cut = lambda s: s if len(s) <= 52 else s[:49] + "..."        # noqa: E731
            tok = f" tok {run.tokens_in}/{run.tokens_out}" if run.kind == "llm" else ""
            io = f"  {cut(run.inputs)} -> {cut(run.error and 'ERROR ' + run.error or run.outputs)}" if run.kind != "chain" else ""
            print(f"  {'  ' * depth}{run.kind:<5} {run.name:<10} {run.ms:6.1f} ms{tok}{io}")
            for child in run.children:
                walk(child, depth + 1)
        walk(self.root, 0)
        llm = self.flat("llm")
        print(f"  total: {len(llm)} model calls, {len(self.flat('tool'))} tool calls, "
              f"{sum(r.tokens_in for r in llm)} tokens in, {sum(r.tokens_out for r in llm)} out, {self.root.ms:.0f} ms")


# ------------------------------------------------------------ debugging from a trace
def diagnose(tracer: LocalTracer, expected_tools: set[str]) -> list[str]:
    """Four checks a person does by eye in a trace viewer, written as code."""
    findings = []
    tools, llms = tracer.flat("tool"), tracer.flat("llm")
    for r in tools:
        if r.error or r.outputs.startswith("ERROR"):
            findings.append(f"bad args: {r.name}({r.inputs}) -> {(r.error or r.outputs)[:60]}")
    for name in sorted({r.name for r in tools} - expected_tools):
        findings.append(f"wrong tool: {name} was called; this task needs only {sorted(expected_tools)}")
    counts: dict[tuple[str, str], int] = {}
    for r in tools:
        counts[(r.name, r.inputs)] = counts.get((r.name, r.inputs), 0) + 1
    for (name, args), n in counts.items():
        if n >= LOOP_REPEATS:
            findings.append(f"loop: {name}({args}) called {n} times with identical arguments")
    for i, r in enumerate(llms, 1):
        if r.tokens_in >= BLOAT_TOKENS:
            findings.append(f"context bloat: model call {i} read {r.tokens_in} input tokens (first call read {llms[0].tokens_in})")
            break
    return findings or ["clean: right tool, valid args, no repeats, context stayed small"]


def run_case(title: str, script: list[AIMessage], question: str, max_steps: int = 25) -> LocalTracer:
    say(title)
    agent = create_agent(ToolFake(messages=iter(script)), tools=[get_close, get_news],
                         system_prompt="Answer price questions with get_close.", name="quote_agent")
    tracer = LocalTracer()
    # callbacks=[...] in config is the whole integration: no change to the agent itself.
    agent.invoke({"messages": [HumanMessage(question)]}, config={"callbacks": [tracer], "recursion_limit": max_steps})
    tracer.show()
    for f in diagnose(tracer, expected_tools={"get_close"}):
        print("  finding ->", f)
    return tracer


def cases():
    q = "Where did ALFA close?"
    run_case("1. a healthy run", [call("get_close", {"ticker": "ALFA"}, "c1", 60), reply("ALFA closed at 120.0.", 85)], q)
    run_case("2. bad arguments (then self-correction)",
             [call("get_close", {"symbol": "ALFA"}, "c1", 60),         # wrong argument name: schema validation fails
              call("get_close", {"ticker": "alfa"}, "c2", 130),        # right name, wrong value: the tool says so
              call("get_close", {"ticker": "ALFA"}, "c3", 170), reply("ALFA closed at 120.0.", 195)], q)
    run_case("3. wrong tool, and the context bloat it causes",
             [call("get_news", {"ticker": "ALFA"}, "c1", 60), call("get_news", {"ticker": "ALFA"}, "c2", 1900),
              call("get_close", {"ticker": "ALFA"}, "c3", 3740), reply("ALFA closed at 120.0.", 3765)], q)
    run_case("4. a loop",
             [call("get_close", {"ticker": "ALFA"}, f"c{i}", 60 + 25 * i) for i in range(4)] + [reply("ALFA closed at 120.0.", 160)], q)


def stream_updates():
    say("5. the cheapest trace: stream(stream_mode='updates')")
    agent = create_agent(ToolFake(messages=iter([call("get_close", {"ticker": "BANK"}, "c1", 60), reply("BANK closed at 96.0.", 85)])),
                         tools=[get_close], name="quote_agent")
    for chunk in agent.stream({"messages": [HumanMessage("Where did BANK close?")]}, stream_mode="updates"):
        for node, update in chunk.items():                     # one dict per finished graph step
            last = update["messages"][-1]
            what = last.tool_calls[0]["name"] + str(last.tool_calls[0]["args"]) if getattr(last, "tool_calls", None) else last.content
            print(f"  node {node:<6} -> {last.type:<5} {what}")


@traceable(run_type="tool", name="position_size")
def position_size(cash: float, stop_distance: float, risk_fraction: float = 0.01) -> int:
    """Shares such that a move of stop_distance loses risk_fraction of cash.

    Plain Python, outside LangChain. With tracing on, @traceable makes each call a run in the tree.
    """
    return int(cash * risk_fraction / stop_distance)


def langsmith_part():
    say("6. LangSmith settings (documented, upload NOT run)")
    print("  export LANGSMITH_TRACING=true        # switch tracing on; no code change for LangChain / LangGraph")
    print("  export LANGSMITH_API_KEY=...         # where to send it")
    print("  export LANGSMITH_PROJECT=handbook    # optional; default project name is 'default'")
    print("  @traceable on plain functions; ls.tracing_context(enabled=True, tags=[...]) for one block")
    print("  per call: agent.invoke(..., config={'tags': ['demo'], 'metadata': {'user': 'u1'}})")
    print(f"  @traceable with tracing off still runs the function: position_size(10000, 2.5) = {position_size(10000, 2.5)}")
    print("  LANGSMITH_TRACING is", os.environ["LANGSMITH_TRACING"], "in this process: nothing was sent")


def main():
    cases()
    stream_updates()
    langsmith_part()


if __name__ == "__main__":
    main()
