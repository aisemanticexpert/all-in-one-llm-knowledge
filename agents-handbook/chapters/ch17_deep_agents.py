"""Chapter 17 - Deep agents: planning, a virtual filesystem, subagents and skills.

What it teaches
  create_deep_agent (package deepagents, 0.7.x here) returns the same kind of
  compiled graph as create_agent, with four things already wired in:
    1. file tools: ls, read_file, write_file, edit_file, delete, glob, grep
    2. the task tool, which starts a subagent with a fresh context
    3. skills=[...]: folders with a SKILL.md; only name + description are put
       in the system prompt, the body is read with read_file when needed
    4. planning: the write_todos tool, but only if you add TodoListMiddleware
       yourself (it stopped being a default in deepagents 0.7.0)

Run:  python3 -m chapters.ch17_deep_agents

What ran for real here: every part below, on the installed deepagents, with
a scripted chat model (ToolFake). The scripted model decides nothing: it
replays the tool calls we wrote. So this file proves what the harness does
with those calls (which tools are bound, where files go, what a subagent
sees, what the skills middleware adds to the prompt). It cannot prove that a
real model would choose to read the skill. That needs an API key.
Not run here: memory=[...], permissions=[...], interrupt_on, fork mode,
async subagents, StoreBackend, CompositeBackend.

To experiment:
  * part 1: add your own @tool to tools=[...] and see it listed after the built-ins;
  * part 2: script edit_file with an old_string that is not in the file and
    read the error text the model would get back;
  * part 3: give the critic "tools": [] and compare what is bound to it.
"""
from __future__ import annotations

import os
import shutil
import tempfile

from langchain.agents.middleware import TodoListMiddleware
from langchain.messages import AIMessage, HumanMessage
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langgraph.checkpoint.memory import InMemorySaver

BOUND: dict[str, list[str]] = {}           # label -> tool names the harness offered that model
SAW: dict[str, list[list]] = {}            # label -> the messages of each model call

SKILL_MD = """---
name: portfolio-report
description: Use when asked to write a portfolio summary report.
---
# Portfolio report
1. Read /holdings.csv.
2. Check that the weights sum to 1 (ask the critic).
3. Write /report.md: one line per ticker, weight as a percent.
"""


class ToolFake(GenericFakeChatModel):
    """Scripted chat model that also records what the harness gave it."""

    label: str = ""

    def bind_tools(self, tools, **kwargs):
        BOUND[self.label] = [getattr(t, "name", None) or t.get("name", "?") for t in tools]
        return self

    def _generate(self, messages, *args, **kwargs):
        SAW.setdefault(self.label, []).append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def fake(label: str, *replies) -> ToolFake:
    return ToolFake(messages=iter(list(replies)), label=label)


def call(name: str, args: dict, id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": id, "type": "tool_call"}])


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


def show(messages):
    for m in messages:
        if m.type == "ai" and m.tool_calls:
            t = m.tool_calls[0]
            args = ", ".join(f"{k}={str(v)[:34]!r}" for k, v in t["args"].items())
            print(f"  ai    -> {t['name']}({args})")
        else:
            first = str(m.content).splitlines()[0] if m.content else ""
            print(f"  {m.type:<5} {first[:84]}")


def system_text(message) -> str:
    """The system prompt arrives as a list of text blocks (one per middleware). Join them."""
    c = message.content
    return c if isinstance(c, str) else "".join(b.get("text", "") for b in c)


# ------------------------------------------------------------ 1. what "deep" adds
def part1_tools():
    say("1. tools a deep agent binds")
    create_deep_agent(model=fake("plain", "ok")).invoke({"messages": [HumanMessage("hi")]})
    create_deep_agent(model=fake("todo", "ok"), middleware=[TodoListMiddleware()]).invoke({"messages": [HumanMessage("hi")]})
    print("default                 :", BOUND["plain"])
    print("+ TodoListMiddleware()  :", [t for t in BOUND["todo"] if t not in BOUND["plain"]], "is added")


# ------------------------------------------------------------ 2. the virtual filesystem
def part2_state_files():
    say("2. files live in graph state (StateBackend, the default)")
    model = fake("files",
                 call("write_file", {"file_path": "/plan.md", "content": "step 1: scan\nstep 2: size"}, "c1"),
                 call("edit_file", {"file_path": "/plan.md", "old_string": "size", "new_string": "size positions"}, "c2"),
                 call("ls", {"path": "/"}, "c3"),
                 call("grep", {"pattern": "scan"}, "c4"),
                 call("read_file", {"file_path": "/plan.md"}, "c5"),
                 "done")
    out = create_deep_agent(model=model).invoke({"messages": [HumanMessage("make a plan file")]})
    show(out["messages"])
    print("  state keys      :", list(out))
    print("  state['files']  :", {p: f["content"] for p, f in out["files"].items()})
    print("  nothing was written to disk: the 'file' is a dict entry that the checkpointer saves with the thread")


# ------------------------------------------------------------ 3. skills + todos + a subagent + a real folder
def part3_full_run():
    say("3. skills, todos, the task tool, a real folder")
    ws = tempfile.mkdtemp(prefix="deep_ws_")
    os.makedirs(f"{ws}/skills/portfolio-report")
    with open(f"{ws}/skills/portfolio-report/SKILL.md", "w") as f:
        f.write(SKILL_MD)
    with open(f"{ws}/holdings.csv", "w") as f:
        f.write("ticker,weight\nALFA,0.6\nBANK,0.4\n")

    main_model = fake(
        "main",
        call("write_todos", {"todos": [{"content": "read the skill and the holdings", "status": "in_progress"},
                                       {"content": "have the weights checked", "status": "pending"},
                                       {"content": "write report.md", "status": "pending"}]}, "c1"),
        call("read_file", {"file_path": "/skills/portfolio-report/SKILL.md"}, "c2"),
        call("read_file", {"file_path": "/holdings.csv"}, "c3"),
        call("task", {"description": "Check that these weights sum to 1: ALFA 0.6, BANK 0.4. Reply OK or the error.",
                      "subagent_type": "critic"}, "c4"),
        call("write_file", {"file_path": "/report.md", "content": "ALFA 60%\nBANK 40%\n"}, "c5"),
        call("write_todos", {"todos": [{"content": "read the skill and the holdings", "status": "completed"},
                                       {"content": "have the weights checked", "status": "completed"},
                                       {"content": "write report.md", "status": "completed"}]}, "c6"),
        "Report written to /report.md: ALFA 60%, BANK 40% (weights checked, they sum to 1).")
    critic_model = fake("critic", "OK: 0.6 + 0.4 = 1.0")

    agent = create_deep_agent(
        model=main_model,
        system_prompt="You are a portfolio assistant.",
        subagents=[{"name": "critic",                         # the value the model passes as subagent_type
                    "description": "Checks numbers and arithmetic.",   # shown inside the task tool's description
                    "system_prompt": "You check arithmetic. Reply OK or the error.",
                    "model": critic_model}],                  # optional: a cheaper model for this subagent
        skills=["/skills/"],                                  # a path INSIDE the backend, not on your disk
        middleware=[TodoListMiddleware()],
        backend=FilesystemBackend(root_dir=ws, virtual_mode=True),   # "/" for the agent is ws on disk
        checkpointer=InMemorySaver(),
    )
    out = agent.invoke({"messages": [HumanMessage("Write the portfolio report.")]}, {"configurable": {"thread_id": "t1"}})
    show(out["messages"])

    print("\n  todos in state     :", [(t["status"], t["content"]) for t in out["todos"]])
    with open(f"{ws}/report.md") as f:
        print("  on disk in ws      :", sorted(os.listdir(ws)), "->", f.read().split())
    shutil.rmtree(ws)                                         # the demo folder is throwaway
    print("  bound to main      :", BOUND["main"])
    print("  bound to critic    :", BOUND["critic"], "(no task, no write_todos)")
    crit = SAW["critic"][0]
    print("  critic saw         :", [(m.type, system_text(m)[:46]) for m in crit])
    sys_prompt = system_text(SAW["main"][0][0])
    skill_lines = [ln.strip() for ln in sys_prompt.splitlines() if "portfolio-report" in ln]
    print("  skill in main's system prompt (metadata only, level 1):")
    for ln in skill_lines:
        print("     ", ln)
    print("  skill body in system prompt?", "Write /report.md" in sys_prompt, "| read later with read_file:",
          any("Write /report.md" in str(m.content) for m in out["messages"] if m.type == "tool"))
    print(f"  main system prompt : {len(sys_prompt)} characters (yours + todo rules + skills section)")


def main():
    part1_tools()
    part2_state_files()
    part3_full_run()


if __name__ == "__main__":
    main()
