"""Chapter 4 - Tasks: the unit of work you hand to an agent.

What it teaches
  A task is more than a prompt. It carries a goal, the inputs, the constraints,
  a done-check and the shape of the output, plus who does it and what it waits for.
    1. Task dataclass and brief(): how a task becomes the user message.
    2. lint(): why "look into ALFA" is a bad brief, field by field.
    3. TaskQueue: tasks with depends_on, run in dependency order, results of
       finished tasks passed forward as context, failures block what depends on them.
    4. The same queue when one task fails.

Run:  python3 -m chapters.ch04_tasks

Offline: each agent uses ScriptedLLM (prepared replies). To experiment:
  * add depends_on=["t9"] to a task and read the error from the queue;
  * make the report task's done-check stricter and watch it fail.
Numbers are made up. Education, not investment advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

from common.agent import Agent, ScriptedLLM, tool

CLOSES = {"ALFA": [100.0, 104.0, 110.0, 120.0], "BANK": [100.0, 99.0, 97.0, 96.0]}   # made-up weekly closes


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


# ------------------------------------------------------------ the task
@dataclass
class Task:
    id: str
    description: str                              # the goal, in one or two sentences
    expected_output: str                          # the shape of the answer, so it can be checked and reused
    context: dict = field(default_factory=dict)   # inputs the agent cannot find by itself
    constraints: list[str] = field(default_factory=list)
    agent: str = ""                               # who does it (a name looked up in the roster)
    tools: list[str] = field(default_factory=list)
    depends_on: list[str] = field(default_factory=list)
    done: Callable[[str], bool] | None = None     # done-check in code, not in the model's opinion
    status: str = "pending"                       # pending -> running -> done | failed | blocked
    result: str = ""

    def brief(self, upstream: dict[str, str] | None = None) -> str:
        """Render the task as the user message the agent will read."""
        lines = [f"TASK {self.id}: {self.description}"]
        for k, v in {**self.context, **(upstream or {})}.items():
            lines.append(f"INPUT {k}: {v}")
        lines += [f"RULE: {c}" for c in self.constraints]
        lines.append(f"OUTPUT: {self.expected_output}")
        return "\n".join(lines)


def lint(task: Task) -> list[str]:
    """What a reviewer would ask before letting this task run."""
    problems = []
    if len(task.description.split()) < 6:
        problems.append("goal too short to act on")
    if not task.expected_output:
        problems.append("no expected output: the agent picks its own format")
    if task.done is None:
        problems.append("no done-check: nobody can tell if it worked")
    if not task.constraints:
        problems.append("no constraints: scope and limits are left to chance")
    if not task.agent:
        problems.append("no owner")
    return problems


# ------------------------------------------------------------ the queue
class TaskQueue:
    """Runs tasks in dependency order. Small on purpose: no threads, no retries."""

    def __init__(self, tasks: list[Task]):
        self.tasks = {t.id: t for t in tasks}
        for t in tasks:
            missing = [d for d in t.depends_on if d not in self.tasks]
            if missing:
                raise ValueError(f"{t.id} depends on unknown task(s) {missing}")
        self._check_no_cycle()

    def _check_no_cycle(self):
        state: dict[str, int] = {}                # 1 = being visited, 2 = finished

        def visit(tid: str, path: list[str]):
            if state.get(tid) == 2:
                return
            if state.get(tid) == 1:
                raise ValueError("cycle: " + " -> ".join(path + [tid]))
            state[tid] = 1
            for d in self.tasks[tid].depends_on:
                visit(d, path + [tid])
            state[tid] = 2
        for tid in self.tasks:
            visit(tid, [])

    def ready(self) -> list[Task]:
        """Pending tasks whose dependencies are all done."""
        return [t for t in self.tasks.values() if t.status == "pending"
                and all(self.tasks[d].status == "done" for d in t.depends_on)]

    def block_dependents(self):
        changed = True
        while changed:                            # a blocked task blocks its own dependents too
            changed = False
            for t in self.tasks.values():
                if t.status == "pending" and any(self.tasks[d].status in ("failed", "blocked")
                                                 for d in t.depends_on):
                    t.status, changed = "blocked", True

    def run(self, roster: dict[str, Agent]) -> list[list[str]]:
        waves = []
        while batch := self.ready():              # one wave = tasks that could run in parallel
            waves.append([t.id for t in batch])
            for t in batch:
                t.status = "running"
                upstream = {f"result of {d}": self.tasks[d].result for d in t.depends_on}
                worker = roster[t.agent]
                if t.tools:                       # the task narrows the agent to the tools it names
                    worker = replace(worker, tools=[x for x in worker.tools if x.name in t.tools])
                out = worker.run(t.brief(upstream))
                t.result = out.output
                ok = out.stopped == "final" and (t.done is None or t.done(t.result))
                t.status = "done" if ok else "failed"
                print(f"  [{t.status:<6}] {t.id} by {t.agent:<10} -> {t.result[:60]}")
            self.block_dependents()
        return waves


# ------------------------------------------------------------ demo data
@tool
def four_week_return(ticker: str) -> str:
    """Percent change from the first to the last of the stored weekly closes."""
    c = CLOSES[ticker]
    return f"{ticker} {100 * (c[-1] / c[0] - 1):+.1f}%"


def make_tasks() -> list[Task]:
    return [
        Task("t1", "Compute the 4-week return of ALFA from the stored weekly closes.",
             "One line: TICKER then signed percent with 1 decimal.",
             context={"ticker": "ALFA"}, constraints=["Use the four_week_return tool. No estimates."],
             agent="analyst", tools=["four_week_return"], done=lambda s: "ALFA" in s and "%" in s),
        Task("t2", "Compute the 4-week return of BANK from the stored weekly closes.",
             "One line: TICKER then signed percent with 1 decimal.",
             context={"ticker": "BANK"}, constraints=["Use the four_week_return tool. No estimates."],
             agent="analyst", tools=["four_week_return"], done=lambda s: "BANK" in s and "%" in s),
        Task("t3", "Write a two-sentence comparison of the two returns for a weekly note.",
             "Exactly 2 sentences, both tickers named, both numbers quoted.",
             constraints=["Only use numbers from the inputs.", "No forecast, no advice."],
             agent="writer", depends_on=["t1", "t2"],
             done=lambda s: "ALFA" in s and "BANK" in s and s.count("%") == 2),
        Task("t4", "Check that every number in the note matches the task results.",
             "PASS or FAIL plus one reason.",
             constraints=["Compare digits exactly."], agent="reviewer", depends_on=["t3"],
             done=lambda s: s.startswith("PASS")),
    ]


def make_roster(analyst_script: list) -> dict[str, Agent]:
    def write(messages):                          # the writer "model" quotes its inputs, like a careful writer
        brief = messages[-1]["content"]
        nums = [ln.split(": ", 1)[1] for ln in brief.splitlines() if ln.startswith("INPUT result of")]
        return f"Over four weeks {nums[0]}. Over the same period {nums[1]}."
    return {
        "analyst": Agent("analyst", "You compute returns with tools.", [four_week_return],
                         llm=ScriptedLLM(analyst_script)),
        "writer": Agent("writer", "You write short factual notes.", llm=ScriptedLLM([write])),
        "reviewer": Agent("reviewer", "You verify numbers.", llm=ScriptedLLM(["PASS: both numbers match t1 and t2."])),
    }


GOOD_ANALYST = [{"tool": "four_week_return", "args": {"ticker": "ALFA"}}, "ALFA +20.0%",
                {"tool": "four_week_return", "args": {"ticker": "BANK"}}, "BANK -4.0%"]


def main():
    say("1. A task and the brief the agent reads")
    tasks = make_tasks()
    print(tasks[0].brief())

    say("2. Bad brief vs good brief")
    bad = Task("b1", "Look into ALFA.", "")
    print(f'bad : "{bad.description}"')
    for p in lint(bad):
        print("   -", p)
    print(f'good: "{tasks[0].description}"')
    print("   problems:", lint(tasks[0]) or "none")

    say("3. The task graph, run in dependency order")
    q = TaskQueue(tasks)
    for t in tasks:
        print(f"  {t.id} <- {t.depends_on or 'nothing'}  ({t.agent})")
    waves = q.run(make_roster(GOOD_ANALYST))
    print("waves:", waves, "(tasks in one wave do not depend on each other)")
    print("what t3 was given:")
    print("  " + q.tasks["t3"].brief({f"result of {d}": q.tasks[d].result for d in ["t1", "t2"]}).replace("\n", "\n  "))

    say("4. One task fails: everything downstream is blocked, not guessed")
    broken = GOOD_ANALYST[:3] + ["I could not get the number."]      # t2's answer fails its done-check
    q2 = TaskQueue(make_tasks())
    q2.run(make_roster(broken))
    print("statuses:", {t.id: t.status for t in q2.tasks.values()})

    say("5. The queue refuses a graph it cannot run")
    for label, extra in [("missing task", Task("t5", "x", "y", depends_on=["t9"])),
                         ("loop in the graph", Task("t1", "x", "y", depends_on=["t4"]))]:
        try:
            TaskQueue([t for t in make_tasks() if t.id != extra.id] + [extra])
        except ValueError as e:
            print(f"  {label:<18} -> {e}")


if __name__ == "__main__":
    main()
