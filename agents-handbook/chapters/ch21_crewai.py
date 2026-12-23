"""Chapter 21 - CrewAI: Agent(role, goal, backstory), Task, Crew, Process, Flows.

What it teaches
  1. The three nouns: an Agent (who), a Task (what, and what "done" looks like),
     a Crew (who does which task, in which order).
  2. How role / goal / backstory become the system prompt, and how a Task's
     description / expected_output become the user message. The prompts are printed.
  3. Task(context=[...]): the output of one task is pasted into the next.
  4. Process.sequential vs Process.hierarchical (a manager agent delegates).
  5. Flows: @start, @listen, @router and self.state for ordered, stateful steps.

What ran for real here
  Everything in this file runs on the real crewai package (written and run on
  crewai 1.6.1; the docs in Dec 2026 describe the 1.15 line, whose quickstart
  scaffolds a Flow and keeps agents in JSONC files, but these classes are the same).
  The only stand-in is the model: ScriptLLM subclasses crewai.BaseLLM and replays
  prepared replies, so no API key and no network are needed.
  With a real model: delete llm=..., set OPENAI_API_KEY (or pass llm="provider/model").

Run:  python3 -m chapters.ch21_crewai
Try:  change the backstory and rerun part 1 to see the system prompt change;
      change AMOUNT in part 4 to 300 and watch the router take the other branch.
"""
import contextlib
import copy
import io
import os

# CrewAI sends telemetry and, on a machine's first run, asks an interactive
# "view your traces?" question. Both are off for a quiet, offline demo.
os.environ.setdefault("CREWAI_TESTING", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

import crewai
from crewai import Agent, BaseLLM, Crew, Process, Task
from crewai.flow.flow import Flow, listen, router, start
from crewai.tools import tool

CLAIMS = {"C-17": "status=OPEN reserve=1200 type=motor"}
AMOUNT = 1200


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (66 - len(title))}")


class ScriptLLM(BaseLLM):
    """A model that replays prepared replies and remembers every prompt it was sent.

    CrewAI only needs call(messages) -> str from a custom LLM. Because this one
    reports no native function calling, CrewAI uses its text protocol:
        Action: <tool> / Action Input: <json>   asks for a tool
        Final Answer: <text>                    ends the task
    """

    def __init__(self, script: list[str], name: str = "script"):
        super().__init__(model=name)
        self.script, self.seen = list(script), []

    def call(self, messages, tools=None, callbacks=None, available_functions=None,
             from_task=None, from_agent=None, response_model=None):
        self.seen.append(copy.deepcopy(messages))     # CrewAI mutates the list later
        return self.script.pop(0) if len(self.script) > 1 else self.script[0]

    def supports_function_calling(self) -> bool:
        return False


def act(tool_name: str, args: str) -> str:
    return f"Thought: I need the record.\nAction: {tool_name}\nAction Input: {args}"


def final(text: str) -> str:
    return f"Thought: I now know the final answer\nFinal Answer: {text}"


@tool("lookup_claim")
def lookup_claim(claim_id: str) -> str:
    """Return status, reserve and type for a claim id such as C-17."""
    return CLAIMS.get(claim_id, f"error: no claim {claim_id}")


# ------------------------------------------------------------ 1. hello crew
def hello_crew():
    say("1. One agent, one task, one crew")
    llm = ScriptLLM([act("lookup_claim", '{"claim_id": "C-17"}'),
                     final("C-17 is OPEN, reserve 1200, motor.")])
    analyst = Agent(
        role="Claims analyst",                              # who it is
        goal="Report the facts of claim {claim}",           # what it is trying to achieve
        backstory="Ten years in motor claims. Looks every claim up and never guesses.",
        tools=[lookup_claim],
        llm=llm,
    )
    find = Task(
        description="Find the status and reserve of claim {claim}.",
        expected_output="One line: id, status, reserve, type.",    # the done-criteria
        agent=analyst,
    )
    crew = Crew(agents=[analyst], tasks=[find], process=Process.sequential)
    result = crew.kickoff(inputs={"claim": "C-17"})         # fills every {claim}
    print("result.raw      :", result.raw)
    print("model calls     :", len(llm.seen), "(1 asked for the tool, 1 gave the answer)")

    system, user = llm.seen[0][0]["content"], llm.seen[0][1]["content"]
    print("\nSYSTEM prompt CrewAI built (line 1 = role + backstory, line 2 = goal):")
    for line in system.splitlines()[:2]:
        print("   |", line)
    print("   | ... then the tool list and the Thought/Action/Final Answer format",
          f"({len(system.splitlines())} lines in all)")
    print("USER message CrewAI built (description + expected_output):")
    for line in [ln for ln in user.splitlines() if ln.strip()][:2]:
        print("   |", line)
    print("\nSecond call, last message (the tool result came back as 'Observation:'):")
    print("   |", llm.seen[1][-1]["content"].splitlines()[-1])


# ------------------------------------------------------------ 2. context between tasks
def two_tasks():
    say("2. Two agents, two tasks, context=[...]")
    llm = ScriptLLM([act("lookup_claim", '{"claim_id": "C-17"}'),
                     final("C-17 is OPEN, reserve 1200, motor."),
                     final("Your claim C-17 is open and we have set aside 1,200 for it.")])
    analyst = Agent(role="Claims analyst", goal="Report the facts of a claim",
                    backstory="Looks every claim up.", tools=[lookup_claim], llm=llm)
    writer = Agent(role="Customer letter writer", goal="Explain claim facts in plain words",
                   backstory="Writes short letters with no jargon.", llm=llm)
    find = Task(description="Find the status and reserve of claim C-17.",
                expected_output="One line: id, status, reserve, type.", agent=analyst)
    write = Task(description="Write one sentence telling the customer where the claim stands.",
                 expected_output="One plain sentence.", agent=writer,
                 context=[find])                          # paste find's output into this task
    result = Crew(agents=[analyst, writer], tasks=[find, write], process=Process.sequential).kickoff()
    for t in result.tasks_output:
        print(f"{t.agent:<22} -> {t.raw}")
    user = llm.seen[2][1]["content"]
    i = user.index("This is the context")
    print("\nWhat the writer was shown (cut from its user message):")
    for line in user[i:].splitlines()[:2]:
        print("   |", line)
    print("The writer never saw the analyst's tool call, only the task output.")


# ------------------------------------------------------------ 3. hierarchical
def hierarchical():
    say("3. Process.hierarchical: a manager delegates")
    manager_llm = ScriptLLM([
        act("Delegate work to coworker",
            '{"task": "Find status and reserve of claim C-17", '
            '"context": "The claim id is C-17.", "coworker": "Claims analyst"}'),
        final("C-17 is OPEN, reserve 1200 (checked by the claims analyst)."),
    ], "manager")
    worker_llm = ScriptLLM([act("lookup_claim", '{"claim_id": "C-17"}'),
                            final("C-17 is OPEN, reserve 1200, motor.")], "worker")
    analyst = Agent(role="Claims analyst", goal="Report the facts of a claim",
                    backstory="Looks every claim up.", tools=[lookup_claim], llm=worker_llm)
    job = Task(description="Tell me where claim C-17 stands.",
               expected_output="One line.")               # no agent=: the manager decides
    crew = Crew(agents=[analyst], tasks=[job], process=Process.hierarchical,
                manager_llm=manager_llm)
    print("result.raw      :", crew.kickoff().raw)
    manager_system = manager_llm.seen[0][0]["content"]
    print("manager role    :", manager_system.splitlines()[0][:60], "...")
    print("manager's tools :", [ln.split(": ", 1)[1] for ln in manager_system.splitlines()
                                if ln.startswith("Tool Name:")])
    brief = worker_llm.seen[0][1]["content"]
    print("brief the worker got:", [ln for ln in brief.splitlines() if ln.strip()][0])

    try:
        Crew(agents=[analyst], tasks=[Task(description="x", expected_output="y")],
             process=Process.hierarchical)
    except Exception as e:
        print("without manager_llm :", str(e).splitlines()[1].strip()[:88])
    try:
        Crew(agents=[analyst], tasks=[Task(description="x", expected_output="y")],
             process=Process.sequential)
    except Exception as e:
        print("sequential, no agent:", str(e).splitlines()[1].strip()[:88])


# ------------------------------------------------------------ 4. flows
class ClaimFlow(Flow):
    """Plain methods wired by decorators. No model is involved until a step calls one."""

    @start()                                   # runs first when kickoff() is called
    def intake(self):
        self.state["claim"] = "C-17"           # self.state is shared by every step
        return AMOUNT                          # the return value goes to the listeners

    @router(intake)                            # runs after intake; its return is a route label
    def by_size(self, amount):
        return "large" if amount > 1000 else "small"

    @listen("large")                           # runs only when the router returned "large"
    def senior_review(self):
        self.state["queue"] = "senior adjuster"
        return f"{self.state['claim']} -> senior adjuster"

    @listen("small")
    def fast_track(self):
        self.state["queue"] = "fast track"
        return f"{self.state['claim']} -> fast track"


def flows():
    say("4. Flow: @start, @router, @listen, self.state")
    flow = ClaimFlow()
    hide = io.StringIO()                                # CrewAI prints a start banner
    with contextlib.redirect_stdout(hide), contextlib.redirect_stderr(hide):
        out = flow.kickoff()
    print("kickoff() returned:", out)
    print("state             :", {k: v for k, v in flow.state.items() if k != "id"})
    print("state['id']       : a UUID CrewAI adds to every flow run (", len(flow.state["id"]), "chars )")
    print("A step in a Flow can call a Crew's kickoff(); that is how the two are combined.")


def main():
    print(f"crewai {crewai.__version__} (real library, scripted model, no network)")
    hello_crew()
    two_tasks()
    hierarchical()
    flows()


if __name__ == "__main__":
    main()
