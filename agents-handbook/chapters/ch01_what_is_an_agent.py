"""Chapter 1 - What an agent is (and is not).

What it teaches
  The same customer question answered three ways:
    1. CHATBOT   one model call, no tools. It can only talk.
    2. WORKFLOW  a programmer fixed the steps in code. The model fills in one step.
    3. AGENT     the model picks its own next step, in a loop, using tools.
  Then the parts of an agent (model, instructions, tools, task, memory, loop,
  guardrails) printed from a real run, and a checklist for when NOT to build one.

Run:  python3 -m chapters.ch01_what_is_an_agent

Offline: the "model" is ScriptedLLM, which replays replies written in this file.
It is a stand-in so the plumbing can be watched for free. With a real model
(LLM_PROVIDER=ollama LLM_MODEL=llama3.2) delete the `llm=` argument and the same
Agent code runs: only the decisions come from the model instead of the script.

Experiments
  * Change QUESTION_2 and watch the workflow fail while the agent copes.
  * Set max_steps=1 on the agent and read result.stopped.
  * Add a third order and ask about it.
"""
from __future__ import annotations

from common.agent import Agent, ScriptedLLM, tool

# A made-up shop. In real life this is a database or an API.
ORDERS = {
    "A17": {"status": "packed", "ships": "Fri", "item": "desk lamp"},
    "B42": {"status": "delivered", "ships": "Mon", "item": "notebook"},
}

QUESTION_1 = "Where is order A17?"
QUESTION_2 = "Which of my orders A17 and B42 has not arrived yet?"


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


# ------------------------------------------------------------ tools
@tool
def get_order(order_id: str) -> dict:
    """Look up one order by its id, e.g. A17. Returns status, ship day, item."""
    if order_id not in ORDERS:
        raise ValueError(f"no order {order_id!r}; known ids: {sorted(ORDERS)}")
    return ORDERS[order_id]


# ------------------------------------------------------------ 1. chatbot
def chatbot(question: str) -> str:
    """One call, no tools. The model has only its training data and the text
    you send, so it cannot know anything about this shop's orders."""
    llm = ScriptedLLM(["I cannot see your orders. Please check the order page."])
    reply = llm.chat([{"role": "system", "content": "You are a shop assistant."},
                      {"role": "user", "content": question}])
    return reply.text


# ------------------------------------------------------------ 2. workflow
def workflow(question: str) -> str:
    """The programmer decided the path: find ONE order id -> look it up ->
    ask the model to phrase the answer. The path never changes."""
    ids = [w.strip("?.,") for w in question.split() if w.strip("?.,") in ORDERS]
    if not ids:
        return "Please give me an order id."
    order = get_order(order_id=ids[0])            # step 2 is always this, by design
    llm = ScriptedLLM([lambda msgs: f"Order {ids[0]} is {order['status']} "
                                    f"(ships {order['ships']})."])
    return llm.chat([{"role": "user", "content": f"Phrase this for a customer: {order}"}]).text


# ------------------------------------------------------------ 3. agent
def first_agent() -> Agent:
    """The first agent of the book. Page 4 explains every line."""
    brain = ScriptedLLM([
        {"tool": "get_order", "args": {"order_id": "A17"}},   # model reply 1: act
        "A17 is packed and ships on Friday.",                 # model reply 2: answer
    ])
    return Agent("desk", "You answer order questions. Look orders up; never guess.",
                 [get_order], llm=brain)


def comparing_agent() -> Agent:
    """Same agent code, harder question. The script stands in for a model that
    decides to look at BOTH orders before answering. Nobody coded that path."""
    brain = ScriptedLLM([
        {"tool": "get_order", "args": {"order_id": "A17"}},
        {"tool": "get_order", "args": {"order_id": "B42"}},
        "B42 was delivered. A17 has not arrived yet: it is packed and ships on Friday.",
    ])
    return Agent("desk", "You answer order questions. Look orders up; never guess.",
                 [get_order], llm=brain, max_steps=6)


# ------------------------------------------------------------ anatomy
def anatomy(agent: Agent, task: str):
    """Print each part of the agent from the live objects."""
    result = agent.run(task)
    parts = [
        ("model", f"{type(agent.llm).__name__} (the part that decides)"),
        ("instructions", agent.instructions),
        ("tools", ", ".join(t.name for t in agent.tools)),
        ("task", task),
        ("memory", f"{len(result.messages)} messages kept during this run"),
        ("loop", f"{sum(s.kind == 'model' for s in result.steps)} tool rounds, "
                 f"limit max_steps={agent.max_steps}"),
        ("guardrails", f"step limit; approve callback = {agent.approve}"),
    ]
    for name, value in parts:
        print(f"  {name:<13}{value}")
    return result


# ------------------------------------------------------------ when not to
CHECKLIST = [
    # (question, answer that points AWAY from an agent, cheaper design)
    ("Can you write the steps down before the task starts?", True, "workflow (plain code + model calls)"),
    ("Is one model call with good context enough?", True, "single call, maybe with retrieval"),
    ("Is a wrong action expensive and hard to undo?", True, "workflow with a human approval step"),
    ("Must the answer come back in under a second?", True, "single call or plain code"),
]


def should_i_build_an_agent(answers: list[bool]) -> str:
    """First 'yes' wins. An agent is the answer only when every row is 'no':
    the path is unknown in advance, tools are needed, and mistakes can be caught."""
    for (question, bad, instead), ans in zip(CHECKLIST, answers):
        if ans == bad:
            return f"no agent -> {instead}   [{question} yes]"
    return "agent: open-ended path, tools needed, errors recoverable"


def main():
    say("1. CHATBOT: one call, no tools")
    print("Q:", QUESTION_1)
    print("A:", chatbot(QUESTION_1))

    say("2. WORKFLOW: steps fixed by the programmer")
    print("Q:", QUESTION_1)
    print("A:", workflow(QUESTION_1))
    print("Q:", QUESTION_2)
    print("A:", workflow(QUESTION_2), "  <- only looked at the first id: wrong path for this question")

    say("3. AGENT: the model picks the next step")
    result = first_agent().run(QUESTION_1)
    print("Q:", QUESTION_1)
    print("A:", result.output)
    print(result.trace())
    result = comparing_agent().run(QUESTION_2)
    print("\nQ:", QUESTION_2)
    print("A:", result.output)
    print(result.trace())
    print(f"stopped={result.stopped}  tokens(word count here)={result.tokens}")

    say("4. ANATOMY of the agent that just ran")
    anatomy(comparing_agent(), QUESTION_2)

    say("5. GUARDRAIL: the step limit")
    looping = Agent("desk", "You answer order questions.", [get_order], max_steps=3,
                    llm=ScriptedLLM([{"tool": "get_order", "args": {"order_id": "A17"}}]))
    r = looping.run(QUESTION_1)       # the script never gives a final answer
    print(f"stopped={r.stopped!r}: {r.output}")

    say("6. WHEN NOT TO BUILD AN AGENT")
    cases = {
        "Translate this paragraph": [False, True, False, False],
        "Every night: load file, validate, email report": [True, False, False, False],
        "Send a payment when the invoice looks right": [False, False, True, False],
        "Find why the build fails and fix it": [False, False, False, False],
    }
    for task, answers in cases.items():
        print(f"  {task:<48} {should_i_build_an_agent(answers)}")


if __name__ == "__main__":
    main()
