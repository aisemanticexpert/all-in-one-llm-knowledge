"""Chapter 5 - The agent loop from scratch.

What it teaches
  An agent is a while-loop around a model:
      messages -> model -> (tool call?) -> run tool -> append observation -> repeat
  Part 1 builds that loop in about 40 lines with no helper library.
  Part 2 adds what a loop needs before you can trust it: stop conditions
  (final answer, max steps, token budget, time budget, human stop, repeated
  action), and errors returned to the model as observations.
  Part 3 runs the same task on common/agent.py to show it is the same loop.

Run:  python3 -m chapters.ch05_agent_loop

The "model" here is a script (a list of prepared replies), so the run is
identical on every machine and costs nothing. To experiment:
  * lower MAX_STEPS to 2 and watch the run stop with reason "max_steps";
  * delete the try/except in run_tool() and see one bad argument kill the run;
  * set LLM_PROVIDER / LLM_MODEL and pass a real client to part 3.
"""
from __future__ import annotations

import ast
import json
import operator
import time

from common.agent import Agent, ScriptedLLM, tool

MAX_STEPS = 8
CLOSES = {"ALFA": 120.0, "BANK": 96.0, "GOLD": 61.5}      # made-up tickers, made-up prices
QUESTION = "Which closed higher, ALFA or BANK, and by what percent?"
SYSTEM = "Answer with numbers from the tools. Never guess a price."


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


# ------------------------------------------------------------ tools (plain functions)
def get_close(ticker: str) -> float:
    """Latest close for a ticker."""
    if ticker not in CLOSES:
        raise KeyError(f"unknown ticker {ticker}; known: {sorted(CLOSES)}")
    return CLOSES[ticker]


def calc(expression: str) -> float:
    """Evaluate arithmetic. The model does the reasoning, code does the maths."""
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def ev(node):                                           # walk the syntax tree; never eval() model text
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        raise ValueError("only numbers and + - * / ( ) are allowed")
    return round(ev(ast.parse(expression, mode="eval").body), 4)


TOOLS = {"get_close": get_close, "calc": calc}


# ------------------------------------------------------------ a scripted model
def scripted_model(script: list[dict]):
    """Return a function that behaves like a model: messages in, one reply out.
    A reply is {"thought", "tool", "args"} (act) or {"thought", "final"} (answer).
    A real model produces the same two shapes; only the brain is different."""
    replies = iter(script)
    last = script[-1]

    def model(messages: list[dict]) -> dict:
        return next(replies, last)                          # past the end: repeat the last reply
    return model


GOOD_SCRIPT = [
    {"thought": "I need both closes. ALFA first.", "tool": "get_close", "args": {"ticker": "ALFA"}},
    {"thought": "Now BANK.", "tool": "get_close", "args": {"ticker": "BANK"}},
    {"thought": "ALFA is higher. Percent gap = (120-96)/96*100.", "tool": "calc",
     "args": {"expression": "(120.0-96.0)/96.0*100"}},
    {"thought": "I have everything.", "final": "ALFA closed higher: 120.00 vs 96.00, a gap of 25.0%."},
]


# ------------------------------------------------------------ part 1: the bare loop
def bare_loop(question: str, model, tools: dict, max_steps: int = MAX_STEPS) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        reply = model(messages)                             # THINK: the model reads everything so far
        messages.append({"role": "assistant", "content": json.dumps(reply)})
        if "final" in reply:                                # no tool wanted = the answer
            print(f"step {step}  final   {reply['final']}")
            return reply["final"]
        name, args = reply["tool"], reply["args"]
        observation = tools[name](**args)                   # ACT: our code runs the tool
        print(f"step {step}  act     {name}({args})")
        print(f"        observe {observation}")
        messages.append({"role": "tool", "content": str(observation)})   # OBSERVE
    return "stopped: step limit"


# ------------------------------------------------------------ part 2: a loop you can trust
def tokens(messages: list[dict]) -> int:
    """Rough count: 1 word is about 1.3 tokens. Real code reads usage from the API reply."""
    return int(sum(len(str(m["content"]).split()) for m in messages) * 1.3)


def run_tool(tools: dict, name: str, args: dict) -> str:
    """Never raise into the loop. An error string is an observation the model can act on."""
    if name not in tools:
        return f"error: unknown tool {name}; available: {sorted(tools)}"
    try:
        return str(tools[name](**args))
    except TypeError as e:                                  # wrong or missing argument names
        return f"error: bad arguments for {name}: {e}"
    except Exception as e:
        return f"error: {type(e).__name__}: {e}"


def guarded_loop(question: str, model, tools: dict, *, max_steps: int = MAX_STEPS,
                 token_budget: int = 2000, time_budget_s: float = 30.0,
                 max_repeats: int = 2, should_stop=lambda: False) -> dict:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": question}]
    trace, seen, spent, t0 = [], {}, 0, time.perf_counter()

    def done(reason: str, output: str) -> dict:
        return {"output": output, "stopped": reason, "steps": len(trace), "tokens": spent,
                "trace": trace, "messages": messages}

    for step in range(1, max_steps + 1):
        if should_stop():                                   # a person pressed stop
            return done("human_stop", "Stopped by the operator.")
        if time.perf_counter() - t0 > time_budget_s:
            return done("time_budget", "Stopped: time budget used up.")
        prompt_tokens = tokens(messages)                    # the whole history is re-sent every step
        if spent + prompt_tokens > token_budget:
            return done("token_budget", f"Stopped: {spent} of {token_budget} tokens spent, "
                                        f"next call needs {prompt_tokens}.")
        reply = model(messages)
        spent += prompt_tokens + tokens([{"content": json.dumps(reply)}])
        messages.append({"role": "assistant", "content": json.dumps(reply)})
        if "final" in reply:
            trace.append((step, reply.get("thought", ""), "final answer", reply["final"], prompt_tokens))
            return done("final", reply["final"])
        name, args = reply["tool"], reply.get("args", {})
        key = name + json.dumps(args, sort_keys=True)       # same tool + same args = same action
        seen[key] = seen.get(key, 0) + 1
        if seen[key] > max_repeats:
            return done("repeated_action", f"Stopped: {name}({args}) asked {seen[key]} times.")
        observation = run_tool(tools, name, args)
        trace.append((step, reply.get("thought", ""), f"{name}({json.dumps(args)})", observation, prompt_tokens))
        messages.append({"role": "tool", "content": observation})
    return done("max_steps", f"Stopped: no final answer after {max_steps} steps.")


def print_trace(result: dict):
    print(f"{'step':<5}{'prompt tok':<11}{'thought / action / observation'}")
    for step, thought, action, observation, ptok in result["trace"]:
        print(f"{step:<5}{ptok:<11}think   {thought}")
        print(f"{'':<16}act     {action}")
        print(f"{'':<16}observe {observation[:70]}")
    print(f"-> stopped={result['stopped']}  steps={result['steps']}  tokens={result['tokens']}")
    print(f"-> output: {result['output']}")


# ------------------------------------------------------------ part 3: the shared runtime
def same_task_on_common_agent() -> str:
    close_tool = tool(get_close)                            # @tool builds the JSON schema from type hints
    calc_tool = tool(calc)
    llm = ScriptedLLM([{"tool": s["tool"], "args": s["args"]} if "tool" in s else s["final"]
                       for s in GOOD_SCRIPT])
    agent = Agent("analyst", SYSTEM, [close_tool, calc_tool], llm=llm, max_steps=MAX_STEPS)
    result = agent.run(QUESTION)
    print(result.trace())
    print(f"-> stopped={result.stopped}  tokens={result.tokens}")
    return result.output


def main():
    say("1. The bare loop (about 40 lines, no library)")
    print("user:", QUESTION)
    answer = bare_loop(QUESTION, scripted_model(GOOD_SCRIPT), TOOLS)

    say("2. Same run with guards: a think-act-observe trace")
    good = guarded_loop(QUESTION, scripted_model(GOOD_SCRIPT), TOOLS)
    print_trace(good)
    print("prompt tokens per step:", [row[4] for row in good["trace"]],
          "(history is re-sent each step, so it only grows)")

    say("3. A tool error becomes an observation, and the model recovers")
    typo = [{"thought": "Get ALFA.", "tool": "get_close", "args": {"ticker": "ALPHA"}},
            {"thought": "Typo. The error lists ALFA.", "tool": "get_close", "args": {"ticker": "ALFA"}},
            {"thought": "Done.", "final": "ALFA closed at 120.00."}]
    print_trace(guarded_loop("What did ALFA close at?", scripted_model(typo), TOOLS))

    say("4. The bare loop on the same typo: one exception ends everything")
    try:
        bare_loop("What did ALFA close at?", scripted_model(typo), TOOLS)
    except KeyError as e:
        print("CRASH KeyError:", e)

    say("5. A model stuck on one action: the repeat detector stops it")
    stuck = [{"thought": "Check GOLD again.", "tool": "get_close", "args": {"ticker": "GOLD"}}]
    r = guarded_loop("Is GOLD moving?", scripted_model(stuck), TOOLS)
    print(f"stopped={r['stopped']} after {r['steps']} tool runs: {r['output']}")

    say("6. Without the detector, max_steps is the last line of defence")
    r = guarded_loop("Is GOLD moving?", scripted_model(stuck), TOOLS, max_repeats=99, max_steps=5)
    print(f"stopped={r['stopped']} after {r['steps']} tool runs, {r['tokens']} tokens paid for nothing")

    say("7. Token budget, and a human stop")
    r = guarded_loop(QUESTION, scripted_model(GOOD_SCRIPT), TOOLS, token_budget=200)
    print(f"stopped={r['stopped']}: {r['output']}")
    clicks = iter([False, False, True])                     # the operator presses stop before step 3
    r = guarded_loop(QUESTION, scripted_model(GOOD_SCRIPT), TOOLS, should_stop=lambda: next(clicks))
    print(f"stopped={r['stopped']} after {r['steps']} steps: {r['output']}")

    say("8. common/agent.py is the same loop")
    shared = same_task_on_common_agent()
    print("same answer as part 1:", shared == answer)


if __name__ == "__main__":
    main()
