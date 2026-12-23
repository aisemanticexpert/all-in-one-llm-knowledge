"""Chapter 3 - Tools.

What it teaches
  A model can only write text. A TOOL lets that text cause something:
      tool = Python function + name + description + JSON schema of arguments
  The model reads name/description/schema, writes a tool CALL (JSON), your code
  checks and runs it, and the RESULT goes back as a tool message. This file:
    1. shows the model failing without a tool
    2. writes a schema by hand
    3. gets the same schema from the @tool decorator and explains each line of it
    4. walks one call/result cycle with the real JSON at every step
    5. validates arguments before running anything
    6. returns errors the model can read and recover from
    7. separates read tools from write tools (approval before side effects)
    8. measures a bad tool design against a good one

Run:  python3 -m chapters.ch03_tools

Offline: ScriptedLLM plays the model. Its tool calls are written in this file,
including one deliberately wrong call so you can watch the recovery. Everything
on the tool side (schema, validation, execution, error text, approval) is real.

Experiments
  * Remove the docstring from get_order and print get_order.spec().
  * Add "rush" to the enum in CANCEL_SCHEMA and call it with reason="rush".
  * Make approve() return True and check ORDERS afterwards.
"""
from __future__ import annotations

import json

from common.agent import Agent, ScriptedLLM, Tool, tool

ORDERS = {
    "A17": {"status": "packed", "ships": "Fri", "item": "desk lamp", "total": 39.0,
            "warehouse_bin": "R4-17", "internal_note": "repeat customer", "supplier_id": "S-0091"},
    "B42": {"status": "delivered", "ships": "Mon", "item": "notebook", "total": 6.5,
            "warehouse_bin": "R1-02", "internal_note": "", "supplier_id": "S-0007"},
    "C03": {"status": "placed", "ships": "Tue", "item": "pen set", "total": 12.0,
            "warehouse_bin": "R2-11", "internal_note": "gift wrap", "supplier_id": "S-0007"},
}


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (62 - len(title))}")


def show(label: str, obj):
    print(f"{label}\n{json.dumps(obj, indent=2)}")


# ------------------------------------------------------------ 2. a schema by hand
def _get_order(order_id: str) -> dict:
    if order_id not in ORDERS:
        # Say what went wrong AND what to do next. The model reads this text.
        raise ValueError(f"no order {order_id!r}. Ids are one letter + two digits, "
                         f"e.g. A17. Call list_order_ids to see the valid ones.")
    o = ORDERS[order_id]
    return {"order_id": order_id, "status": o["status"], "ships": o["ships"], "item": o["item"]}


GET_ORDER_SCHEMA = {
    "type": "object",                                   # arguments always arrive as one JSON object
    "properties": {
        "order_id": {"type": "string",
                     "description": "Order id: one capital letter + two digits, e.g. A17"},
    },
    "required": ["order_id"],                           # the model must supply these
    "additionalProperties": False,                      # reject invented arguments
}

get_order_by_hand = Tool(
    name="get_order",
    description="Look up ONE order by id. Returns status, ship day and item. "
                "Use it before answering any question about an order.",
    parameters=GET_ORDER_SCHEMA,
    fn=_get_order,
)


# ------------------------------------------------------------ 3. the same from @tool
@tool
def get_order(order_id: str) -> dict:
    """Look up ONE order by id (one letter + two digits, e.g. A17).
    Returns status, ship day and item. Use it before answering any question
    about an order. For ids you do not know, call list_order_ids first."""
    return _get_order(order_id)


@tool
def list_order_ids() -> list:
    """List the ids of this customer's orders. Takes no arguments."""
    return sorted(ORDERS)


CANCEL_SCHEMA = {
    "type": "object",
    "properties": {
        "order_id": {"type": "string", "description": "Order to cancel, e.g. A17"},
        "reason": {"type": "string", "enum": ["changed_mind", "late", "duplicate"],
                   "description": "Why the customer cancels"},
    },
    "required": ["order_id", "reason"],
    "additionalProperties": False,
}


def _cancel_order(order_id: str, reason: str) -> dict:
    if ORDERS[order_id]["status"] == "delivered":
        raise ValueError(f"{order_id} is already delivered and cannot be cancelled. "
                         "Offer a return instead.")
    ORDERS[order_id]["status"] = "cancelled"
    return {"order_id": order_id, "status": "cancelled", "reason": reason}


# writes=True: this tool changes the world, so the Agent asks `approve` first.
cancel_order = Tool("cancel_order",
                    "Cancel ONE order that has not been delivered. Changes data: "
                    "confirm the order id with the customer first.",
                    CANCEL_SCHEMA, _cancel_order, writes=True)


# ------------------------------------------------------------ 5. validation
_PY = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
       "array": list, "object": dict}


def validate(args: dict, schema: dict) -> list[str]:
    """Check a model's arguments against the schema BEFORE running the function.
    Returns a list of plain-English problems (empty list = fine). Covers the
    parts of JSON Schema this chapter uses; real projects use `jsonschema` or
    pydantic for the full standard."""
    problems = []
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            problems.append(f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            if schema.get("additionalProperties") is False:
                problems.append(f"unknown argument '{name}'; allowed: {sorted(props)}")
            continue
        want = props[name].get("type")
        ok = isinstance(value, _PY.get(want, object))
        if want in ("integer", "number") and isinstance(value, bool):
            ok = False                                   # True is an int in Python; not here
        if not ok:
            problems.append(f"'{name}' must be {want}, got {type(value).__name__} {value!r}")
        elif "enum" in props[name] and value not in props[name]["enum"]:
            problems.append(f"'{name}' must be one of {props[name]['enum']}, got {value!r}")
    return problems


def safe_call(t: Tool, args: dict) -> str:
    """validate -> run -> always return a string the model can read."""
    problems = validate(args, t.parameters)
    if problems:
        return json.dumps({"error": "invalid_arguments", "problems": problems,
                           "hint": "fix the arguments and call the tool again"})
    try:
        return json.dumps(t(**args))
    except Exception as e:
        return json.dumps({"error": type(e).__name__, "message": str(e)})


# ------------------------------------------------------------ 8. bad vs good design
@tool
def dump_orders() -> list:
    """Get orders."""
    return [{"order_id": k, **v} for k, v in ORDERS.items()]


def size(obj) -> int:
    """Characters of JSON that land in the context window (about 4 per token)."""
    return len(json.dumps(obj))


def main():
    say("1. WITHOUT A TOOL THE MODEL CAN ONLY TALK")
    no_tools = Agent("desk", "You are the order desk.", [],
                     llm=ScriptedLLM(["I think A17 probably shipped already."]))
    print("Q: Where is order A17?")
    print("A:", no_tools.run("Where is order A17?").output, "  <- a guess. The data says: packed.")

    say("2. A TOOL SCHEMA WRITTEN BY HAND")
    show("What the model is shown for this tool:", get_order_by_hand.spec())

    say("3. THE SAME FROM @tool (type hints + docstring)")
    show("get_order.spec():", get_order.spec())
    print("The decorator knows names, types and which arguments are required.")
    print("It cannot invent per-argument descriptions, enums or additionalProperties:")
    print("for those, write the schema by hand as in section 2.")

    say("4. ONE CALL/RESULT CYCLE, STEP BY STEP")
    tools = {t.name: t for t in (get_order, list_order_ids)}
    messages = [{"role": "system", "content": "You are the order desk. Never guess."},
                {"role": "user", "content": "Where is order A17?"}]
    llm = ScriptedLLM([{"tool": "get_order", "args": {"order_id": "A17"}},
                       "Order A17 (desk lamp) is packed and ships on Friday."])
    print("step 1  your code sends messages + tool specs:", [t.spec()["name"] for t in tools.values()])
    reply = llm.chat(messages, tools=[t.spec() for t in tools.values()])
    call = reply.tool_calls[0]
    print("step 2  the model answers with a CALL, not text:", json.dumps(call))
    print("step 3  your code validates:", validate(call["arguments"], tools[call["name"]].parameters) or "ok")
    result = safe_call(tools[call["name"]], call["arguments"])
    print("step 4  your code runs the function:", result)
    messages += [{"role": "assistant", "content": json.dumps({"tool_call": call})},
                 {"role": "tool", "content": result}]
    print("step 5  result appended as a tool message; list now has", len(messages), "messages")
    print("step 6  model called again ->", llm.chat(messages, tools=[t.spec() for t in tools.values()]).text)

    say("5. VALIDATE ARGUMENTS BEFORE RUNNING")
    for args in ({"order_id": "A17", "reason": "late"}, {"order_id": 17}, {"order_id": "A17", "reason": "bored"},
                 {"order_id": "A17", "reason": "late", "refund": True}):
        print(f"  {json.dumps(args):<52} -> {validate(args, CANCEL_SCHEMA) or 'ok'}")

    say("6. AN ERROR THE MODEL CAN RECOVER FROM")
    def after_error(msgs):                 # reads the error text, then follows its advice
        return {"tool": "list_order_ids"} if "list_order_ids" in msgs[-1]["content"] else "I could not find it."
    agent = Agent("desk", "You are the order desk. Never guess.", [get_order, list_order_ids],
                  llm=ScriptedLLM([{"tool": "get_order", "args": {"order_id": "17"}},   # wrong id format
                                   after_error,
                                   {"tool": "get_order", "args": {"order_id": "A17"}},
                                   "Order A17 is packed and ships on Friday."]))
    r = agent.run("Where is my order 17?")
    print(r.trace())

    say("7. READ TOOLS vs WRITE TOOLS")
    asked = []
    def approve(t, args):                  # a person would click yes/no here
        asked.append((t.name, args))
        return False
    agent = Agent("desk", "You are the order desk.", [get_order, cancel_order], approve=approve,
                  llm=ScriptedLLM([{"tool": "get_order", "args": {"order_id": "C03"}},
                                   {"tool": "cancel_order", "args": {"order_id": "C03", "reason": "changed_mind"}},
                                   "I could not cancel C03: not approved."]))
    r = agent.run("Cancel order C03, I changed my mind.")
    print(r.trace())
    print(f"approval asked for: {asked}   (get_order ran without asking: it only reads)")
    print(f"stopped={r.stopped!r}; C03 is still {ORDERS['C03']['status']!r}")
    print("delivered order:", safe_call(cancel_order, {"order_id": "B42", "reason": "late"}))

    say("8. BAD TOOL vs GOOD TOOL")
    bad, good = dump_orders(), get_order(order_id="A17")
    print(f"  dump_orders()  description={dump_orders.description!r:<14} returns {size(bad):>3} chars "
          f"({len(ORDERS)} orders, all fields)")
    print(f"  get_order(A17) description has {len(get_order.description.split())} words"
          f"{'':<6} returns {size(good):>3} chars (1 order, 4 fields)")
    print(f"  With 10,000 orders the first design returns about {size(bad) // len(ORDERS) * 10_000:,} characters per call.")
    leaked = sorted(set(bad[0]) - set(good))
    print(f"  Fields the customer-facing model never needed: {leaked}")


if __name__ == "__main__":
    main()
