# file: ch05_tools/agent.py
import json

from llm import client, MODEL
from tools import calculator, get_weather  # the functions shown above

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate arithmetic with + - * / and brackets.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
]
REGISTRY = {"get_weather": get_weather, "calculator": calculator}


def execute_tool(name: str, raw_args: str) -> str:
    """Run one tool call safely and always return a string."""
    if name not in REGISTRY:
        return f"error: unknown tool {name}"
    try:
        args = json.loads(raw_args)  # arguments arrive as a JSON *string*
        return REGISTRY[name](**args)
    except (json.JSONDecodeError, TypeError) as err:
        return f"error: bad arguments for {name}: {err}"


def run_agent(question: str, max_steps: int = 5) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use tools "
         "for weather and for any arithmetic. Never guess numbers."},
        {"role": "user", "content": question},
    ]
    for step in range(1, max_steps + 1):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:          # no tool requested: this is the answer
            return msg.content or ""
        messages.append(msg)            # 1) keep the assistant's request
        for tc in msg.tool_calls:       # 2) answer every tool call
            result = execute_tool(tc.function.name, tc.function.arguments)
            print(f"[step {step}] {tc.function.name}"
                  f"({tc.function.arguments}) -> {result}")
            messages.append(
                {"role": "tool", "tool_call_id": tc.id, "content": result}
            )
    return "Sorry, I could not finish within the step limit."


if __name__ == "__main__":
    q = "What's the temperature gap between Pune and London, in Fahrenheit?"
    print(run_agent(q))
