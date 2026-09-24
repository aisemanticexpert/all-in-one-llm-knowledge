# file: ch03_generation/temperature_demo.py
import openai

from llm import client, CHEAP_MODEL

prompt = "Invent a name for a coffee shop run by robots. Reply with the name only."

for temperature in (0.2, 1.2):
    names = []
    for _ in range(3):
        try:
            resp = client.chat.completions.create(
                model=CHEAP_MODEL,
                messages=[{"role": "user", "content": prompt}],
                reasoning_effort="none",   # no thinking: temperature allowed
                temperature=temperature,
                max_completion_tokens=20,
            )
            names.append((resp.choices[0].message.content or "").strip())
        except openai.BadRequestError as err:  # some models reject temperature
            names.append(f"(not supported: {err.message[:40]})")
    print(f"temperature={temperature}: {names}")
