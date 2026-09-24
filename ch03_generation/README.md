# Chapter 3: How LLMs Are Trained and How They Generate Text

Companion code for Chapter 3 of *ALL in One LLM Knowledge*.

| File | What it does | Needs API key? |
|---|---|---|
| `sampling.py` | Softmax, temperature, top-k and top-p sampling in NumPy. | No |
| `temperature_demo.py` | The same prompt at two temperatures on a real model. | Yes |

## Run it

Complete the one-time setup in the [main README](../README.md) first. Then, from the repository root:

```bash
cd ch03_generation
python sampling.py
python temperature_demo.py
```

With Docker, from the repository root:

```bash
docker compose run --rm book python ch03_generation/sampling.py
docker compose run --rm book python ch03_generation/temperature_demo.py
```

No API key yet? Every program also runs against the free offline mock server - see *Run without an API key* in the main README. The answers are fake, but you can watch the whole control flow.
