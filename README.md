# ALL in One LLM Knowledge — Companion Code

Official source code for the book **ALL in One LLM Knowledge: How Large Language Models Work — and How to Build 11 Production-Grade AI Agents** by **Rajesh Kumar Gupta**.

Every program printed in the book is here, chapter by chapter, ready to run, so you can spend your time learning instead of typing.

- **Language:** Python 3.11+
- **Libraries:** the official OpenAI Python SDK, Pydantic, NumPy (plus FastAPI for Chapter 14)
- **Models (as of September 2026):** `gpt-5.4-nano`, `gpt-5.4-mini`, `gpt-6-sol`, `text-embedding-3-small`. You can change them all in one place, in `llm.py` or `.env`.

## Contents

| Ch. | Topic | Folder |
|---|---|---|
| 1 | [What Is a Large Language Model?](ch01_basics/) | `ch01_basics/` |
| 2 | [Tokens, Embeddings and the Transformer](ch02_transformer/) | `ch02_transformer/` |
| 3 | [How LLMs Are Trained and How They Generate Text](ch03_generation/) | `ch03_generation/` |
| 4 | [Talking to an LLM: The OpenAI API and Prompt Engineering](ch04_api/) | `ch04_api/` |
| 5 | [Tool Calling: From Chatbot to Agent](ch05_tools/) | `ch05_tools/` |
| 6 | [Embeddings, Vector Search and RAG Fundamentals](ch06_rag/) | `ch06_rag/` |
| 7 | [Project 1: Structured Output Agent](ch07_structured/) | `ch07_structured/` |
| 8 | [Project 2: RAG Agent with Citation Grounding](ch08_rag_citations/) | `ch08_rag_citations/` |
| 9 | [Project 3: ReAct Planning Agent](ch09_react/) | `ch09_react/` |
| 10 | [Project 4: Multi-Tool Orchestration Agent](ch10_orchestration/) | `ch10_orchestration/` |
| 11 | [Project 5: Memory-Enabled Conversational Agent](ch11_memory/) | `ch11_memory/` |
| 12 | [Project 6: Human-in-the-Loop Approval Agent](ch12_hitl/) | `ch12_hitl/` |
| 13 | [Project 7: Cost-Aware Agent Router](ch13_router/) | `ch13_router/` |
| 14 | [Project 8: Event-Triggered Automation Agent](ch14_events/) | `ch14_events/` |
| 15 | [Project 9: Multi-Agent Debate System](ch15_debate/) | `ch15_debate/` |
| 16 | [Project 10: Self-Reflection Agent with Auto-Eval](ch16_reflection/) | `ch16_reflection/` |
| 17 | [Project 11: Production Agent with Observability](ch17_production/) | `ch17_production/` |

Also in the repository root:

| File | Purpose |
|---|---|
| `llm.py` | Shared helper from Chapter 4: API client, model tiers, `chat()` and `embed()` |
| `smoke_test.py` | Checks your setup (Appendix A) |
| `.env.example` | Template for your `.env` file |
| `dev/mock_openai_server.py` | Free offline mock of the OpenAI API, so you can run everything without a key |
| `Dockerfile`, `docker-compose.yml` | Run everything in a container |

## 1. Get the code

```bash
git clone https://github.com/aisemanticexpert/all-in-one-llm-knowledge.git
cd all-in-one-llm-knowledge
```

No Git? On the GitHub page click **Code → Download ZIP** and unzip it.

## 2. Create your `.env` file

The programs read your OpenAI API key from a file named `.env` in the repository root.

1. Create a key at <https://platform.openai.com/api-keys>. Also set a monthly budget limit under Billing, which is a good habit.
2. Copy the template and add your key:

```bash
cp .env.example .env          # Windows (PowerShell): Copy-Item .env.example .env
```

3. Open `.env` in any editor and replace `sk-your-key-here` with your key:

```text
OPENAI_API_KEY=sk-proj-...
```

`.env` is listed in `.gitignore`, so Git will never commit it. Never paste your key into a `.py` file.

## 3a. Run on your desktop (Windows, macOS, Linux)

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .                    # makes `from llm import ...` work in every chapter folder
python smoke_test.py                # should print a greeting and "Embedding length: 1536"
```

Then run any chapter from its folder:

```bash
cd ch07_structured
python claims_agent.py
```

Each chapter folder has its own `README.md` with the exact commands. The `pip install -e .` step installs the shared `llm.py` helper, so you can run programs from any folder. If you skip it, use `PYTHONPATH=..` as the book describes.

## 3b. Run with Docker

You only need [Docker Desktop](https://www.docker.com/products/docker-desktop/). No local Python is required.

```bash
docker compose build                                         # once
docker compose run --rm book python smoke_test.py            # check the setup
docker compose run --rm book python ch07_structured/claims_agent.py
docker compose run --rm book python ch11_memory/memory_agent.py   # interactive
```

The repository folder is mounted into the container, so code you edit on your machine runs immediately and files the programs create (databases, logs) appear in your folder.

**Chapter 14 (webhooks)** runs a server and a sender:

```bash
docker compose up events                                           # terminal 1: server on http://localhost:8000
docker compose run --rm book python ch14_events/send_events.py     # terminal 2
```

## 4. Run without an API key (offline mock)

Want to see the control flow before paying for tokens? Start the mock server. It imitates the OpenAI API: valid structured outputs, tool calls, streaming and embeddings, but with made-up content.

```bash
# terminal 1
python dev/mock_openai_server.py

# terminal 2 (macOS/Linux)
export OPENAI_API_KEY=sk-test OPENAI_BASE_URL=http://127.0.0.1:8765/v1
cd ch09_react && python react_agent.py
```

On Windows PowerShell, use `$env:OPENAI_API_KEY="sk-test"; $env:OPENAI_BASE_URL="http://127.0.0.1:8765/v1"`.

With Docker: `docker compose up -d mock`, then
`docker compose run --rm -e OPENAI_API_KEY=sk-test -e OPENAI_BASE_URL=http://mock:8765/v1 book python ch09_react/react_agent.py`.

The mock is for learning the mechanics only. Answers, scores and costs will not be meaningful.

Chapters 1, 2, 3 (`sampling.py`), 5 (`tools.py`) and 6 (`chunking.py`) also have programs that need no API at all.

## 5. Use another provider (optional)

Because the code uses the Chat Completions API, it also runs against OpenAI-compatible servers. For example, with [Ollama](https://ollama.com) installed locally, add these lines to `.env`:

```text
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=ollama
OPENAI_CHEAP_MODEL=llama3.2
OPENAI_MODEL=llama3.2
OPENAI_STRONG_MODEL=llama3.2
```

Local models are free but less capable, so structured outputs and tool calls fail more often. That is a good way to watch the retry logic in Chapter 7 at work.

## Troubleshooting

| Problem | Fix |
|---|---|
| `AuthenticationError` / 401 | Check `.env` is in the repository root and the key has no quotes or spaces |
| `ModuleNotFoundError: llm` | Run `pip install -e .` from the repository root, or use `PYTHONPATH=..` |
| `ModuleNotFoundError: openai` | Activate the virtual environment and run `pip install -r requirements.txt` |
| `RateLimitError` / 429 | Wait a minute, and check billing and usage limits |
| `BadRequestError` mentioning `temperature` | Reasoning models reject it; see Chapter 3 |
| `NotFoundError` for a model | The model name changed; set `OPENAI_MODEL` etc. in `.env` |
| Docker: `env file .env not found` | Create `.env` first (step 2) |

More help is in Appendix A of the book.

## Costs

Running every example in the book once typically costs well under a few US dollars with the default models. Always keep a budget limit in your OpenAI dashboard.

## Licence

The code in this repository is released under the [MIT License](LICENSE). The book's text and illustrations are © 2026 Rajesh Kumar Gupta, all rights reserved. Model names and prices are accurate as of September 2026. Always check your provider's current documentation.

Found a bug or have a question? Please open an issue.
