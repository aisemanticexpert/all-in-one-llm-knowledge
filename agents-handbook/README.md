# How Modern Agents Are Built: the code

Code for the handwritten handbook "How Modern Agents Are Built" (56 chapters, 128 pages).
One file per chapter, three libraries (prompts, agents, skills) and a complete
multi-agent portfolio construction application.

Everything runs offline. A scripted model replays replies, so each example prints
the same thing on any machine and needs no API key. The loops, tools, graphs,
validators, graders and maths are real; the "model" is a stand-in, and each
file's docstring says where.

## Run it

```
pip install -r requirements.txt
python -m chapters.ch05_agent_loop
python -m portfolio_app.app "I am 35, medium risk, no energy stocks, max 10% per stock"
pytest -q            # 74 tests, about 90 seconds
```

Set `FAST=1` for shorter runs. To use a real model, set `LLM_PROVIDER` and
`LLM_MODEL` (see `common/llm.py`); keys are read from environment variables only.

## Layout

| Folder | What is in it |
|---|---|
| `common/` | the small agent runtime (`agent.py`), the synthetic market (`market.py`), portfolio maths (`portfolio.py`), the chart scanner rules (`scanner.py`) |
| `chapters/` | one runnable file per chapter |
| `library/prompts/` | versioned system prompts with tests, labels and an index (Chapter 9) |
| `library/agents/` | twelve agent definition files and a registry (Chapter 29) |
| `library/skills/` | nine Agent Skills with scripts and eval cases (Chapters 31 to 33) |
| `portfolio_app/` | intake, scanner, research, optimiser, risk, compliance, reviewer, reporter and a coordinator, with an audit log and a human approval gate (Chapters 49 and 50) |
| `tests/` | runs every chapter, plus 20 tests for the application |

## Chapters

| Ch | Topic | File |
|---|---|---|
| 1 | What an agent is | `chapters/ch01_what_is_an_agent.py` |
| 2 | Messages: system, user, assistant, tool | `chapters/ch02_messages.py` |
| 3 | Tools | `chapters/ch03_tools.py` |
| 4 | Tasks | `chapters/ch04_tasks.py` |
| 5 | The agent loop from scratch | `chapters/ch05_agent_loop.py` |
| 6 | Memory and state | `chapters/ch06_memory.py` |
| 7 | System prompt design | `chapters/ch07_system_prompts.py` |
| 8 | Context engineering | `chapters/ch08_context_engineering.py` |
| 9 | The prompt library | `chapters/ch09_prompt_library.py` |
| 10 | LangChain basics | `chapters/ch10_langchain_basics.py` |
| 11 | create_agent and middleware | `chapters/ch11_create_agent.py` |
| 12 | Structured output and runtime context | `chapters/ch12_structured_output.py` |
| 13 | LangGraph: state, nodes, edges | `chapters/ch13_langgraph_basics.py` |
| 14 | Persistence, human review, streaming | `chapters/ch14_langgraph_persistence_hitl.py` |
| 15 | Send, subgraphs, functional API | `chapters/ch15_langgraph_advanced.py` |
| 16 | Multi-agent in LangGraph | `chapters/ch16_langgraph_multi_agent.py` |
| 17 | Deep agents | `chapters/ch17_deep_agents.py` |
| 18 | Tracing and debugging | `chapters/ch18_tracing.py` |
| 19 | OpenAI Agents SDK | `chapters/ch19_openai_agents_sdk.py` |
| 20 | Claude Agent SDK | `chapters/ch20_claude_agent_sdk.py` |
| 21 | CrewAI | `chapters/ch21_crewai.py` |
| 22 | Microsoft Agent Framework, Google ADK, AWS Strands | `chapters/ch22_other_sdks.py` |
| 23 | Protocols and one agent built five ways | `chapters/ch23_same_agent_five_ways.py` |
| 24 | Multi-agent patterns | `chapters/ch24_patterns.py` |
| 25 | The coordinator agent | `chapters/ch25_coordinator.py` |
| 26 | Workers and specialists | `chapters/ch26_workers_specialists.py` |
| 27 | Coworkers | `chapters/ch27_coworkers.py` |
| 28 | Handoffs, contracts, shared state | `chapters/ch28_handoffs_contracts.py` |
| 29 | The agent library | `chapters/ch29_agent_library.py` |
| 30 | What a skill is (a loader) | `chapters/ch30_skill_loader.py` |
| 31 | Writing a skill | `chapters/ch31_write_a_skill.py` |
| 32 | Testing skills | `chapters/ch32_skill_evals.py` |
| 33 | The skill library | `chapters/ch33_skill_library.py` |
| 34 | Training levers | `chapters/ch34_training_levers.py` |
| 35 | Stage 1: imitation | `chapters/ch35_imitation.py` |
| 36 | Stage 2: guided practice | `chapters/ch36_curriculum.py` |
| 37 | Stage 3: reflection and a playbook | `chapters/ch37_reflection_playbook.py` |
| 38 | Prompt optimisation: DSPy and GEPA | `chapters/ch38_prompt_optimisation.py` |
| 39 | The mentor writes skills | `chapters/ch39_mentor_writes_skills.py` |
| 40 | Graduation: eval gates, registry, rollback | `chapters/ch40_graduation.py` |
| 41 | Trajectories into a small model | `chapters/ch41_trajectory_distillation.py` |
| 42 | Meta-agents | `chapters/ch42_meta_agent.py` |
| 43 | The Academy: mentor, student, examiner | `chapters/ch43_academy.py` |
| 44 | Finance guardrails | `chapters/ch44_finance_guardrails.py` |
| 45 | Finance tools and data | `chapters/ch45_finance_tools.py` |
| 46 | The scanner agent | `chapters/ch46_scanner_agent.py` |
| 47 | Portfolio theory I | `chapters/ch47_portfolio_theory.py` |
| 48 | Risk parity, HRP, Black-Litterman | `chapters/ch48_risk_based_methods.py` |
| 50 | Portfolio app demo: two investors | `chapters/ch50_portfolio_app_demo.py` |
| 51 | Backtest and rebalancing | `chapters/ch51_backtest_rebalance.py` |
| 52 | Automation: schedule, approve, audit, kill switch | `chapters/ch52_automation.py` |
| 53 | Evaluating agents | `chapters/ch53_agent_evals.py` |
| 54 | Security | `chapters/ch54_security.py` |

Chapter 49 is the design of `portfolio_app/`. Chapters 55 and 56 (interview
questions, cheat sheet) have no code.

## What did not run against the real thing

- No real model or provider API was called anywhere.
- Microsoft Agent Framework, Google ADK, AWS Strands and AgentCore appear as
  sketches checked by import only (Chapter 22).
- LangSmith upload, Postgres checkpointers and live market data were not run.
- `dspy` 2.6 needs a one-line patch to import beside a recent `litellm`;
  `ch38` applies it in-process and explains it.

## Finance examples

Tickers and prices are made up (`common/market.py`). A scan is a list of charts
that matched a rule, not a list of stocks to buy. Nothing here places an order:
the application stops at a paper order list waiting for a human. Backtest
numbers on synthetic data say nothing about real markets. Education, not
investment advice.
