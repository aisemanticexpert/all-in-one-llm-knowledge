# Agents now ship as harnesses, files and gates

A modern agent in December 2026 is a frozen model running a tool-calling loop inside a harness, and almost everything a team builds, shares or "trains" lives outside the weights as text and files: system prompts, tool schemas, skills, memory notes, subagent definitions and eval sets. Every major framework has converged on that shape. LangChain 1.7 exposes one factory, `create_agent`, which compiles to a LangGraph 1.3 graph and is customised through middleware; the OpenAI Agents SDK, Claude Agent SDK, Microsoft Agent Framework, Google ADK and AWS Strands with AgentCore offer the same nouns (agent, tool, handoff, session, guardrail, trace) under different names, and all of them speak MCP. Multi-agent work has settled on a coordinator that calls workers as tools and gets back short summaries, with peer handoffs kept for conversations that must change owner. Agent Skills, a folder with a `SKILL.md`, became a cross-vendor standard with 70+ integrating platforms and moved to the Linux Foundation in October 2026, which makes a prompt, agent and skill library a matter of git, versions, labels and evals. Agents teach other agents mostly by writing better instructions, demonstrations, playbooks and skills, graded against held-out evals before promotion; weight updates through distillation or RL are the last and most expensive step. In financial services the working pattern is "agent proposes, human approves, system executes", regulators have named agent risks without yet writing agent-specific rules, and independent tests find that LLM trading agents earn beta, not alpha. A portfolio construction application should therefore keep all arithmetic in deterministic Python, let agents collect the investment policy, propose views and explain results, and put a coded risk check and a human approval gate in front of anything that looks like an order.

## An agent is six parts, and only the loop runs

Anthropic's working definition still holds: a workflow sends LLM calls down code paths fixed in advance, while an agent lets the model direct its own process and tool use, checking its progress against tool results at each step ([Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents)). The six parts in the question map onto that definition directly, and it helps to be exact about what each one is before picking a framework.

**The model** is the policy. It reads the context window and emits either text or a structured tool request. It never executes anything: with the Anthropic API the response carries a `tool_use` block, the host runs the tool, and the result returns in a `tool_result` block on the next request ([Claude docs, How tool use works](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works)).

**System and user messages** carry different authority. The system (or developer) message is the operator's standing instruction: role, rules, output format. User messages are the turns of the person being served. OpenAI's Model Spec states the ordering outright, saying a developer message wins when it conflicts with a user message ([OpenAI Model Spec](https://openai.com/spec)). Anthropic's advice on writing the system prompt is to aim for the "right altitude", between brittle if-else rules and vague guidance, and to start minimal on the best model, adding instructions only in response to observed failures ([Anthropic, Effective context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)). Two practical consequences follow. Skill descriptions are injected into the system prompt, which is why they are written in the third person ([Claude skill best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices.md)). And anything that arrives through a tool, a file or a retrieved document is data, with no authority to instruct; that last rule is this report's design position, not a quotation, and the notes could not confirm the exact Anthropic and Google role mechanics from primary pages.

**Tools** are functions with a name, a description and a JSON Schema for arguments. Tool descriptions are prompts and deserve the same care: describe each tool as you would to a new hire, use unambiguous parameter names, return readable fields instead of opaque IDs, and avoid wrapping every API endpoint when one higher-level tool such as `schedule_event` does the job ([Anthropic, Writing effective tools for agents](https://www.anthropic.com/research/writing-tools-for-agents)). If a human engineer cannot say which of two tools applies, the agent cannot either ([Anthropic, Effective context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)).

**Tasks** are the part with the least consistent meaning, and a handbook should say so. The table below is assembled from each vendor's documentation.

| Where | What "task" means |
|---|---|
| CrewAI | A design-time assignment with required `description` and `expected_output`, given to an agent ([CrewAI Tasks](https://docs.crewai.com/en/concepts/tasks.md)) |
| A2A v1.0 | A runtime work object with an ID, context ID, state, history and artifacts, moving through states such as SUBMITTED, WORKING, INPUT_REQUIRED and COMPLETED ([AAIF A2A guide](https://aaif.io/blog/a2a-v1-0-a-builder-s-guide-part-1-discovery-tasks-and-clients)) |
| MCP 2026-07-28 | An optional extension, `io.modelcontextprotocol/tasks`, for polling long-running requests ([MCP blog](https://blog.modelcontextprotocol.io/posts/2026-07-28/)) |
| Claude Agent SDK | `Task` is the legacy alias of the `Agent` tool that spawns a subagent ([Python reference](https://code.claude.com/docs/en/agent-sdk/python.md)) |
| deepagents | `task` is the built-in delegation tool bound to the model ([deepagents on PyPI](https://pypi.org/project/deepagents/)) |
| OpenAI Agents SDK, Strands, smolagents | No Task class; the task is the input string ([OpenAI quickstart](https://openai.github.io/openai-agents-python/quickstart/)) |

**Memory** splits by lifetime. Short-term memory is the state of one thread, persisted by a checkpointer so the conversation can resume; long-term memory is a cross-thread store of documents under a namespace and key, searchable by filter or embedding ([LangGraph memory docs](https://docs.langchain.com/oss/python/langgraph/memory)). The same page gives the three kinds worth teaching: semantic (facts), episodic (past runs, often reused as few-shot examples) and procedural (instructions, meaning the system prompt itself). Anthropic's November 2026 memory article adds a layered view: searchable transcripts, memory notes, maintained representations such as a wiki, and a small injected layer loaded every session ([Anthropic, Components of agent memory](https://anthropic.com/engineering/components-of-agent-memory)).

**The loop** is the only part that executes. Run the model; while the stop reason is `tool_use`, run the tools and continue; exit on any other stop reason ([Claude docs, How tool use works](https://platform.claude.com/docs/en/agents-and-tools/tool-use/how-tool-use-works)). A provider-neutral version fits in twenty lines (illustrative, written for this report from that contract):

```python
def run_agent(llm, tools, system, user_msg, max_steps=8):
    messages = [{"role": "user", "content": user_msg}]
    for _ in range(max_steps):                          # hard cap
        resp = llm(system=system, messages=messages, tools=tools.schemas())
        messages.append({"role": "assistant", "content": resp["content"]})
        if resp["stop_reason"] != "tool_use":           # natural stop
            return resp["content"]
        results = []
        for block in resp["content"]:
            if block["type"] == "tool_use":
                try:
                    out = tools.call(block["name"], **block["input"])
                    results.append({"type": "tool_result", "tool_use_id": block["id"], "content": str(out)})
                except Exception as e:                  # return the error so the model can correct itself
                    results.append({"type": "tool_result", "tool_use_id": block["id"],
                                    "content": f"ERROR: {e}", "is_error": True})
        messages.append({"role": "user", "content": results})
    return "Stopped: step budget exhausted"
```

What changed between 2024 and 2026 is the discipline around that loop, which Anthropic calls context engineering: curating everything the model sees at every step, on the premise that recall degrades as the window fills ([Anthropic, Effective context engineering](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)). The same article names the three techniques for long runs. Compaction summarises the history near the limit and restarts from the summary. Structured note-taking has the agent write a to-do list or notes file outside the window and re-read it. Sub-agents explore in their own windows and return a condensed summary of roughly 1,000 to 2,000 tokens. Every harness described below is a packaging of those three ideas plus a filesystem and a permission system.

## LangChain 1.7 and LangGraph 1.3 put every agent on one graph runtime

The versions matter because 2025-era tutorials no longer run unchanged. The research team installed the current packages into a clean Python 3.13 environment on 23 December 2026 and executed the examples in this section offline against a scripted fake model; signatures below come from that install.

| Package | Version on 23 Dec 2026 |
|---|---|
| langchain | 1.7.1 |
| langchain-core | 1.9.6 |
| langgraph | 1.3.6 |
| deepagents | 0.7.56 |
| langgraph-supervisor | 0.0.31 |
| langgraph-swarm | 0.1.0 |
| langsmith | 0.18.2 |

Sources: [langchain](https://pypi.org/project/langchain/), [langgraph](https://pypi.org/project/langgraph/), [deepagents](https://pypi.org/project/deepagents/) on PyPI. Both `langchain` 1.5.0 (11 November 2026) and `langgraph` 1.3.0 (8 December 2026) require **Python 3.11 or newer** ([LangChain changelog](https://docs.langchain.com/oss/python/releases/changelog.md)).

### One factory, `create_agent`, and middleware for everything else

`langchain.agents` exports exactly two names, `AgentState` and `create_agent`. The factory returns a compiled LangGraph graph with two nodes, `model` and `tools`, and `langgraph.prebuilt.create_react_agent` still imports but carries a deprecation message pointing to it ([langchain on PyPI](https://pypi.org/project/langchain/); [langgraph on PyPI](https://pypi.org/project/langgraph/)). The pieces map one-to-one onto the six parts above:

```python
from dataclasses import dataclass
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware, SummarizationMiddleware, PIIMiddleware,
    ModelCallLimitMiddleware, dynamic_prompt, ModelRequest)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

@dataclass
class Ctx:                                   # typed per-request context, hidden from the model
    user_id: str

@tool
def get_holdings(runtime: ToolRuntime[Ctx]) -> str:
    """Return the current user's holdings as CSV."""
    return load_holdings(runtime.context.user_id)

@tool
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return f"sent to {to}"

@dynamic_prompt
def per_user_prompt(request: ModelRequest) -> str:        # system message, built per request
    return f"You are a portfolio assistant for user {request.runtime.context.user_id}."

agent = create_agent(
    init_chat_model("anthropic:claude-sonnet-4-5"),       # model: "provider:model" string
    tools=[get_holdings, send_email],                     # tools
    middleware=[
        per_user_prompt,
        PIIMiddleware("email", strategy="redact"),
        ModelCallLimitMiddleware(run_limit=10),           # loop cap
        SummarizationMiddleware(model="openai:gpt-4o-mini", trigger=("messages", 50), keep=("messages", 10)),
        HumanInTheLoopMiddleware(interrupt_on={"send_email": {"allowed_decisions": ["approve", "edit", "reject"]}}),
    ],
    context_schema=Ctx,
    checkpointer=InMemorySaver(),                         # short-term memory; required for interrupts
)
cfg = {"configurable": {"thread_id": "t1"}}
r = agent.invoke({"messages": [{"role": "user", "content": "Email Ann my holdings"}]}, cfg, context=Ctx("u42"))
# r["__interrupt__"][0].value["action_requests"] describes the pending send_email call
r = agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), cfg, context=Ctx("u42"))
```

Each element of that block was verified separately in the notes; the combined block is this report's assembly and the model identifiers only prove the constructor works, not that those IDs are still served. A few details are worth knowing because they are where code breaks. A parameter annotated `ToolRuntime` never appears in the tool's schema and gives the tool access to `state`, `context`, `store`, `stream_writer` and its own `tool_call_id`; it replaces the older `InjectedState` family, which is still exported. The `system_prompt` argument accepts a string or a `SystemMessage`, and user turns go in `{"messages": [...]}` as dicts or `HumanMessage` objects. Structured output is `response_format=` with a schema, `ToolStrategy(...)` or `ProviderStrategy(...)`, and the parsed object comes back under `result["structured_response"]`. The observed hook order for one tool-using turn was `before_model`, `wrap_model_call`, `after_model`, `wrap_tool_call`, then the same three model hooks again ([langchain on PyPI](https://pypi.org/project/langchain/)).

Middleware is where guardrails, memory management and human review now live. The 1.7.1 package ships, among others, `HumanInTheLoopMiddleware`, `SummarizationMiddleware`, `PIIMiddleware`, `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware`, `ModelFallbackMiddleware`, `ModelRetryMiddleware`, `ToolRetryMiddleware`, `TodoListMiddleware`, `ContextEditingMiddleware`, `LLMToolSelectorMiddleware` and a beta `ToolSearchMiddleware` ([langchain on PyPI](https://pypi.org/project/langchain/)). In the human-review flow a rejected call returns to the model as a tool message carrying the reviewer's reason, so the agent can change course instead of failing. The exact payload for an "edit" decision was not run and should be taken from the docs page.

### LangGraph supplies state, durability and control flow

Because `create_agent` returns a `CompiledStateGraph`, the graph API underneath applies to every agent. A `StateGraph` is a typed state plus nodes and edges; reducers decide how node outputs merge. A key annotated with `operator.add` accumulates, one annotated with `add_messages` appends messages by ID, and an un-annotated key is overwritten ([langgraph on PyPI](https://pypi.org/project/langgraph/)).

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, Send, interrupt
from langgraph.checkpoint.sqlite import SqliteSaver

class J(TypedDict):
    subjects: list[str]
    drafts: Annotated[list[str], operator.add]      # fan-in by concatenation
    approved: bool

def fan_out(state: J):                              # one worker per subject, in parallel
    return [Send("draft", {"subject": s}) for s in state["subjects"]]

def draft(state: dict):
    return {"drafts": [f"note on {state['subject']}"]}

def review(state: J):
    return {"approved": interrupt({"drafts": state["drafts"]})}   # pauses; returns the resume value

g = StateGraph(J)
g.add_node("draft", draft); g.add_node("review", review)
g.add_conditional_edges(START, fan_out, ["draft"])
g.add_edge("draft", "review"); g.add_edge("review", END)
```

The features an application needs in production are all present in 1.3.6. Checkpointers come in memory, SQLite and Postgres variants in separate packages, with async twins. `interrupt(value)` pauses a node and `Command(resume=...)` resumes it. `Send` gives map-reduce fan-out. A compiled graph can be added as a node of another graph. A `Store` (`InMemoryStore`, `PostgresStore`) holds long-term memory by namespace and key, reached inside a node through a `Runtime` object that also carries typed context. The functional API, `@entrypoint` and `@task`, covers the same ground without drawing a graph ([langgraph on PyPI](https://pypi.org/project/langgraph/)). Three behaviours deserve a warning in any handbook. A resumed node re-executes from its top, so side effects belong after the `interrupt()` call or in a separate node. The default `RetryPolicy` does not retry `ValueError` or most built-in exceptions, only connection errors and 5xx responses. And `invoke(..., version="v2")`, available since LangGraph 1.1.0, returns a `GraphOutput` with `.value` and `.interrupts` in place of the `__interrupt__` key ([LangChain changelog](https://docs.langchain.com/oss/python/releases/changelog.md)). The Postgres classes were import-checked only, and the three `durability` modes (`sync`, `async`, `exit`) were confirmed as accepted values but not behaviour-tested.

### Deep Agents is the batteries-included harness

`deepagents.create_deep_agent` adds what the Claude Code style of agent has by default: a filesystem, a delegation tool, skills and memory files. A default 0.7.56 deep agent binds eight tools to the model, `ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep` and `task`; the planning tool `write_todos` is no longer included unless you add `TodoListMiddleware`, a change made in 0.7.0 that cut default input tokens by 65% according to the changelog ([deepagents on PyPI](https://pypi.org/project/deepagents/); [LangChain changelog](https://docs.langchain.com/oss/python/releases/changelog.md)).

```python
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

deep = create_deep_agent(
    model="anthropic:claude-sonnet-4-6",
    system_prompt="You are a research lead.",
    subagents=[{"name": "critic", "description": "Reviews drafts for errors",
                "system_prompt": "You critique drafts and list concrete defects."}],
    skills=["/skills/"],                       # folders containing SKILL.md
    memory=["./AGENTS.md"],                    # loaded at startup
    backend=FilesystemBackend(root_dir="/abs/path/to/workspace", virtual_mode=True),
    interrupt_on={"write_file": True},
)
```

Subagents are plain dictionaries with `name`, `description` and optional `system_prompt`, `tools`, `model`, `skills` and `mode`. An isolated subagent sees only the task description and does not inherit the parent's system prompt; a general-purpose subagent is added automatically ([Deep Agents subagents docs](https://docs.langchain.com/oss/python/deepagents/subagents.md)). Files live in graph state by default (`StateBackend`), on disk with `FilesystemBackend`, or across threads with `StoreBackend`; `CompositeBackend` routes path prefixes such as `/memories/` to different backends ([Deep Agents customization docs](https://docs.langchain.com/oss/python/deepagents/customization.md)). The skills loader follows the open `SKILL.md` format, which its own docstring calls Anthropic's agent skills pattern with progressive disclosure ([deepagents on PyPI](https://pypi.org/project/deepagents/)). The test confirmed that the skills middleware nodes were added and the run completed; a fake model cannot show that the skill body reached the prompt.

### Testing, tracing and the 2026 breaks

Offline tests need one workaround: none of the stock fake chat models implement `bind_tools`, so `create_agent(fake, tools=[...])` raises `NotImplementedError` unless you subclass ([langchain-core on PyPI](https://pypi.org/project/langchain-core/)).

```python
from langchain_core.language_models import GenericFakeChatModel
from langchain.messages import AIMessage

class ToolFake(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self

model = ToolFake(messages=iter([
    AIMessage(content="", tool_calls=[{"name": "get_weather", "args": {"city": "NYC"}, "id": "c1", "type": "tool_call"}]),
    AIMessage(content="It is sunny in NYC."),
]))
```

With that subclass the researchers tested agents, middleware, human review, supervisors, swarms and deep agents without a network. Tracing needs no code change: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` ([LangChain observability docs](https://docs.langchain.com/oss/python/langchain/observability.md)). Evaluation is `Client().evaluate(target, data=<dataset>, evaluators=[...])` with evaluators of the form `(inputs, outputs, reference_outputs)` ([LangSmith evaluation quickstart](https://docs.langchain.com/langsmith/evaluation-quickstart.md)).

Four 2026 changes break older material ([LangChain changelog](https://docs.langchain.com/oss/python/releases/changelog.md)). Python 3.10 is no longer supported. MCP support moved into `langchain.mcp` in 1.4.0, where `MCPAdapter` replaces `MultiServerMCPClient` from `langchain-mcp-adapters`; on a plain install that module failed for lack of `fastmcp`, so the required extra is unconfirmed. Streamed tool-call arguments became deltas in `langchain-core` 1.7.0. And deepagents dropped its default to-do tool. Minor releases landed roughly monthly through late 2026, so pin versions.

## Seven platforms share one vocabulary and one protocol stack

The other SDKs differ less in capability than in which defaults they ship. During 2026 nearly all of them added a "harness" layer with filesystem, shell, memory, skills and sandbox on top of their original primitives; that convergence is the research team's synthesis across vendors, not a claim any single source makes.

| Platform (state in Dec 2026) | Agent definition | Tools | Multi-agent | State and memory | Guardrails | Best fit |
|---|---|---|---|---|---|---|
| OpenAI Agents SDK 0.29.0 | `Agent(name, instructions, tools, handoffs)` run by `Runner` | `@tool` (older name `function_tool`), MCP, hosted | `handoffs=[...]`, `Agent.as_tool()` | `session=` | Input, output and tool guardrails with tripwires | Teams already on OpenAI; sandbox agents |
| Claude Agent SDK 0.2.19x | `query()` or `ClaudeSDKClient` with `ClaudeAgentOptions` | Built-in file, shell, web; custom via in-process MCP | `agents={name: AgentDefinition}` subagents | Sessions (`resume`, `fork_session`), memory scopes | Permission modes, `can_use_tool`, hooks | Ready-made coding and file harness with skills |
| CrewAI 1.15.54 | `Agent(role, goal, backstory)` | `tools=[...]` | `Crew` with `Process.sequential` or `hierarchical`; Flows | Flow `self.state`, `@persist` | Task `guardrail` | Role-based teams, quick prototypes |
| Microsoft Agent Framework 1.x | `Agent(client, name, instructions)` | Plain functions, MCP, `agent.as_tool()` | Sequential, concurrent, handoff, group chat, magentic builders | Pluggable memory providers, checkpointing | Middleware, tool approval | Azure and .NET shops; AutoGen and Semantic Kernel migrations |
| Google ADK 2.x | `Agent(name, description, instruction, tools, sub_agents)` | Python functions with docstrings | `SequentialAgent`, `ParallelAgent`, `LoopAgent`, graph workflows | `session.state` via `output_key` | Callbacks, human confirmation | Gemini and Google Cloud; deterministic workflow agents |
| AWS Strands + Bedrock AgentCore | `Agent(tools=[...])`, called like a function | `@tool` | Agents-as-tools, Swarm, Graph, A2A | `SessionManager`; AgentCore Memory | AgentCore Policy (Cedar) on every tool call | AWS; any framework on a managed runtime |

### OpenAI Agents SDK

The SDK reached 0.29.0 on 21 December 2026 and is still pre-1.0 ([PyPI mirror](https://simple-repository.app.cern.ch/project/openai-agents)). Its small set of primitives is unchanged: agents, tools, handoffs, guardrails, sessions and tracing. Two things are new. The current quickstart imports `@tool` from `agents.decorators`, with `function_tool` still accepted ([OpenAI quickstart](https://openai.github.io/openai-agents-python/quickstart/); [Guardrails](https://openai.github.io/openai-agents-python/guardrails/)). And since April 2026 the SDK carries a harness with sandbox agents, configurable memory, Codex-style filesystem tools and standard integrations for MCP, skills and AGENTS.md, with harness and compute separated so credentials stay out of the sandbox ([OpenAI, The next evolution of the Agents SDK](https://openai.com/index/the-next-evolution-of-the-agents-sdk/)).

```python
from agents import Agent, Runner
from agents.decorators import tool

@tool
def history_fun_fact() -> str:
    """Return a short history fact."""
    return "Sharks are older than trees."

history_tutor = Agent(name="History Tutor", handoff_description="History questions",
                      instructions="Answer history questions clearly.", tools=[history_fun_fact])
triage = Agent(name="Triage Agent", instructions="Route each question to the right specialist.",
               handoffs=[history_tutor])
result = await Runner.run(triage, "Who was the first president of the United States?")
print(result.final_output, result.last_agent.name)
```

The design choice that matters is handoff versus agent-as-tool. A handoff is exposed to the model as a `transfer_to_<agent>` tool and moves the conversation to the specialist; `Agent.as_tool()` keeps the caller in charge ([OpenAI Agents SDK, Handoffs](https://openai.github.io/openai-agents-python/handoffs/)). Input guardrails run in parallel with the agent by default, which lowers latency but means tokens are already spent when a tripwire fires; `run_in_parallel=False` makes them blocking ([Guardrails](https://openai.github.io/openai-agents-python/guardrails/)). OpenAI's visual Agent Builder from AgentKit closed on 30 November 2026 with exports to Agents SDK code, according to press and forum reports; the official deprecation page was not read ([Neowin](https://www.neowin.net/news/openai-shuts-down-agent-builder-today-14-months-after-its-agentkit-debut/)).

### Claude Agent SDK

This SDK exposes the Claude Code loop as a library, so the developer restricts and extends a working harness instead of building one. Everything is configured through one `ClaudeAgentOptions` dataclass, and custom tools are async functions served by an in-process MCP server with names of the form `mcp__<server>__<tool>` ([Claude Agent SDK Python reference](https://code.claude.com/docs/en/agent-sdk/python.md)).

```python
from claude_agent_sdk import (query, tool, create_sdk_mcp_server,
                              ClaudeAgentOptions, AgentDefinition, HookMatcher)

@tool("add", "Add two numbers", {"a": float, "b": float})
async def add(args):
    return {"content": [{"type": "text", "text": f"Sum: {args['a'] + args['b']}"}]}

options = ClaudeAgentOptions(
    system_prompt="You are a careful analyst.",
    mcp_servers={"calc": create_sdk_mcp_server(name="calculator", version="1.0.0", tools=[add])},
    allowed_tools=["Read", "Grep", "Glob", "Skill", "mcp__calc__add"],
    agents={"reviewer": AgentDefinition(description="Reviews drafts", prompt="List concrete defects.")},
    skills="all", setting_sources=["project"],
    hooks={"PreToolUse": [HookMatcher(matcher="Bash", hooks=[validate_bash_command])]},
    permission_mode="default", max_turns=20,
)
async for message in query(prompt="Check the totals in report.md", options=options):
    print(message)
```

The block combines fields documented on the reference page and was not executed. Permission modes run from `default` through `acceptEdits`, `plan`, `dontAsk` and `bypassPermissions` to `auto`, where a classifier reviews actions. Hooks fire on events such as `PreToolUse`, `PostToolUse`, `SubagentStop` and `PreCompact`, and they are where deterministic enforcement belongs ([Claude Agent SDK Python reference](https://code.claude.com/docs/en/agent-sdk/python.md)). Multi-agent here means an orchestrator with isolated subagents, not peer handoffs. The latest PyPI version could not be confirmed; the docs gate features on 0.2.194 and later.

### CrewAI

CrewAI is at v1.15.54, released 18 December 2026 ([CrewAI changelog](https://docs.crewai.com/en/changelog)). Its model is a team of role-players: an `Agent` has a role, goal and backstory; a `Task` has a description and an expected output; a `Crew` runs tasks in a sequential or hierarchical process ([CrewAI Tasks](https://docs.crewai.com/en/concepts/tasks.md)). The current quickstart scaffolds a Flow first and defines agents in JSONC config files, where older material shows `agents.yaml` ([CrewAI quickstart](https://docs.crewai.com/en/quickstart.md)). Flows are the event-driven layer for order and state, with `@start`, `@listen`, `@router`, `@persist` and `@human_feedback` decorators, and the docs advise a Flow for branching, loops or approval gates and a Crew for one group of agents on one set of tasks ([CrewAI Flows](https://docs.crewai.com/en/concepts/flows.md)). The classic code form below uses verified class and parameter names and was not executed.

```python
from crewai import Agent, Task, Crew, Process

researcher = Agent(role="Senior Data Researcher", goal="Find the latest developments in {topic}",
                   backstory="A seasoned researcher who digs up reliable facts.")
research = Task(description="Research {topic} and list the 5 most important findings.",
                expected_output="A list of 5 findings, one line each.", agent=researcher)
crew = Crew(agents=[researcher], tasks=[research], process=Process.sequential)
print(crew.kickoff(inputs={"topic": "AI agents"}).raw)
```

### Microsoft Agent Framework

Agent Framework 1.0 shipped on 3 April 2026 for Python and .NET as the stated successor to both Semantic Kernel and AutoGen, with migration guides for each ([Microsoft, Agent Framework 1.0](https://devblogs.microsoft.com/agent-framework/microsoft-agent-framework-version-1-0/)). An agent is `Agent(client=..., name=..., instructions=...)` run with `await agent.run(...)`; plain functions are tools, and `weather_agent.as_tool()` turns an agent into one ([Agent Framework overview](https://learn.microsoft.com/agent-framework/overview/agent-framework-overview); [Tools](https://learn.microsoft.com/en-us/agent-framework/agents/tools/)). The five orchestration patterns, sequential, concurrent, group chat, handoff and magentic, reached 1.0 on 8 July 2026 as builders, for example `MagenticBuilder(participants=[researcher, coder], manager_agent=manager, max_round_count=10).build()` ([Microsoft, Orchestrations 1.0](https://devblogs.microsoft.com/agent-framework/agent-frameworks-orchestration-patterns-reach-1-0)). Microsoft's own guidance is the most sober line in any vendor's docs: if you can write a function to handle the task, do that instead of using an agent ([Agent Framework overview](https://learn.microsoft.com/agent-framework/overview/agent-framework-overview)).

### Google ADK

ADK Python is on the 2.x line; v2.13.0 of 23 October 2026 is the latest release verified, and a Google codelab pins 2.14.0 ([adk-python releases](https://github.com/google/adk-python/releases)). The classic workflow agents still work and are now called template workflows, next to graph-based, dynamic and collaborative workflows added in 2.0 ([ADK workflows docs](https://adk.dev/workflows/)).

```python
from google.adk import Agent
from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent

research = ParallelAgent(name="research", sub_agents=[activity_finder, restaurant_finder])
refine = LoopAgent(name="refine", sub_agents=[critic, refiner], max_iterations=3)
pipeline = SequentialAgent(name="planner", sub_agents=[profiler, research, synthesizer, refine])
root_agent = Agent(model="gemini-3.8-flash", name="root_agent",
                   instruction="Delegate travel requests to planner.", sub_agents=[pipeline])
```

The mechanics are simple and explicit. `output_key` writes an agent's result to `session.state`, `{key}` in an instruction reads it back, and a loop ends when a tool sets `tool_context.actions.escalate = True` or the iteration cap is hit ([Google codelab](https://codelabs.developers.google.com/devsite/codelabs/build-agents-with-adk-orchestrating-agent-workflows)). Shared session state written this way is the nearest thing any mainstream SDK has to a blackboard.

### AWS: Strands for the loop, AgentCore for the runtime

AWS splits the job. Strands Agents is the open-source SDK in which an agent is a model, tools and a prompt, and multi-agent comes as agents-as-tools, `Swarm`, `GraphBuilder` and A2A ([Strands quickstart](https://strandsagents.com/docs/user-guide/quickstart/python/index.md); [Strands 1.0](https://strandsagents.com/blog/strands-agents-1-0/)). Bedrock AgentCore is managed infrastructure that runs agents from any framework: Runtime (an isolated microVM per session), Memory, Gateway (turns APIs and Lambda functions into MCP tools), Identity, Observability over OpenTelemetry, Policy (Cedar rules checked on every tool call), Evaluations, Browser and Code Interpreter. That component list comes from an AWS partner's guide plus AWS release notes, not a first-party overview page ([PwC AgentCore guide](https://www.pwc.com/us/en/technology/alliances/library/amazon-bedrock-agentcore-hands-on-guide.html); [AgentCore release notes](https://docs.amazonaws.cn/en_us/bedrock-agentcore/latest/devguide/release-notes.md)). AgentCore belongs in a handbook as the answer to "where do I run my LangGraph agent with identity, memory and policy", not as a rival framework.

```python
from strands import Agent, tool
from bedrock_agentcore.runtime import BedrockAgentCoreApp

@tool
def letter_counter(word: str, letter: str) -> int:
    """Count how many times a letter appears in a word."""
    return word.lower().count(letter.lower())

agent = Agent(tools=[letter_counter])
app = BedrockAgentCoreApp()

@app.entrypoint
def invoke(payload):
    return {"result": str(agent(payload.get("prompt", "Hello")))}
```

A second tier is defined by what each optimises: Pydantic AI v2 (June 2026) for typed, validated outputs and "capabilities" that bundle instructions, tools and hooks ([Pydantic AI v2](https://pydantic.dev/articles/pydantic-ai-v2.md)); LlamaIndex `FunctionAgent` and `AgentWorkflow` for retrieval-heavy agents ([LlamaIndex example](https://developers.llamaindex.ai/python/examples/agent/agent_workflow_basic/index.md)); smolagents for agents that write their actions as Python code ([smolagents docs](https://huggingface.co/docs/smolagents/index.md)); Agno for agents served behind FastAPI ([Agno docs](https://docs.agno.com/sdk/introduction.md)); and Mastra for TypeScript.

### MCP, A2A and the Agentic AI Foundation

Protocol choice no longer separates frameworks, because all of them consume MCP servers as a tool source. MCP connects an agent to tools and data; A2A connects an agent to another opaque agent. MCP's 2026-07-28 revision made the protocol stateless: the `initialize` handshake and session header are gone, every request carries its protocol version and capabilities in `_meta`, HTTP requests carry `Mcp-Method` and `Mcp-Name` headers so gateways can route without parsing bodies, server-initiated requests were replaced by a retry pattern in which the server returns `input_required`, and Tasks moved to an extension ([MCP blog, 2026-07-28](https://blog.modelcontextprotocol.io/posts/2026-07-28/)). A2A v1.0, the first stable specification, shipped in March 2026 with JSON-RPC, gRPC and HTTP+JSON bindings and signed Agent Cards served at `/.well-known/agent-card.json` ([AAIF, A2A joins AAIF](https://aaif.io/blog/a2a-joins-aaif); [AAIF A2A guide](https://aaif.io/blog/a2a-v1-0-a-builder-s-guide-part-1-discovery-tasks-and-clients)). Both sit under the Linux Foundation's Agentic AI Foundation, formed in December 2025 around MCP, goose and AGENTS.md, which had **305 member organisations by 22 October 2026** ([Linux Foundation](https://www.linuxfoundation.org/press/agentic-ai-foundation-surpasses-300-members-in-less-than-one-year)).

On adoption, be careful. No neutral late-2026 survey of framework share was found, star counts in the notes date from January to May 2026, and a longitudinal study of 15 framework repositories found stars diverge from contributor health: AutoGPT had fewer than 9 contributors per 1,000 stars against 41 for LangChain ([arXiv 2607.02453](https://arxiv.org/abs/2607.02453)). The firmest signals are institutional: Microsoft folding AutoGen and Semantic Kernel into one framework, OpenAI closing its visual builder in favour of code, and A2A joining MCP under one foundation.

## Coordinators keep control, coworkers take it

Every multi-agent design answers one question: when a second agent gets involved, who talks to the user next? If the first agent still does, the second is a worker. If the second does, it is a peer. "Coworker" is not a defined technical term in any source the researchers found, so this report defines it: a worker is a subordinate called by a coordinator that returns a result, and a coworker is a same-level agent that receives control or shares a workspace.

LangChain's multi-agent page names five patterns and prices them in model calls ([LangChain multi-agent docs](https://docs.langchain.com/oss/python/langchain/multi-agent.md)).

| Pattern | How it works | One-shot task | Repeat request over two turns | Multi-domain query |
|---|---|---|---|---|
| Subagents | Coordinator calls subagents as tools; all routing passes through it | 4 calls | 8 calls | about 5 calls, ~9K tokens |
| Handoffs | A tool call switches the active agent or swaps its prompt and tools | 3 calls | 5 calls | 7+ calls, ~14K+ tokens |
| Skills | One agent stays in control and loads prompts and knowledge on demand | 3 calls | 5 calls | 3 calls, ~15K tokens |
| Router | Classify, dispatch to specialists, synthesise | 3 calls | 6 calls | about 5 calls, ~9K tokens |

The numbers say something useful. Subagents cost an extra call per request because results flow back through the coordinator, yet they are cheapest in tokens on multi-domain work because each worker has a clean context. Handoffs save calls when the user stays with one specialist across turns. Skills use the fewest calls and the most tokens, since everything loads into one window.

### The coordinator and its workers

The first-party recommendation is now to build a supervisor by wrapping subagents as tools on a `create_agent` coordinator; the README of `langgraph-supervisor` itself steers users to that approach because it gives more control over context ([langgraph-supervisor on PyPI](https://pypi.org/project/langgraph-supervisor/)). This ran offline:

```python
from langchain.agents import create_agent
from langchain.tools import tool

researcher = create_agent(model, tools=[search], system_prompt="You research one question.", name="researcher")

@tool
def research(query: str) -> str:
    """Delegate a research question to the research subagent. Returns a short summary."""
    out = researcher.invoke({"messages": [{"role": "user", "content": query}]})
    return out["messages"][-1].content          # only the summary re-enters the coordinator's context

coordinator = create_agent(model, tools=[research], system_prompt="Plan, delegate, then synthesise.")
```

Context isolation is the mechanism that makes this worth the cost. Anthropic's research system has a lead agent plan, spawn 3 to 5 subagents in parallel, and synthesise, with a separate citation pass at the end. It reports that agents use about 4 times the tokens of a chat and **multi-agent systems about 15 times**, and that parallelisation cut research time by up to 90% on complex queries ([Anthropic, multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)). The same article lists what a good delegation brief contains: a clear objective, an output format, guidance on tools and explicit task boundaries. It also lists the failures seen without one: fifty subagents spawned for a simple query, endless searching for sources that do not exist, and subagents duplicating each other's work. Scale effort to difficulty: one agent with 3 to 10 tool calls for a fact, 2 to 4 subagents for a comparison, more than ten only for complex research.

A result on shared writing belongs next to this. When agents built a shared knowledge base, assigning one agent to write each contract's page, instead of several agents editing one table, stopped overwrites and lifted captured facts from 41 of 57 to 57 of 57 ([Anthropic, Components of agent memory](https://anthropic.com/engineering/components-of-agent-memory)). Give each worker its own output file.

### Coworkers: handoffs, swarms and group chat

A handoff in LangGraph is a tool that returns a `Command` pointing at a sibling node in the parent graph ([langgraph on PyPI](https://pypi.org/project/langgraph/)):

```python
from langchain.tools import tool, ToolRuntime
from langchain.messages import ToolMessage
from langgraph.types import Command

@tool
def transfer_to_billing(runtime: ToolRuntime) -> Command:
    """Hand off to the billing agent."""
    last_ai = runtime.state["messages"][-1]
    return Command(goto="billing", graph=Command.PARENT,
                   update={"messages": [last_ai, ToolMessage("Transferred to billing",
                                                             tool_call_id=runtime.tool_call_id)]})
```

`langgraph-swarm` packages the same idea with a remembered `active_agent`, and both it and `langgraph-supervisor` still install and run on LangGraph 1.3, though the main docs no longer promote them. The equivalents elsewhere are OpenAI `handoffs`, Microsoft's handoff and group chat builders, Strands `Swarm` and ADK `sub_agents` transfer. A2A is the cross-organisation form: a coworker you do not own, reached through its Agent Card.

"Coworker" has also acquired an organisational meaning in banking, where BNY runs "digital employees" that have their own logins, assigned tasks and human managers ([InvestmentNews](https://www.investmentnews.com/fintech/wall-street-banks-promoting-ai-agents-from-research-aids-into-digital-coworkers/267388)). That is an identity and accountability model, and it combines with either technical pattern.

The decision rule is short. Start with one agent. Add a router when intents diverge. Use skills when the problem is missing know-how, since they add no agents at all. Use coordinator and workers when subtasks are independent, read a lot, and the answer is worth several times the tokens. Use handoffs when a specialist should own the conversation for a while.

## Skills turn procedure into versioned folders, and libraries need labels and evals

### A skill is a folder with a 100-token front door

An Agent Skill is a directory whose only required file is `SKILL.md`: YAML frontmatter with `name` and `description`, then free-form Markdown. Optional folders are `scripts/`, `references/` and `assets/` ([Agent Skills specification](https://agentskills.io/specification.md)). The spec's constraints are few and strict. `name` is 1 to 64 characters of lowercase letters, digits and hyphens and must equal the directory name. `description` is 1 to 1,024 characters and must say what the skill does and when to use it. Optional fields are `license`, `compatibility`, `metadata` and an experimental `allowed-tools`.

```
running-black-litterman/
├── SKILL.md
├── scripts/bl_posterior.py
└── references/VIEW_FORMAT.md
```
```markdown
---
name: running-black-litterman
description: Combines market-implied returns with analyst views using the Black-Litterman model and returns posterior expected returns. Use when the user supplies views such as "A will outperform B by 2%" or asks to blend opinions into an allocation.
metadata:
  version: "1.2"
  owner: portfolio-team
---
# Running Black-Litterman
1. Collect views in the structure described in `references/VIEW_FORMAT.md`. Ask for a confidence between 0 and 1 for each.
2. Run `python scripts/bl_posterior.py --views views.json --cov cov.csv --weights mkt.csv`. Do not compute the posterior yourself.
3. Report the prior and posterior return for each asset side by side and name the view that moved it.
```

Progressive disclosure is what makes a large library affordable. Only name and description load at startup, about 100 tokens per skill. The body, recommended under 5,000 tokens and 500 lines, loads when the skill activates. Bundled files load only when the body points to them, and a script's code never enters the context at all, only its output ([Agent Skills specification](https://agentskills.io/specification.md); [Claude skill best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices.md)). The description is therefore a routing signal, and writing it well matters more than anything in the body.

Anthropic introduced skills in October 2025 and published the open standard that December ([Anthropic, Agent Skills](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills)). On 22 October 2026 it donated the standard to the Agentic AI Foundation, reporting **70+ integrating agent platforms, 1 million published skills and nearly 280 million installs**, with ChatGPT, Cursor, GitHub Copilot and VS Code named as adopters ([Anthropic, donating Agent Skills](https://www.anthropic.com/news/donating-agent-skills-to-the-agentic-ai-foundation)). The notes confirm that support at the level of that announcement, and directly for deepagents, the Claude Agent SDK and the OpenAI Agents SDK harness; per-product install paths for the other clients were not checked. A separate packaging standard, Agent Plugins 1.0.0, bundles skills and MCP servers behind a `plugin.json` manifest ([The New Stack](https://thenewstack.io/agent-plugins-open-standard/)).

### Write the least text that closes an observed gap

Anthropic's authoring guidance reduces to a handful of rules ([Claude skill best practices](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/best-practices.md)). Assume the model is already capable and add only what it lacks, testing each paragraph against its token cost. Match strictness to fragility: prose where several approaches are valid, an exact command with "do not modify" where the operation is fragile. Write the description in the third person with concrete trigger terms. Keep references one level deep. For batch or destructive work, have the model write a plan file, validate it with a script, then execute. Prefer shipped scripts to generated code, and make scripts handle their own errors. The listed anti-patterns include vague descriptions, several alternative libraries where one default would do, time-sensitive statements and inconsistent terminology.

The build process is evaluation first. Run representative tasks without the skill and record the failures, write three scenarios that test those gaps, measure the baseline, write minimal instructions, then iterate. The "Claude A, Claude B" method turns this into teaching: one instance helps write the skill, a fresh instance uses it on real tasks, and observations from the second go back to the first. Anthropic's skill-creator automates the loop with paired with-skill and baseline runs, a grader that records evidence per assertion, a benchmark file per iteration, and a separate pass that tunes the description against about 20 queries, half that should trigger the skill and half near-misses that should not, using a 60/40 train and test split ([skill-creator, via Tessl mirror](https://tessl.io/registry/skills/github/anthropics/skills/skill-creator)). That description came from a mirror of the Anthropic repository, not GitHub directly.

Skills need the security review that code gets. A study of 31,132 public skills found **26.1% contained at least one vulnerability pattern**, across prompt injection, data exfiltration, privilege escalation and supply-chain risks, and skills that bundle executable scripts were 2.12 times more likely to be vulnerable ([arXiv 2601.10338](https://arxiv.org/html/2601.10338)). A loaded skill is third-party text with near-system influence, and an instruction in a skill is a request, not a guarantee; enforcement belongs in hooks and permissions ([Claude Code features overview](https://code.claude.com/docs/en/features-overview.md)).

### Choosing between a skill, a tool, a subagent and a prompt

Each mechanism answers a different question, and Claude Code's documentation gives adoption triggers that transfer to other harnesses ([Claude Code features overview](https://code.claude.com/docs/en/features-overview.md)).

| Mechanism | What it supplies | Reach for it when | Context cost |
|---|---|---|---|
| System prompt or CLAUDE.md / AGENTS.md | Always-on facts and rules | The model gets a convention wrong twice | Every request |
| Skill | Procedure and reference loaded on demand | You paste the same playbook a third time | Description always; body when used |
| Tool or MCP server | Access to external data and actions | You keep copying data from a system the model cannot see | Names up front; schemas when needed |
| Subagent | An isolated worker that returns a summary | A side task floods the conversation | Separate window |
| Hook | Deterministic automation | Something must happen every time | None unless it returns output |
| Plugin | Packaging of the above | A second repository needs the same setup | None |

Anthropic's short form: MCP connects the model to data, and skills teach it what to do with that data ([Anthropic, Skills explained](https://claude.com/blog/skills-explained)).

### A combined prompt, agent and skill library

The three asset types already have workable file formats and registries, so a library is mostly a matter of agreeing on metadata and gates.

**Prompts** follow one model across registries: immutable numbered versions plus movable pointers that code resolves at runtime. Langfuse calls the pointers labels, with `production` served by default; MLflow calls them aliases and loads by URI, `mlflow.genai.load_prompt("prompts:/summarization-prompt@latest")` ([Langfuse concepts](https://langfuse.com/docs/prompt-and-skill-management/concepts.md); [MLflow Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-registry/index.html)). Promotion and rollback become a label move with no deploy.

**Agents** have a de facto file format in Claude Code: one Markdown file per agent under `.claude/agents/`, with frontmatter (`name` and `description` required; optional `tools`, `model`, `skills`, `permissionMode`, `maxTurns`, `memory`) and a body that becomes the agent's system prompt ([Claude Code subagents docs](https://code.claude.com/docs/en/sub-agents.md)). The deepagents `SubAgent` dictionary carries the same fields. This format is client-specific; Agent Plugins 1.0.0 leaves agents out of its portable components. For discovery across teams or vendors, publish an A2A Agent Card with `name`, `description`, `version`, `supportedInterfaces[]` and a `skills[]` array, which Google's Agent Registry validates and indexes together with MCP tool specs ([Google Cloud Agent Registry schemas](https://docs.cloud.google.com/agent-registry/json-schemas?authuser=1)).

**Skills** are distributed inside plugins listed in a git-hosted `marketplace.json`, and organisations control the chain with managed settings: required marketplaces, allowlists and blocklists, forced or blocked plugins, update policy and telemetry on installs and invocations. Release channels are two marketplaces pointing at different git refs ([Claude Code plugin marketplaces](https://code.claude.com/docs/en/plugin-marketplaces.md); [Claude Code org plugin management](https://code.claude.com/docs/en/plugins/org.md)). Langfuse versions skills with the same label model as prompts and advises pinning one skill version for a whole agent run so instructions and supporting files match.

The design this report recommends is a synthesis of those pieces. Keep one repository with `prompts/<name>/`, `agents/<name>.md` and `skills/<name>/SKILL.md`, plus a generated `catalog.json`. Give every asset the same metadata: name in kebab case, a what-and-when description, type, version, owner, tags, a status label (draft, staging, production, deprecated), declared inputs, dependencies (the skills an agent preloads, the MCP tools a skill names), a path to its evals, and risk flags for bundled scripts, pre-approved tools and network access. Gate merges in CI with `skills-ref validate`, golden-output evals for prompts, with-skill versus baseline task evals and a trigger set for skills, and end-to-end task evals for agents that record accuracy, tool calls, tokens and runtime. Require human code review for any skill with `scripts/` or `allowed-tools`, a rule the 2.12 odds ratio supports. Load only names and descriptions for discovery, pin versions per run, and use install and invocation telemetry to retire what nobody uses.

## Agents teach agents by editing text first and weights last

"Training" an agent in 2026 usually means changing the files around a frozen model. The table sorts the levers by what changes and what it costs; it combines DSPy's optimizer categories with the memory and RL sources below and is the research team's synthesis.

| What gets trained | Mechanism | Who makes the change | Cost and reversibility |
|---|---|---|---|
| Few-shot demonstrations | Keep traces of a teacher run that pass the metric | Teacher model or mentor agent | Cheap |
| Instructions | Reflective rewrite from graded traces (GEPA, MIPROv2, metaprompt agent) | Optimizer LLM | Cheap, diffable, instant rollback |
| Tool descriptions | Agent reads its failed tool calls and rewrites the description | Tool-testing agent | Cheap |
| Playbook and memory | Reflector and curator add, score and delete bullets; background consolidation | Second agent between sessions | Cheap, but errors accumulate |
| Skills | Save a working procedure as a named folder with a retrieval description | Mentor or the agent itself | Cheap, versioned in git |
| Workflow or harness code | Meta-agent edits and tests agent code | Coding agent in a sandbox | Medium |
| Weights | Fine-tune on passing trajectories; GRPO on graded rollouts | Trainer with GPUs | Expensive; needs a gate |

### Demonstrations, curricula and prompt optimisation

DSPy is teacher and student by construction. Its demo optimizers run a program on the training set and keep the traces that pass the metric as demonstrations; `.compile()` returns a new program and leaves the student untouched. The docs sort all 13 optimizers by what they change: demos (`BootstrapFewShot` and relatives), instructions (`COPRO`, `GEPA`), both (`MIPROv2`, `SIMBA`), weights (`BootstrapFinetune`), and prompt then weights (`BetterTogether`), with weight tuning positioned for when prompt-only tuning has plateaued ([DSPy, choosing an optimizer](https://dspy.ai/current/diving-deeper/choosing-an-optimizer/)).

GEPA is the reference method for instruction rewriting. It samples trajectories, has an LLM reflect on them in natural language to diagnose problems, proposes and tests prompt updates, and combines lessons from the Pareto frontier of its own attempts. The paper reports that it **beats the RL method GRPO by 6% on average with up to 35 times fewer rollouts** and beats MIPROv2 by over 10%, and it was accepted as an ICLR 2026 oral ([GEPA, arXiv 2507.19457](https://arxiv.org/abs/2507.19457)). In DSPy it needs a metric that returns a score plus written feedback and a separate `reflection_lm`. That requirement is the real lesson: the teacher's skill lies in the metric, because a number tells the student it failed and only text tells it why. The Pareto rule keeps every candidate that is best on at least one validation example, which stops the search collapsing onto a prompt that is good on average and has lost a niche trick; the notes took GEPA's mechanics from the abstract, not the paper body.

OpenAI's self-evolving agents cookbook is the simplest version of the same loop and a good first implementation. A baseline agent produces output, four graders score it, failed graders become feedback text, a `MetapromptAgent` rewrites the prompt, and a candidate is kept only if at least 75% of graders pass or the mean score reaches 0.85, with every version stored and a `revert_to_version` method ([OpenAI cookbook](https://developers.openai.com/cookbook/examples/partners/self_evolving_agents/autonomous_agent_retraining)). It improves one candidate greedily where GEPA keeps a population.

Curricula have the thinnest evidence. The idea of an automatic easy-to-hard curriculum with a growing skill library comes from Voyager ([arXiv 2305.16291](https://arxiv.org/abs/2305.16291)), which the notes could not re-verify this session, and no production "mentor agent with a tiered curriculum" with reported numbers was found. Treat tiered task sets as a sensible design, with promotion between tiers on a consistency measure such as pass^k, and not as a published result.

### Reflection, playbooks and memory

An agent improves across episodes by writing things down, and the question is how to stop the notes decaying. ACE treats the context as an evolving playbook maintained by three roles, a generator, a reflector and a curator. It identifies two failure modes of earlier methods: brevity bias, where summaries drop domain insight, and context collapse, where repeated rewriting erodes detail. Its answer is structured, incremental updates, and it reports gains of 10.6% on agent benchmarks and 8.6% on finance benchmarks ([ACE, arXiv 2510.04618](https://arxiv.org/abs/2510.04618v2)). The practical rule, which is this report's reading of the method: keep the playbook as itemised bullets with helpful and harmful counters, let the curator emit small edit operations, and apply them in plain code. Never ask an LLM to rewrite the whole playbook.

Background consolidation is the production form of reflection. Letta's sleep-time agent runs every N steps of the primary agent, five by default, and edits the memory blocks they share ([Letta docs](https://docs.letta.com/guides/agents/architectures/sleeptime/index.md)). Anthropic calls its version dreaming: an offline pass in which the model reviews transcripts to fix mistakes, write notes and decide what gets preloaded. Its measurements are the best available. On a database task, memory raised Opus 5.5's mean reward from 0.655 to 0.838. Over a corpus of roughly 350,000 files, 128 dreaming sessions lifted wiki-only answers from 13% to 48% of graded criteria. A wrong note proved worse than none, since an agent with an uncorrected note never passed the point where a corrected note let it progress. Rigid memory rules reduced the gains for strong models while helping an older one, and the advice is to tell the model what memory is for and leave the how to it ([Anthropic, Components of agent memory](https://anthropic.com/engineering/components-of-agent-memory)). Consolidation is a second agent teaching the first between sessions, and its main work is correcting and pruning.

### Skill writing as teaching

Writing a skill is the most direct way one agent teaches another, because the lesson is a file any agent can load. The Claude A and Claude B method described earlier is a teacher and a student. The teacher drafts the skill from a task it just completed, the student runs with it, and the teacher reads the transcript, noting which file was read repeatedly (promote it into `SKILL.md`) and which was never opened (remove it or signal it better). Anthropic reports a related result for tools: a tool-testing agent that used flawed tools and rewrote their descriptions cut task completion time by 40% for later agents ([Anthropic, multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system)).

### Eval-gated promotion

None of this is safe without an exam the optimizer has never seen. Anthropic's eval guide supplies the vocabulary and the rules: grade the outcome, meaning the final state of the environment, and not the path; prefer code graders, use model graders calibrated against humans, and keep humans for calibration; run several trials, because a 75% per-trial success rate is only about 42% for three successes in a row; separate capability evals, which should start at a low pass rate, from regression evals, which should sit near 100% ([Anthropic, Demystifying evals for AI agents](https://anthropic.com/engineering/demystifying-evals-for-ai-agents)). Graders are often the bug. One model's score on a benchmark moved from 42% to 95% after grading errors were fixed and the scaffold was loosened, and Epoch AI estimates a 5 to 10% label error rate in SWE-bench Verified ([Epoch AI](https://epoch.ai/benchmarks/swe-bench-verified)).

A promotion gate for any trained artefact, whether prompt, playbook, skill or adapter, then has four conditions. The candidate beats the incumbent on the capability set by more than run-to-run noise. It scores no worse on the regression set. It passes safety checks. It then serves a small share of traffic with automatic rollback. The first three follow the sources above; canary and rollback are standard deployment practice for which the notes found no agent-specific primary source beyond the cookbook's versioning.

### Distillation and RL

Weight-level teaching is real but narrow. DSPy's `BootstrapFinetune` moves bootstrapped demonstrations into weights. RL for agents now means running the real harness through a proxy that records calls, scoring whole trajectories and training a LoRA adapter. OpenPipe's ART does this with GRPO ([OpenPipe ART](https://github.com/OpenPipe/ART)), and Microsoft's Agent Lightning v1.0 took a 9B-parameter Qwen model **from 41.8% to 56.4% on SWE-bench Verified** with about 6,000 training samples ([Microsoft Research](https://microsoft.com/en-us/research/blog/agent-lightning-v1-0-a-3500-line-lightweight-agentic-rl-framework-for-training-agents-with-real-harnesses)). The decision rule that follows from GEPA's comparison: optimise prompts and playbooks first, and move to RL when a small, cheap model must match a large one on a narrow task.

An agent can also rebuild another agent's harness. The Darwin Gödel Machine keeps an archive of coding agents, has a foundation model write new versions of the agent's own code, and validates each change on benchmarks, raising SWE-bench performance from 20.0% to 50.0%, inside sandboxes and with human oversight ([DGM, arXiv 2505.22954](https://arxiv.org/abs/2505.22954)). The model's weights stayed frozen throughout.

### A mentor loop, and where the parenting analogy breaks

Put together, a mentor agent can run seven steps, each backed by one of the mechanisms above: demonstrate (keep passing traces), set a tiered curriculum, grade with a rubric that returns written feedback, coach by rewriting instructions or appending playbook bullets from the student's own attempts, save working procedures as skills, distil passing trajectories into a smaller model if cost demands it, and examine on held-out tasks graded by code. The sequence is this report's composition, not a published system.

The human analogy holds for demonstrations, graded practice, feedback, notes and exams. It fails in three places that a handbook should state plainly. The student's weights usually do not change, so learning stops when the loop stops. Lessons live in files that can be wrong and that propagate into every later session. And the student will satisfy a sloppy grader instead of the goal, which is why the exam needs code-based or human-checked grading that the coaching model never touches. The risk list of reward hacking, judge overfitting and drift is standard but was not sourced from a primary write-up in this research.

## Banks let agents propose while humans approve

### Deployments moved from research aids to supervised coworkers

By mid-2026 large banks had moved agents into internal operations. A KPMG survey from June 2026 found 51% of banks already piloting AI agents ([InvestmentNews](https://www.investmentnews.com/fintech/wall-street-banks-promoting-ai-agents-from-research-aids-into-digital-coworkers/267388)). The same report describes the named cases. Morgan Stanley's wealth agents push reminders and recommendations to advisors, with humans overseeing at all times and no agent autonomy over portfolio decisions. Its stock-plan unit, which oversees about $1.2 trillion, opened its platforms to outside AI agents through MCP in June 2026. UBS agents generate thousands of advisor alerts a day and can execute trades and transfers only after an advisor approves. BNY gives digital employees their own logins and human managers. Goldman Sachs worked with Anthropic to automate trade and transaction accounting, client vetting and onboarding. Among broker-dealers, 25% of FINRA member firms reported using generative AI tools, double the year before ([InvestmentNews](https://www.investmentnews.com/independent-broker-dealers/finra-oversight-report-puts-ai-agents-private-credit-under-scrutiny/269350)).

The use cases cluster into six: research assistance, KYC and onboarding, reconciliation and transaction accounting, client reporting and advisor alerts, trading support with post-approval execution, and wealth copilots. A Bain partner quoted in the same coverage says banks mostly use agents internally and stay cautious on customer-facing work. Hours-saved figures and user counts were not found in verified sources and are left out.

### Regulators have named the risks and not yet written the rules

The US position is unusual. On 17 April 2026 the OCC, Federal Reserve and FDIC replaced SR 11-7 with revised model risk guidance, SR 26-2. It is principles-based, narrows the definition of a model to exclude deterministic rule-based processes, and carries a footnote that **excludes generative and agentic AI from scope** as novel and rapidly evolving, pending a request for information ([Orrick](https://www.orrick.com/zh-CN/Insights/2026/04/Agencies-Overhaul-Model-Risk-Management-Guidance-for-Banks-Heres-What-Changed)). Banks therefore govern agents under general risk management, not under the model risk framework.

FINRA is the most concrete source. Its 2026 oversight report lists agent-specific risks: autonomy without validation, acting beyond the user's intended scope, multi-step actions that are hard to reconstruct, retention or disclosure of sensitive data, and poorly designed reward functions. It lists practices: test before deployment and as models change, keep prompt and output logs, track which model version was used, and review with a human in the loop ([Debevoise](https://www.debevoise.com/insights/publications/2025/12/finras-2026-regulatory-oversight-report-continued)). The 2027 report, published 7 December 2026, calls agents an emerging risk that can drift beyond scope and compound hallucinated errors, and expects narrow system access with no reach into trading, payment or account-modification systems, detailed activity logs and clear shutdown authority ([InvestmentNews](https://www.investmentnews.com/independent-broker-dealers/finra-oversight-report-puts-ai-agents-private-credit-under-scrutiny/269350)). The SEC's FY2027 exam priorities look at whether firms' AI claims match what they do and whether AI systems, including customers' own agents, endanger customer information ([Cleary Gottlieb](https://www.clearygottlieb.com/news-and-insights/publication-listing/sec-exam-priorities-2027-emphasize-ai-threats-collaboration-cross-agency-coordination)).

Elsewhere the direction is the same and the timing slower. The EU's Digital Omnibus moved the high-risk obligations that cover credit scoring to 2 December 2027 ([Gibson Dunn](https://www.gibsondunn.com/eu-ai-act-omnibus-agreement)). The UK's FCA responded to the Mills Review in October 2026 with good-practice examples and no new AI rules ([Stephenson Harwood](https://www.stephensonharwood.com/post/102o7h2/too-little-too-late-the-fca-adopts-most-of-the-mills-review-s-recommendations-but-where-are-the-ai-rules/)). Singapore's MAS finalised AI risk management guidelines on 7 October 2026, effective a year later ([Linklaters](https://www.linklaters.com/insights/publications/2026/november/mas-finalises-guidelines-on-ai-risk-management-for-financial-institutions)). Specific rule numbers often cited with these themes, such as FINRA 3110 and 2210 or Reg BI, were not checked against primary text in this research.

These map cleanly onto controls an engineer can build: a tool allowlist per agent, an append-only log of prompt, model version, tool calls and approver, a human approval gate before any order, a kill switch, and deterministic pre-trade checks in code that no LLM can override.

### The evidence says LLM agents earn beta, not alpha

The role-based "trading firm" design is standard in the literature: fundamental, sentiment and technical analysts, bull and bear researchers who debate, a trader and a risk team ([TradingAgents, arXiv 2412.20138](https://arxiv.org/abs/2412.20138)). Independent evaluations in 2025 and 2026 undercut the performance claims. FINSABER re-tested LLM timing strategies over 2000 to 2024 on 100+ symbols including delisted names and found the reported advantages deteriorate significantly ([arXiv 2505.07078](https://arxiv.org/html/2505.07078v4)). "The Alpha Illusion" attributes reported alpha to backtest artefacts: test periods the model saw in training, unmodelled costs, short windows, and consensus among agents that share one model's errors. Its own reproduction of TradingAgents produced a Sharpe ratio of 0.43 gross and 0.22 net of costs, ending below buy-and-hold ([alphaXiv 2605.16895](https://www.alphaxiv.org/abs/2605.16895.md)). A November 2026 look-ahead-free benchmark found no run with significant four-factor alpha, market exposure explaining 78% of return in the median run, and picks no better than random same-sector choices; it is a single-author preprint and should be read as indicative ([arXiv 2611.19530](https://arxiv.org/pdf/2611.19530)). JPMorgan's July 2026 note on eight regime-allocation agents beating 60/40 is backtest evidence in a sell-side note.

The Alpha Illusion paper's own recommendation is the right design brief: use LLMs as auditable information extractors upstream of separate calibration, risk and execution modules. Teach the architecture, not the alpha.

## A portfolio application keeps the maths in code and the judgement in gates

What follows is a design for teaching and prototyping. It is educational material and not investment advice.

### Seven roles, of which only four need a model

The application is a LangGraph pipeline with a coordinator that owns the conversation. Each stage hands the next a validated, typed object.

| Stage | Role | LLM? | Input to output | Tools and controls |
|---|---|---|---|---|
| 1. Intake | Collects the investment policy statement | Yes | Conversation to `IPS` (Pydantic) | `response_format=IPS`; refuses to proceed if required fields are missing |
| 2. Screening | Narrows the universe | No | Universe and prices to candidate list | Rule-based filters with a one-bar lag |
| 3. Research | Proposes views | Yes | Filings and data to `View` objects | Read-only data tools; no arithmetic |
| 4. Construction | Computes weights | No | Returns, `IPS`, views to weights | Covariance and optimiser functions |
| 5. Risk check | Tests weights against the IPS | No | Weights to list of failures | Pure code; cannot be overridden |
| 6. Explanation | Writes the rationale and report | Yes | Weights, metrics, checks to memo | Reads numbers from tools; adds disclosure |
| 7. Approval | A person decides | No | Proposal to approve, edit or reject | `interrupt()`; nothing downstream without it |

A coordinator agent (the fourth LLM role) routes between stages, calls the research and explanation agents as tools, and talks to the user. No agent holds an order-placing tool.

**Intake.** CFA Institute's guidance on an individual investor's IPS centres on investment objectives, performance requirements, risk management and governance ([CFA Institute](https://rpc.cfainstitute.org/policy/positions/elements-of-an-investment-policy-statement-for-individual-investors)). The detailed schema is standard curriculum practice and was not quoted from a fetched source: return objective, risk tolerance taken as the lower of ability and willingness, time horizon, liquidity needs, taxes, legal constraints and unique circumstances such as exclusions or concentrated holdings. Each maps to an optimiser constraint: maximum position, sector caps, a restricted list as an upper bound of zero, a cash floor, a turnover limit.

**Screening.** Deterministic rules narrow the universe before optimisation: a liquidity floor, a trend filter and a breakout flag such as `close > close.rolling(20).max().shift(1)`, where the `.shift(1)` is the look-ahead guard. The 2026 benchmark above uses the same simple rules as reference strategies against LLM agents ([arXiv 2611.19530](https://arxiv.org/pdf/2611.19530)). Screen as of each rebalance date, never on the full sample.

**Research.** The analyst agent reads filings and data and emits structured views: which asset, relative to which, by how much, with what confidence. Black-Litterman is the natural fit because code performs the Bayesian update. Because all agents built on one base model share its errors, a bull and bear debate adds explanation value and should not be treated as independent confirmation.

### The construction maths

The formulas are standard, with canonical references given; the notes did not re-check them against the original papers, though the code below was run. With weights w, expected returns μ and covariance Σ:

| Method | Formula | Reference |
|---|---|---|
| Shrunk covariance | Σ̂ = δF + (1 − δ)S, pulling the noisy sample matrix S toward a structured target F | [Ledoit and Wolf, 2004](http://www.ledoit.net/honey.pdf) |
| Minimum variance, maximum Sharpe | Minimise w′Σw subject to w′1 = 1 and bounds; the tangency portfolio is proportional to Σ⁻¹(μ − r_f) | [Markowitz, 1952](https://doi.org/10.2307/2975974) |
| Black-Litterman | Implied returns Π = δΣw_mkt; posterior μ_BL = Π + τΣP′(PτΣP′ + Ω)⁻¹(Q − PΠ), where P picks the assets in each view, Q holds the view returns and Ω their uncertainty | [Black and Litterman, 1992](https://doi.org/10.2469/faj.v48.n5.28) |
| Equal risk contribution | Asset i contributes RC_i = w_i(Σw)_i / σ_p; solve for equal RC_i | [Maillard, Roncalli and Teiletche, 2010](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1271972) |
| Hierarchical risk parity | Cluster on distance √(0.5(1 − ρ)), order assets by the dendrogram, then split risk by recursive bisection with no matrix inversion | [López de Prado, 2016](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2708678) |

Expected returns are far harder to estimate than covariance, which is why the menu leans on methods that need no return forecast. Report volatility, Sharpe, maximum drawdown, CVaR and factor betas, and always compare against equal weight and 60/40.

### A tested skeleton

The code below was written for this report and run offline on 23 December 2026 with langgraph 1.3.6, numpy, scipy and scikit-learn; the full script is saved at `/home/claude/research_notes/Modern agents and skills design/langchain_langgraph_verified_scripts/portfolio_graph.py`. On synthetic data the ERC function returned exactly equal risk shares, and the Black-Litterman function moved expected returns in the direction of the view.

```python
import json, hashlib, operator, datetime as dt
from typing import Annotated
import numpy as np
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
from scipy.optimize import minimize
from scipy.cluster.hierarchy import linkage, leaves_list
from sklearn.covariance import LedoitWolf
from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import InMemorySaver

# ---- deterministic maths: this is the "model" in the bank-inventory sense ----
def shrunk_cov(returns):                               # T x n daily simple returns
    return LedoitWolf().fit(returns).covariance_ * 252

def min_variance(S, cap=0.35):
    n = len(S)
    return minimize(lambda w: w @ S @ w, np.full(n, 1 / n), method="SLSQP", bounds=[(0, cap)] * n,
                    constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}]).x

def erc(S):
    n = len(S)
    def loss(w):
        rc = w * (S @ w)
        return ((rc[:, None] - rc[None, :]) ** 2).sum()
    return minimize(loss, np.full(n, 1 / n), method="SLSQP", bounds=[(1e-6, 1)] * n,
                    constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                    options={"ftol": 1e-14, "maxiter": 1000}).x

def hrp(S):
    sd = np.sqrt(np.diag(S)); corr = S / np.outer(sd, sd)
    dist = np.sqrt(0.5 * (1 - corr))
    order = list(leaves_list(linkage(dist[np.triu_indices(len(S), 1)], "single")))
    w = np.ones(len(S))
    def cvar(idx):                                     # cluster variance under inverse-variance weights
        iv = 1 / np.diag(S)[idx]; iv /= iv.sum()
        return iv @ S[np.ix_(idx, idx)] @ iv
    stack = [order]
    while stack:
        c = stack.pop()
        if len(c) < 2: continue
        L, R = c[: len(c) // 2], c[len(c) // 2:]
        a = 1 - cvar(L) / (cvar(L) + cvar(R))
        w[L] *= a; w[R] *= 1 - a
        stack += [L, R]
    return w

def black_litterman(S, w_mkt, P, Q, delta=2.5, tau=0.05):
    pi = delta * S @ w_mkt
    tS = tau * S
    omega = np.diag(np.diag(P @ tS @ P.T))
    return pi + tS @ P.T @ np.linalg.solve(P @ tS @ P.T + omega, Q - P @ pi)

# ---- typed hand-offs ----
class IPS(BaseModel):
    horizon_years: int = Field(ge=1)
    max_position: float = Field(gt=0, le=1)
    restricted: list[str] = []
    method: str = "min_variance"

class View(BaseModel):                                 # all the analyst agent is allowed to say
    long: str; short: str | None = None
    annual_return: float; confidence: float = Field(ge=0, le=1)

# ---- graph: agents choose and explain, code computes and checks ----
class PState(TypedDict):
    ips: dict
    tickers: list[str]
    returns: list
    weights: dict
    checks: list[str]
    approved: bool
    audit: Annotated[list[dict], operator.add]         # append-only

def log(step, payload):
    body = json.dumps(payload, sort_keys=True, default=str)
    return {"step": step, "at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "sha": hashlib.sha256(body.encode()).hexdigest()[:12], "payload": payload}

def intake(state):                                     # production: create_agent(..., response_format=IPS)
    ips = IPS(**state["ips"])
    return {"ips": ips.model_dump(), "audit": [log("intake", ips.model_dump())]}

def construct(state):
    ips = IPS(**state["ips"])
    keep = [i for i, t in enumerate(state["tickers"]) if t not in ips.restricted]
    S = shrunk_cov(np.array(state["returns"])[:, keep])
    w = {"min_variance": lambda: min_variance(S, ips.max_position),
         "erc": lambda: erc(S), "hrp": lambda: hrp(S)}[ips.method]()
    weights = {state["tickers"][i]: round(float(x), 4) for i, x in zip(keep, w)}
    return {"weights": weights, "audit": [log("construct", {"method": ips.method, "weights": weights})]}

def risk_check(state):                                 # deterministic; no LLM can override it
    ips = IPS(**state["ips"]); w = state["weights"]; fails = []
    if abs(sum(w.values()) - 1) > 1e-3: fails.append("weights do not sum to 1")
    fails += [f"{t} above cap" for t, x in w.items() if x > ips.max_position + 1e-3]
    fails += [f"{t} is restricted" for t in w if t in ips.restricted]
    return {"checks": fails, "audit": [log("risk_check", {"fails": fails})]}

def approve(state):
    decision = interrupt({"weights": state["weights"], "checks": state["checks"]})
    return {"approved": bool(decision) and not state["checks"],
            "audit": [log("approve", {"decision": decision})]}

g = StateGraph(PState)
for name, fn in [("intake", intake), ("construct", construct), ("risk_check", risk_check), ("approve", approve)]:
    g.add_node(name, fn)
g.add_edge(START, "intake"); g.add_edge("intake", "construct")
g.add_edge("construct", "risk_check"); g.add_edge("risk_check", "approve"); g.add_edge("approve", END)
app = g.compile(checkpointer=InMemorySaver())          # SqliteSaver or PostgresSaver in production
```

The test run made the case for the coded check without being asked to. With a 35% position cap and the HRP method, which ignores caps by construction, the optimiser returned a 36.3% weight in one asset. The risk check flagged it, and the approval node returned `approved = False` even though the human reviewer answered yes. A person's approval does not waive a hard limit; it is one of two conditions.

To turn the skeleton into the full application, replace `intake` with a `create_agent` call whose `response_format` is the `IPS` schema, add the screener as a plain node, and add the research agent as a subagent tool on the coordinator that returns `View` objects, converted in code to the P and Q matrices for `black_litterman`. The explanation agent gets read-only tools for the metrics and writes the memo. Wrap any tool that would send anything outside the system in `HumanInTheLoopMiddleware`. Package the procedures as skills, for example `building-investment-policy`, `running-black-litterman` and `writing-allocation-memo`, each with scripts that do the calculation and evals that compare with-skill and baseline runs.

### Controls, data and testing

The regulatory expectations from the previous section become five concrete features. Each agent gets a tool allowlist with no trading, payment or account tool reachable. The `audit` list, which should also record the model identifier and prompt version, goes to append-only storage. The `interrupt()` gate sits before any order. A kill switch stops the graph, for which `ModelCallLimitMiddleware` and LangGraph's run control are the building blocks. Pre-trade checks live in code. Under SR 26-2's definitions a bank-style inventory would treat the covariance estimator and optimiser as the model and the LLM agents as a separate AI governance item; that is a reasonable reading and not regulator text.

For tooling, teach the maths in numpy, scipy and cvxpy first, then show the same result in a library. skfolio is the most actively released, at 1.17.11 on 18 December 2026 under BSD-3, with a scikit-learn API, Black-Litterman priors, HRP, and walk-forward and combinatorial purged cross-validation ([skfolio on PyPI](https://pypi.org/project/skfolio/)). PyPortfolioOpt is mature and in maintenance mode ([PyPortfolioOpt roadmap](https://pyportfolioopt.readthedocs.io/en/latest/Roadmap.html)). Terms of use for free data sources such as SEC EDGAR, FRED, Yahoo Finance and Stooq were not verified in this research. Check them before relying on any, cache downloads, and ship a small sample CSV so the code runs offline.

Testing has two layers. The agent layer uses the scripted fake model from earlier to assert that the graph pauses at approval, that a rejected proposal never reaches execution, and that a restricted ticker never appears in the weights. The strategy layer follows the backtest discipline the literature demands: lag signals one bar, use point-in-time constituents including delisted names, model costs, run several seeds, report factor exposure alongside return, and start any test of an LLM-in-the-loop step after that model's training cutoff. Where many configurations are tried, apply the deflated Sharpe ratio to account for the search ([Bailey and López de Prado, 2014](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2460551)).

## Conclusion

The research points to one organising idea that none of the individual sources states: the durable asset in agent engineering has shifted from code that orchestrates models to files that models read. Frameworks now agree closely enough that an agent described as a system prompt, a tool allowlist, a set of skills and an eval suite can be moved between LangChain, the Claude Agent SDK and the OpenAI harness with modest rework, while the orchestration code around it is rewritten at every minor release. A team's investment therefore belongs in the library and its gates, meaning well-described skills, versioned prompts, agent definitions with narrow permissions and held-out evals, more than in any one framework's API.

The same idea explains why the financial-services answer looks conservative and is in fact well matched to the technology. An agent whose knowledge lives in reviewable files, whose arithmetic runs in audited code and whose actions stop at a human gate satisfies what FINRA has asked for and stays useful when the underlying model changes. Three questions remain open and worth watching through 2027: whether the banking agencies' request for information produces agent-specific model risk guidance, whether skill and plugin registries acquire the provenance and permission controls that a 26% vulnerability rate says they need, and whether any LLM-driven strategy shows alpha in a test that begins after its model's training cutoff. Until the third is answered with evidence, the honest product is an agent that helps people build portfolios, and not one that picks them.
