"""Chapter 23 - The same small agent built five ways.

What it teaches
  A claims helper with ONE tool (lookup_claim) answers ONE question:
      "What is the status of claim C-17 and how much is reserved?"
  It is built five times:
      1. plain Python        common/agent.py (the loop from Chapter 5)
      2. LangChain           create_agent
      3. LangGraph           StateGraph + ToolNode + a conditional edge
      4. OpenAI Agents SDK   Agent + Runner + @function_tool
      5. CrewAI              Agent + Task + Crew
  Every build prints the same answer, then a table compares lines of code
  and the concepts each one makes you learn.

How it stays offline
  All five use the real library. Only the model is replaced, and every
  stand-in model wraps the SAME policy function, brain(): "no tool result yet
  -> ask for lookup_claim; tool result seen -> write the answer from it".
  So the only thing that differs between the builds is the plumbing, which is
  what this chapter compares. With a real model you delete the stand-in and
  pass a model name; nothing else in the build functions changes.

Run:  python3 -m chapters.ch23_same_agent_five_ways
Try:  change CLAIMS or QUESTION (C-18 is closed, C-99 does not exist) and
      watch all five answers change together.
Needs Python 3.11+ (LangChain / LangGraph). Nothing here needs an API key.
"""

import inspect
import json
import os
import re

# CrewAI asks an interactive "view traces?" question on a machine's first run
# and sends telemetry; both are switched off before the import.
os.environ.setdefault("CREWAI_TESTING", "true")
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("OPENAI_AGENTS_DISABLE_TRACING", "1")

from common.agent import Agent as PlainAgent, tool as plain_tool
from common.llm import BaseLLM as PlainLLM, LLMResponse

QUESTION = "What is the status of claim C-17 and how much is reserved?"
INSTRUCTIONS = "You are a claims helper. Look the claim up before you answer. Never guess an amount."
CLAIMS = {
    "C-17": {"status": "OPEN", "reserve": 1200, "type": "motor"},
    "C-18": {"status": "CLOSED", "reserve": 0, "type": "property"},
}


# ------------------------------------------------------------ shared pieces
def lookup(claim_id: str) -> str:
    """The one piece of business logic. Every framework wraps this function."""
    rec = CLAIMS.get(claim_id)
    return json.dumps({"claim_id": claim_id, **rec}) if rec else f"error: no claim {claim_id}"


def brain(question: str, observation: str | None) -> dict:
    """The stand-in for the model's judgement, shared by all five builds.

    Returns {"tool": name, "args": {...}} or {"final": text}. A real model
    makes this choice from the system prompt and the tool descriptions.
    """
    if observation is None:
        claim_id = re.search(r"C-\d+", question).group(0)
        return {"tool": "lookup_claim", "args": {"claim_id": claim_id}}
    if observation.startswith("error"):
        return {"final": f"I could not find that claim ({observation})."}
    rec = json.loads(observation)
    return {"final": f"Claim {rec['claim_id']} is {rec['status']}; reserve {rec['reserve']:,}."}


# ------------------------------------------------------------ 1. plain Python
class PlainBrain(PlainLLM):
    """common.llm client that answers from brain()."""
    name = "brain"

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512, json_schema=None):
        question = next(m["content"] for m in messages if m["role"] == "user")
        obs = next((m["content"] for m in reversed(messages) if m["role"] == "tool"), None)
        step = brain(question, obs)
        if "tool" in step:
            return LLMResponse("", [{"name": step["tool"], "arguments": step["args"]}], {}, self.name)
        return LLMResponse(step["final"], [], {}, self.name)


def build_plain() -> str:
    @plain_tool
    def lookup_claim(claim_id: str) -> str:
        """Return status, reserve and type for a claim id such as C-17."""
        return lookup(claim_id)

    agent = PlainAgent("claims_helper", INSTRUCTIONS, [lookup_claim], llm=PlainBrain())
    return agent.run(QUESTION).output


# ------------------------------------------------------------ 2 + 3. LangChain, LangGraph
def make_lc_model():
    """A LangChain chat model driven by brain(). bind_tools returns self because
    a stand-in has nowhere to send the tool schemas."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class BrainChat(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "brain"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            question = next(m.content for m in messages if isinstance(m, HumanMessage))
            obs = next((m.content for m in reversed(messages) if isinstance(m, ToolMessage)), None)
            step = brain(question, obs)
            if "tool" in step:
                msg = AIMessage(content="", tool_calls=[{"name": step["tool"], "args": step["args"], "id": "call_1"}])
            else:
                msg = AIMessage(content=step["final"])
            return ChatResult(generations=[ChatGeneration(message=msg)])

    return BrainChat()


def build_langchain() -> str:
    from langchain.agents import create_agent
    from langchain.tools import tool

    @tool
    def lookup_claim(claim_id: str) -> str:
        """Return status, reserve and type for a claim id such as C-17."""
        return lookup(claim_id)

    agent = create_agent(make_lc_model(), tools=[lookup_claim], system_prompt=INSTRUCTIONS)
    state = agent.invoke({"messages": [{"role": "user", "content": QUESTION}]})
    return state["messages"][-1].content


def build_langgraph() -> str:
    from langchain.tools import tool
    from langchain_core.messages import SystemMessage
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    @tool
    def lookup_claim(claim_id: str) -> str:
        """Return status, reserve and type for a claim id such as C-17."""
        return lookup(claim_id)

    model = make_lc_model().bind_tools([lookup_claim])

    def call_model(state: MessagesState) -> dict:
        reply = model.invoke([SystemMessage(INSTRUCTIONS), *state["messages"]])
        return {"messages": [reply]}            # the reducer appends it

    def route(state: MessagesState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    g = StateGraph(MessagesState)
    g.add_node("model", call_model)
    g.add_node("tools", ToolNode([lookup_claim]))
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route, ["tools", END])
    g.add_edge("tools", "model")                # the loop: tool result goes back to the model
    graph = g.compile()
    state = graph.invoke({"messages": [{"role": "user", "content": QUESTION}]})
    return state["messages"][-1].content


# ------------------------------------------------------------ 4. OpenAI Agents SDK
def make_oai_model():
    """An Agents SDK Model driven by brain(). The SDK talks to models through
    this interface, so a subclass is all it takes to run with no API key."""
    from agents import ModelResponse, Usage
    from agents.models.interface import Model
    from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

    class BrainModel(Model):
        async def get_response(self, system_instructions, input, model_settings, tools,
                               output_schema, handoffs, tracing, **kwargs):
            items = [{"role": "user", "content": input}] if isinstance(input, str) else input
            question = next(i["content"] for i in items if i.get("role") == "user")
            obs = next((i["output"] for i in reversed(items) if i.get("type") == "function_call_output"), None)
            step = brain(question, obs)
            if "tool" in step:
                out = ResponseFunctionToolCall(type="function_call", call_id="call_1", name=step["tool"],
                                               arguments=json.dumps(step["args"]))
            else:
                out = ResponseOutputMessage(
                    id="msg_1", type="message", role="assistant", status="completed",
                    content=[ResponseOutputText(type="output_text", text=step["final"], annotations=[])])
            return ModelResponse(output=[out], usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError("this stand-in does not stream")

    return BrainModel()


def build_openai_agents() -> str:
    from agents import Agent, Runner, function_tool

    @function_tool
    def lookup_claim(claim_id: str) -> str:
        """Return status, reserve and type for a claim id such as C-17."""
        return lookup(claim_id)

    agent = Agent(name="claims_helper", instructions=INSTRUCTIONS, tools=[lookup_claim], model=make_oai_model())
    result = Runner.run_sync(agent, QUESTION)
    return result.final_output


# ------------------------------------------------------------ 5. CrewAI
def make_crew_llm():
    """A CrewAI BaseLLM driven by brain(). Without native function calling CrewAI
    falls back to a text protocol: 'Action: / Action Input:' asks for a tool,
    'Final Answer:' ends the task, and the tool result comes back as 'Observation:'."""
    from crewai import BaseLLM

    class BrainLLM(BaseLLM):
        def __init__(self):
            super().__init__(model="brain")

        def call(self, messages, tools=None, callbacks=None, available_functions=None,
                 from_task=None, from_agent=None, response_model=None):
            # the system prompt also contains the word "Observation:", so read
            # only what the agent itself has written so far
            text = "\n".join(m["content"] for m in messages if m["role"] == "assistant")
            found = re.findall(r"Observation: (.*)", text)
            step = brain(QUESTION, found[-1] if found else None)
            if "tool" in step:
                return f"Thought: I need the record.\nAction: {step['tool']}\nAction Input: {json.dumps(step['args'])}"
            return f"Thought: I now know the final answer\nFinal Answer: {step['final']}"

        def supports_function_calling(self) -> bool:
            return False

    return BrainLLM()


def build_crewai() -> str:
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import tool

    @tool("lookup_claim")
    def lookup_claim(claim_id: str) -> str:
        """Return status, reserve and type for a claim id such as C-17."""
        return lookup(claim_id)

    helper = Agent(role="Claims helper", goal="Answer questions about one claim from the record",
                   backstory="Looks every claim up first and never guesses an amount.",
                   tools=[lookup_claim], llm=make_crew_llm())
    task = Task(description=QUESTION, expected_output="One sentence with status and reserve.", agent=helper)
    crew = Crew(agents=[helper], tasks=[task], process=Process.sequential)
    return crew.kickoff().raw


# ------------------------------------------------------------ compare
BUILDS = [
    ("plain Python", build_plain, "Agent, @tool, run()"),
    ("LangChain", build_langchain, "create_agent, @tool, messages state"),
    ("LangGraph", build_langgraph, "StateGraph, node, edge, conditional edge, ToolNode"),
    ("OpenAI Agents SDK", build_openai_agents, "Agent, Runner, @function_tool"),
    ("CrewAI", build_crewai, "Agent(role/goal/backstory), Task, Crew, Process"),
]


def loc(fn) -> int:
    """Lines of code in a build function: no blanks, comments or docstrings."""
    src = inspect.getsource(fn)
    src = re.sub(r'""".*?"""', "", src, flags=re.S)
    return sum(1 for ln in src.splitlines() if ln.strip() and not ln.strip().startswith("#"))


def main():
    print(f"Question: {QUESTION}")
    print(f"Tool    : lookup_claim(claim_id) -> {lookup('C-17')}\n")
    rows, answers = [], set()
    for name, build, concepts in BUILDS:
        try:
            answer = build()
        except ImportError as e:                 # a library missing on this machine
            answer = f"(skipped: {e})"
        if not answer.startswith("(skipped"):
            answers.add(answer)
        rows.append((name, loc(build), concepts))
        print(f"{name:<18} -> {answer}")
    print("\nAll builds agree." if len(answers) == 1 else f"\nAnswers differ: {answers}")

    print(f"\n{'build':<18} {'lines':>5}  concepts you must know")
    print("-" * 78)
    for name, n, concepts in rows:
        print(f"{name:<18} {n:>5}  {concepts}")
    print("\nLines count only each build_* function (tool + agent + run), not the stand-in model.")
    print("\nReading the table: the tool and the question never changed. What you pay for with a")
    print("framework is vocabulary; what you get back is what the hello-agent does not show:")
    print("checkpoints and interrupts (LangGraph), handoffs and guardrails (Agents SDK), roles and")
    print("task hand-over (CrewAI), middleware (LangChain).")


if __name__ == "__main__":
    main()
