"""Chapter 22 - Microsoft Agent Framework, Google ADK, AWS Strands + Bedrock AgentCore.

What it teaches
  1. The hello-agent of each SDK, line by line, so you can read any of them.
  2. That the three share one shape: model + instructions + tools, called with a string.
  3. The multi-agent idioms they add (pipeline with shared state, agent as a tool,
     a hosted entrypoint), each rebuilt in a few lines on common/agent.py so you can
     run and change them here.
  4. One vocabulary table across every platform in the book.

What ran for real here, and what did not
  NOT RUN  The three SDK snippets. They need cloud credentials (Azure, Google Cloud,
           AWS) and none of the three packages is part of this handbook's install.
           Each snippet is labelled "from docs" (copied from the vendor page) or
           "sketch" (assembled by hand from documented class and field names).
  CHECKED  If you have a package installed, main() imports it and confirms that every
           class and function the snippet uses exists, and prints the version.
           On 23 Dec 2026 all names below resolved against agent-framework 1.29.0
           (+ agent-framework-orchestrations 1.4.2), google-adk 2.17.1 and
           strands-agents 1.70.0, installed from PyPI into a scratch folder.
  RAN      Parts 2 and 3: the same logic on common/agent.py with a scripted model.

Run:  python3 -m chapters.ch22_other_sdks
Try:  pip install strands-agents (or google-adk, agent-framework) and run again:
      the "names" line for that SDK changes from "not installed" to "all found".
"""
import importlib
from importlib import metadata

from common.agent import Agent, ScriptedLLM, tool

SDKS = [
    {
        "name": "Microsoft Agent Framework", "label": "from docs (learn.microsoft.com overview; endpoint and model replaced by placeholders)",
        "package": "agent-framework", "install": "pip install agent-framework",
        "code": '''
from agent_framework import Agent
from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential

agent = Agent(
    client=FoundryChatClient(
        project_endpoint="https://<your-project-endpoint>",
        model="<a deployed model>",
        credential=AzureCliCredential(),
    ),
    name="HelloAgent",
    instructions="You are a friendly assistant. Keep your answers brief.",
)
result = await agent.run("What is the largest city in France?")
print(f"Agent: {result}")
''',
        "notes": [
            ("Agent(client=...)", "the agent does not own a model; it is handed a chat CLIENT (Foundry, Azure OpenAI, OpenAI, Anthropic...)"),
            ("FoundryChatClient(...)", "one client class per provider; swapping provider = swapping this object"),
            ("credential=AzureCliCredential()", "sign-in comes from `az login`, so no key sits in the code"),
            ("instructions=", "the system prompt"),
            ("tools=fn or [fn, ...]", "(not shown) plain typed functions; `other_agent.as_tool()` turns an agent into a tool"),
            ("await agent.run(text)", "async; one run, returns a response object that prints as the answer text"),
        ],
        "names": [("agent_framework", "Agent"), ("agent_framework", "tool"), ("agent_framework", "WorkflowBuilder"),
                  ("agent_framework.foundry", "FoundryChatClient"),
                  ("agent_framework.orchestrations", "SequentialBuilder"),
                  ("agent_framework.orchestrations", "ConcurrentBuilder"),
                  ("agent_framework.orchestrations", "HandoffBuilder"),
                  ("agent_framework.orchestrations", "GroupChatBuilder"),
                  ("agent_framework.orchestrations", "MagenticBuilder")],
        "multi": "SequentialBuilder(participants=[writer, reviewer]).build(); also Concurrent, Handoff, GroupChat, Magentic",
    },
    {
        "name": "Google ADK", "label": "sketch (class and field names from the Google codelab, ADK 2.x)",
        "package": "google-adk", "install": "pip install google-adk",
        "code": '''
from google.adk import Agent

def get_claim(claim_id: str) -> dict:
    """Return status and reserve for a claim id."""
    return {"claim_id": claim_id, "status": "OPEN", "reserve": 1200}

root_agent = Agent(
    model="<a Gemini model id>",
    name="claims_helper",
    description="Answers questions about one claim.",
    instruction="Look the claim up with get_claim before you answer.",
    tools=[get_claim],
    output_key="claim_answer",
)
# run it:  adk web   (browser UI on port 8000)   or   adk run <package folder>
''',
        "notes": [
            ("from google.adk import Agent", "Agent is the same class as LlmAgent (checked: `Agent is LlmAgent` is True in 2.17.1)"),
            ("def get_claim(...) + docstring", "a tool is a plain function; the docstring is the description the model reads"),
            ("root_agent = ...", "the variable name the `adk` command looks for in your package"),
            ("description=", "read by OTHER agents when they decide whether to delegate here"),
            ("instruction=", "the system prompt; {key} inserts session.state[key], {key?} if it may be missing"),
            ("output_key=", "save this agent's final text into session.state under that key"),
            ("sub_agents=[...]", "(not shown) children this agent may transfer control to"),
        ],
        "names": [("google.adk", "Agent"), ("google.adk.agents", "LlmAgent"), ("google.adk.agents", "SequentialAgent"),
                  ("google.adk.agents", "ParallelAgent"), ("google.adk.agents", "LoopAgent"),
                  ("google.adk.tools", "ToolContext"), ("google.adk.tools", "AgentTool"),
                  ("google.adk.runners", "InMemoryRunner")],
        "multi": "sub_agents=[...] (model-driven transfer); SequentialAgent / ParallelAgent / LoopAgent (fixed order)",
    },
    {
        "name": "AWS Strands Agents", "label": "sketch (names from the Strands quickstart; the tool itself was run here)",
        "package": "strands-agents", "install": "pip install strands-agents strands-agents-tools",
        "code": '''
from strands import Agent, tool

@tool
def letter_counter(word: str, letter: str) -> int:
    """Count how many times a letter appears in a word."""
    return word.lower().count(letter.lower())

agent = Agent(tools=[letter_counter])
agent("How many r's are in strawberry?")
''',
        "notes": [
            ("@tool", "turns a typed, documented function into a tool (schema from hints, description from docstring)"),
            ("Agent(tools=[...])", "no model given: the default provider is Amazon Bedrock, so AWS credentials are needed"),
            ("Agent(model=..., system_prompt=...)", "(not shown) pick another model or provider object; set the instructions"),
            ("agent(\"...\")", "the agent is CALLED like a function; there is no Runner and no Task class"),
        ],
        "names": [("strands", "Agent"), ("strands", "tool"), ("strands.models", "BedrockModel"),
                  ("strands.multiagent", "Swarm"), ("strands.multiagent", "GraphBuilder"),
                  ("strands.session.file_session_manager", "FileSessionManager")],
        "multi": "agents-as-tools (wrap an Agent in a @tool function), Swarm, GraphBuilder, A2A server/client",
    },
]

AGENTCORE = '''
from strands import Agent
from bedrock_agentcore.runtime import BedrockAgentCoreApp

agent = Agent(system_prompt="...")
app = BedrockAgentCoreApp()

@app.entrypoint
def invoke(payload):
    user_question = payload.get("prompt", "Hello")
    result = agent(user_question)
    return {"result": str(result)}

if __name__ == "__main__":
    app.run()
'''

VOCAB = [
    # concept, LangChain/LangGraph, OpenAI Agents SDK, Claude Agent SDK, CrewAI, MS Agent Framework, Google ADK, Strands/AgentCore
    ("agent", "create_agent(...) / a graph", "Agent", "the run set by ClaudeAgentOptions", "Agent(role, goal, backstory)", "Agent(client=...)", "Agent = LlmAgent", "Agent"),
    ("tool", "@tool", "@function_tool / @tool", "@tool + in-process MCP server", "@tool, BaseTool", "plain function, @tool", "plain function", "@tool"),
    ("task", "the input message", "the input string", "the prompt (Task = old name of the Agent tool)", "Task(description, expected_output)", "the input string", "the user message", "the input string"),
    ("handoff", "Command(goto=...), supervisor", "handoffs=[...]", "subagent through the Agent tool", "hierarchical manager delegates", "HandoffBuilder, as_tool()", "sub_agents=[...] transfer", "agents-as-tools, Swarm"),
    ("session", "thread_id + checkpointer", "session=...", "session_id, resume, fork_session", "Flow self.state, @persist", "AgentSession", "session.state", "SessionManager"),
    ("memory", "store (long-term)", "sessions; harness memory", "AgentDefinition.memory scope", "Crew(memory=...)", "context / memory providers", "memory services", "AgentCore Memory"),
    ("guardrail", "middleware, interrupt()", "input / output / tool guardrails", "permissions, can_use_tool, hooks", "Task(guardrail=...)", "middleware, tool approval", "callbacks, confirmation", "hooks; AgentCore Policy"),
    ("trace", "LangSmith", "built-in tracing", "message stream, hook events", "event listeners / tracing", "OpenTelemetry", "OpenTelemetry GenAI", "OpenTelemetry to CloudWatch"),
]
VOCAB_HEAD = ("concept", "LangChain/LangGraph", "OpenAI Agents SDK", "Claude Agent SDK", "CrewAI",
              "MS Agent Framework", "Google ADK", "Strands / AgentCore")


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (70 - len(title))}")


def check_names(sdk: dict) -> str:
    """Import the package if it is here and confirm every name the snippet relies on."""
    try:
        version = metadata.version(sdk["package"])
    except metadata.PackageNotFoundError:
        return "not installed here (snippet shown, not checked on this machine)"
    missing = []
    for module, attr in sdk["names"]:
        try:
            getattr(importlib.import_module(module), attr)
        except Exception as e:                      # ImportError, AttributeError, or a dependency clash
            missing.append(f"{module}.{attr} ({type(e).__name__})")
    if missing:
        return f"{sdk['package']} {version}: could not resolve {missing}"
    return f"{sdk['package']} {version}: all {len(sdk['names'])} names found"


# ------------------------------------------------------------ 1. the snippets
def part1_snippets():
    for sdk in SDKS:
        say(f"1. {sdk['name']}  [{sdk['label']}]")
        print(sdk["install"])
        print(sdk["code"].rstrip())
        print("\nline by line:")
        for line, meaning in sdk["notes"]:
            print(f"  {line:<34} {meaning}")
        print("multi-agent:", sdk["multi"])
        print("names      :", check_names(sdk))
    say("1. Bedrock AgentCore Runtime entrypoint  [from docs (partner guide), not run]")
    print(AGENTCORE.rstrip())
    print("\nAgentCore is where an agent RUNS, not how it is written: the function under")
    print("@app.entrypoint receives a JSON payload and returns JSON. Any framework can sit inside it.")


# ------------------------------------------------------------ 2. same shape, plain Python
@tool
def letter_counter(word: str, letter: str) -> int:
    """Count how many times a letter appears in a word."""
    return word.lower().count(letter.lower())


def part2_same_shape():
    say("2. The shared shape on common/agent.py: model + instructions + tools")
    llm = ScriptedLLM([
        {"tool": "letter_counter", "args": {"word": "strawberry", "letter": "r"}},
        lambda messages: f"There are {messages[-1]['content']} r's in strawberry.",
    ])
    agent = Agent("hello", "Count with the tool. Never count in your head.", [letter_counter], llm=llm)
    result = agent.run("How many r's are in strawberry?")
    print(result.trace())
    print("\nThat one loop is what Agent.run (Microsoft), `adk run` (Google) and agent(...) (Strands) each wrap.")


# ------------------------------------------------------------ 3. three idioms
def front_desk() -> Agent:
    """A front agent whose only tool is another agent."""
    specialist = Agent("reserve_specialist", "You explain reserves in one sentence.",
                       llm=ScriptedLLM(["A reserve is money set aside now for a claim that is not yet paid."]))
    return Agent("front_desk", "Ask the specialist when a question is about reserves.",
                 [specialist.as_tool("Explains what a claim reserve is.")],
                 llm=ScriptedLLM([{"tool": "reserve_specialist", "args": {"task": "What is a reserve?"}},
                                  lambda messages: "The specialist says: " + messages[-1]["content"]]))


def part3_idioms():
    say("3a. Pipeline with shared state  (ADK SequentialAgent + output_key; MAF SequentialBuilder)")
    state = {"claim": "C-17: OPEN, reserve 1200, motor"}
    steps = [   # (agent, instruction template that reads state, key it writes)
        (Agent("summariser", "", llm=ScriptedLLM(["Motor claim C-17 is open with 1,200 reserved."])),
         "Summarise in one line: {claim}", "summary"),
        (Agent("reviewer", "", llm=ScriptedLLM(["APPROVED: figures match the record."])),
         "Check this summary against the record. Summary: {summary} Record: {claim}", "review"),
    ]
    for agent, template, output_key in steps:
        prompt = template.format(**state)            # {key} reads session state
        state[output_key] = agent.run(prompt).output  # output_key writes it back
        print(f"  {agent.name:<10} read {template.count('{')} key(s), wrote state[{output_key!r}] = {state[output_key]!r}")
    print("  The order is fixed in code. No model chose who goes next.")

    say("3b. Agent as a tool  (Strands agents-as-tools; MAF as_tool(); ADK AgentTool)")
    result = front_desk().run("What does 'reserve 1200' mean on my claim?")
    print(result.trace())
    print("  Control came back to front_desk: the caller keeps the conversation (unlike a handoff).")

    say("3c. A hosted entrypoint  (the AgentCore Runtime contract, called locally)")

    def invoke(payload: dict) -> dict:               # same signature as the @app.entrypoint function
        question = payload.get("prompt", "Hello")
        return {"result": front_desk().run(question).output}

    print("  invoke({'prompt': ...}) ->", invoke({"prompt": "What does 'reserve 1200' mean on my claim?"}))
    print("  In AgentCore this function runs in an isolated session; identity, memory, policy and")
    print("  traces are services around it. The agent code inside does not change.")


# ------------------------------------------------------------ 4. vocabulary
def part4_vocabulary():
    say("4. One vocabulary, seven dialects")
    for i in range(1, len(VOCAB_HEAD)):
        print(f"\n{VOCAB_HEAD[i]}")
        for row in VOCAB:
            print(f"  {row[0]:<10} {row[i]}")
    print("\n'task' is the word to watch: a design-time assignment in CrewAI, just the input string in")
    print("most SDKs, and (Chapter 23) a runtime object with an id and a state in the A2A protocol.")


def main():
    part1_snippets()
    part2_same_shape()
    part3_idioms()
    part4_vocabulary()


if __name__ == "__main__":
    main()
