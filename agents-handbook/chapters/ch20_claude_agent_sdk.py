"""Chapter 20 - Claude Agent SDK: query(), options, tools via MCP, subagents, hooks, skills.

What it teaches
  The Claude Agent SDK hands you the finished Claude Code loop as a library.
  You do not write the loop. You configure it with ONE dataclass,
  ClaudeAgentOptions, and read the messages that query() yields:
      custom tool   @tool + create_sdk_mcp_server  -> name mcp__<server>__<tool>
      permissions   allowed_tools, permission_mode, can_use_tool
      hooks         your function runs before / after every tool call
      subagents     agents={"name": AgentDefinition(...)}, called through the Agent tool
      skills        skills=[...] with setting_sources that say where to find them

What ran for real here, and what did not
  REAL   the claude-agent-sdk package (written and run on 0.2.172): query(),
         ClaudeAgentOptions, AgentDefinition, HookMatcher, the @tool handler served by
         the SDK's in-process MCP server, the PreToolUse hook called by the SDK,
         and the typed messages (AssistantMessage, UserMessage, ResultMessage).
  STAND-IN  the Claude Code runtime and the model. A normal run starts the bundled
         `claude` program and needs ANTHROPIC_API_KEY. Here ReplayRuntime plays that
         program's side of the conversation through the SDK's own `transport=`
         argument: it "decides" to call lookup_claim, then tries a shell command,
         then answers. Those three decisions are scripted; everything the SDK does
         in response is the real code path.
         Transport is an internal interface that the SDK says may change, so this
         stand-in is for learning, never for production. If it stops working with a
         newer SDK, part 3 reports that and the file still finishes.
  SAME LOGIC  part 4 repeats the run on common/agent.py, the loop from Chapter 5.

Run:  python3 -m chapters.ch20_claude_agent_sdk
      pip install claude-agent-sdk     (Python 3.10+) if the import is skipped
Real: set ANTHROPIC_API_KEY, then call run(transport=None) instead of the replay.
Try:  make guard() return {} for Bash: the denied step becomes "(replay) would run Bash".
      Or put a claim id that does not exist in PLAN and read the tool's error text.
"""
import asyncio
import json

from common.agent import Agent as PlainAgent, ScriptedLLM, tool as plain_tool

try:
    import anyio
    import claude_agent_sdk as sdk
    from claude_agent_sdk import (AgentDefinition, AssistantMessage, ClaudeAgentOptions, HookMatcher,
                                  ResultMessage, TextBlock, ToolResultBlock, ToolUseBlock, Transport,
                                  UserMessage, create_sdk_mcp_server, query, tool)
except ImportError:                    # the rest of the handbook does not need this package
    sdk = None

CLAIMS = {"C-17": "status=OPEN reserve=1200 type=motor"}
PROMPT = "Where does claim C-17 stand?"
SYSTEM = "You are a claims helper. Look the claim up before you answer."

HELLO = '''
import asyncio
from claude_agent_sdk import query, ClaudeAgentOptions

async def main():
    options = ClaudeAgentOptions(
        system_prompt="You are a claims helper.",
        allowed_tools=["Read", "Grep"],
        permission_mode="default",
        max_turns=5,
    )
    async for message in query(prompt="Summarise notes/C-17.md", options=options):
        print(message)

asyncio.run(main())
'''

HELLO_NOTES = [
    ("query(prompt=, options=)", "starts one agent run; returns an async iterator, so the work happens as you loop"),
    ("ClaudeAgentOptions(...)", "every setting of the run in one dataclass; nothing is global"),
    ("system_prompt=", "your instructions for this agent, as a string (a preset object is also accepted)"),
    ("allowed_tools=[...]", "tools that run without asking; built-ins by name (Read, Grep, Bash...)"),
    ('permission_mode="default"', "anything not allowed goes through the permission flow"),
    ("max_turns=5", "hard stop after five model turns"),
    ("async for message in ...", "AssistantMessage (text, tool calls), UserMessage (tool results), ResultMessage (last)"),
]


def say(title: str):
    print(f"\n{'=' * 6} {title} {'=' * (66 - len(title))}")


# ------------------------------------------------------------ the agent's parts
def build_options():
    """Everything that defines this agent. Returns (options, hook log)."""

    @tool("lookup_claim", "Return status, reserve and type for a claim id such as C-17.", {"claim_id": str})
    async def lookup_claim(args):
        # A tool returns MCP content blocks, not a bare string.
        text = CLAIMS.get(args["claim_id"], f"error: no claim {args['claim_id']}")
        return {"content": [{"type": "text", "text": text}]}

    claims_server = create_sdk_mcp_server(name="claims", version="1.0.0", tools=[lookup_claim])
    seen = []

    async def guard(input_data, tool_use_id, context):
        """PreToolUse hook: log every call, refuse the shell."""
        seen.append(input_data["tool_name"])
        if input_data["tool_name"] == "Bash":
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse",
                                           "permissionDecision": "deny",
                                           "permissionDecisionReason": "claims helper has no shell"}}
        return {}                                # empty dict = no objection

    options = ClaudeAgentOptions(
        system_prompt=SYSTEM,
        mcp_servers={"claims": claims_server},               # key "claims" -> mcp__claims__...
        allowed_tools=["mcp__claims__lookup_claim", "Agent"],
        permission_mode="default",
        hooks={"PreToolUse": [HookMatcher(hooks=[guard])]},  # matcher=None: every tool
        agents={"letter-writer": AgentDefinition(
            description="Writes a short customer letter from claim facts.",
            prompt="You write plain two-sentence letters. No jargon.",
            tools=[])},
        setting_sources=["project"],                         # read .claude/ in cwd (skills, CLAUDE.md)
        skills=["claims-triage"],                            # switch on this skill by exact name
        max_turns=6,
    )
    return options, seen


# ------------------------------------------------------------ stand-in runtime
PLAN = [
    ("mcp__claims__lookup_claim", {"claim_id": "C-17"}),
    ("Bash", {"command": "cat /var/claims/C-17.txt"}),
]

if sdk:
    class ReplayRuntime(Transport):
        """Plays the Claude Code program's side of the control protocol.

        The SDK writes JSON lines to the runtime and reads JSON lines back. This class
        answers `initialize`, then for each planned tool call does what the runtime
        does: announce the call, ask the SDK to run its PreToolUse hooks, ask the SDK's
        in-process MCP server to execute the tool, and report the result.
        """

        def __init__(self, plan):
            self.plan, self.sent = plan, []
            self.to_sdk, self.from_runtime = anyio.create_memory_object_stream(100)
            self.waiting, self.hooks, self.n, self.task = {}, {}, 0, None

        async def connect(self): pass
        def is_ready(self): return True
        async def close(self): self.to_sdk.close()
        async def end_input(self): self.to_sdk.close()

        async def read_messages(self):
            async for message in self.from_runtime:
                yield message

        async def write(self, data: str):
            m = json.loads(data)
            if m["type"] == "control_request":                 # the SDK's initialize
                self.sent.append(m["request"])
                self.hooks = m["request"].get("hooks") or {}
                await self.to_sdk.send({"type": "control_response", "response": {
                    "subtype": "success", "request_id": m["request_id"], "response": {}}})
            elif m["type"] == "control_response":              # the SDK answering us
                slot = self.waiting[m["response"]["request_id"]]
                slot[1] = m["response"].get("response") or {}
                slot[0].set()
            elif m["type"] == "user":                          # the prompt: start "thinking"
                self.task = asyncio.get_running_loop().create_task(self.play())

        async def ask_sdk(self, request: dict) -> dict:
            self.n += 1
            rid = f"runtime_{self.n}"
            self.waiting[rid] = [anyio.Event(), None]
            await self.to_sdk.send({"type": "control_request", "request_id": rid, "request": request})
            await self.waiting[rid][0].wait()
            return self.waiting.pop(rid)[1]

        async def mcp(self, server: str, method: str, params: dict | None = None) -> dict:
            self.n += 1
            message = {"jsonrpc": "2.0", "method": method, **({"params": params} if params is not None else {})}
            if not method.startswith("notifications/"):
                message["id"] = self.n
            reply = await self.ask_sdk({"subtype": "mcp_message", "server_name": server, "message": message})
            return reply["mcp_response"].get("result", {})

        async def emit(self, role: str, blocks: list):
            body = {"role": "user", "content": blocks} if role == "user" else {"model": "replay", "content": blocks}
            await self.to_sdk.send({"type": role, "message": body, "parent_tool_use_id": None})

        async def play(self):
            facts = "nothing"
            for i, (name, args) in enumerate(self.plan, 1):
                await self.emit("assistant", [{"type": "tool_use", "id": f"tu_{i}", "name": name, "input": args}])
                denied = None
                for matcher in self.hooks.get("PreToolUse", []):
                    for callback_id in matcher["hookCallbackIds"]:
                        out = await self.ask_sdk({"subtype": "hook_callback", "callback_id": callback_id,
                                                  "tool_use_id": f"tu_{i}",
                                                  "input": {"hook_event_name": "PreToolUse", "tool_name": name,
                                                            "tool_input": args, "tool_use_id": f"tu_{i}"}})
                        decision = out.get("hookSpecificOutput", {})
                        if decision.get("permissionDecision") == "deny":
                            denied = decision.get("permissionDecisionReason", "denied")
                if denied:
                    text = f"denied by hook: {denied}"
                elif name.startswith("mcp__"):
                    _, server, tool_name = name.split("__")
                    # a real MCP session: handshake, list the tools, then call one
                    await self.mcp(server, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                                          "clientInfo": {"name": "replay", "version": "0"}})
                    await self.mcp(server, "notifications/initialized")
                    listed = await self.mcp(server, "tools/list", {})
                    self.sent.append({"subtype": "tools/list", "tools": listed["tools"]})
                    text = (await self.mcp(server, "tools/call", {"name": tool_name, "arguments": args}))["content"][0]["text"]
                    facts = text
                else:
                    text = f"(replay) would run {name}"
                await self.emit("user", [{"type": "tool_result", "tool_use_id": f"tu_{i}", "content": text}])
            answer = f"Claim C-17: {facts}. I did not use the shell."
            await self.emit("assistant", [{"type": "text", "text": answer}])
            await self.to_sdk.send({"type": "result", "subtype": "success", "duration_ms": 1, "duration_api_ms": 0,
                                    "is_error": False, "num_turns": len(self.plan) + 1, "session_id": "replay",
                                    "result": answer})


async def run(options, transport=None):
    """The part you would write in a real program: loop over query() and read the blocks."""
    async for message in query(prompt=PROMPT, options=options, transport=transport):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, ToolUseBlock):
                    print(f"  assistant  tool_use     {block.name}({block.input})")
                elif isinstance(block, TextBlock):
                    print(f"  assistant  text         {block.text}")
        elif isinstance(message, UserMessage) and isinstance(message.content, list):
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    print(f"  user       tool_result  {block.content}")
        elif isinstance(message, ResultMessage):
            print(f"  result     {message.subtype}, turns={message.num_turns}: {message.result}")


# ------------------------------------------------------------ the four parts
def part1_hello():
    say("1. The hello-agent (needs an API key, printed not run)")
    print(HELLO.strip())
    print("\nline by line:")
    for line, meaning in HELLO_NOTES:
        print(f"  {line:<28} {meaning}")


def part2_options():
    say("2. One dataclass holds the whole agent")
    options, _ = build_options()
    print("claude-agent-sdk", sdk.__version__)
    for field in ("system_prompt", "allowed_tools", "permission_mode", "setting_sources", "skills", "max_turns"):
        print(f"  {field:<16} = {getattr(options, field)!r}")
    print(f"  {'mcp_servers':<16} = {{'claims': <in-process server, type={options.mcp_servers['claims']['type']!r}>}}")
    print(f"  {'hooks':<16} = {{'PreToolUse': [HookMatcher(matcher=None, hooks=[guard])]}}")
    writer = options.agents["letter-writer"]
    print(f"  {'agents':<16} = {{'letter-writer': AgentDefinition(description={writer.description!r}, tools={writer.tools})}}")
    print("  the main agent reaches a subagent with the tool named 'Agent' ('Task' is the old alias)")


def part3_replay():
    say("3. query() run against the stand-in runtime")
    options, seen = build_options()
    runtime = ReplayRuntime(PLAN)
    try:
        asyncio.run(asyncio.wait_for(run(options, transport=runtime), timeout=20))
    except Exception as e:                       # internal protocol changed in a newer SDK
        print(f"  replay did not complete on this SDK version ({type(e).__name__}: {e}); see part 4")
        return
    init = runtime.sent[0]
    print("\nwhat the SDK sent the runtime at start-up:")
    print("  hooks  :", init["hooks"])
    print("  agents :", list(init["agents"]), "| skills:", init.get("skills"))
    listed = next(s for s in runtime.sent if s["subtype"] == "tools/list")["tools"][0]
    print("tool as the model sees it (from the SDK's MCP server):")
    print(f"  mcp__claims__{listed['name']}  schema={json.dumps(listed['inputSchema'])}")
    print("PreToolUse hook saw:", seen)


def part4_same_logic():
    say("4. The same run on common/agent.py")

    @plain_tool
    def lookup_claim(claim_id: str) -> str:
        """Return status, reserve and type for a claim id such as C-17."""
        return CLAIMS.get(claim_id, f"error: no claim {claim_id}")

    @plain_tool(writes=True)                      # writes=True sends the call through approve()
    def bash(command: str) -> str:
        """Run a shell command."""
        return f"(would run) {command}"

    def approve(t, args) -> bool:                 # plays the role of the PreToolUse hook
        return t.name != "bash"

    llm = ScriptedLLM([
        {"tool": "lookup_claim", "args": {"claim_id": "C-17"}},
        {"tool": "bash", "args": {"command": "cat /var/claims/C-17.txt"}},
        lambda messages: "Claim C-17: " + next(m["content"] for m in messages if m["role"] == "tool")
                         + ". I did not use the shell.",
    ])
    result = PlainAgent("claims_helper", SYSTEM, [lookup_claim, bash], llm=llm, approve=approve).run(PROMPT)
    print(result.trace())
    print("\nSame three decisions, same guard, same answer. The SDK adds the built-in file, shell")
    print("and search tools, context compaction, sessions, subagents and skills around this loop.")


def main():
    part1_hello()
    if sdk:
        part2_options()
        part3_replay()
    else:
        print("\n(claude-agent-sdk is not installed: parts 2 and 3 skipped. pip install claude-agent-sdk)")
    part4_same_logic()


if __name__ == "__main__":
    main()
