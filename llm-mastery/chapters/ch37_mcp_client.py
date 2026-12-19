"""Chapter 37 - An MCP client (the part that lives inside the host app).

What it teaches
  * A host creates ONE client per server. The client discovers what the server
    offers (tools / resources / prompts), then calls them on the model's behalf.
  * Two ways to connect:
      in-memory : Client(server_object)          -> great for tests
      stdio     : Client(StdioServerParameters)  -> the host spawns the server
    (remote servers use Streamable HTTP: Client("https://host/mcp") + OAuth).
  * The MCP wire format is JSON-RPC 2.0. Since spec 2026-07-28 there is no
    initialize handshake: each request carries protocol version + capabilities.
  * Tool output goes back to the LLM as a tool message. It is UNTRUSTED input.

Run it
  python3 -m chapters.ch37_mcp_client            # in-memory
  python3 -m chapters.ch37_mcp_client --stdio    # real subprocess over stdio
"""
from __future__ import annotations

import asyncio
import json
import os
import sys

from mcp import Client, StdioServerParameters

from common.llm import get_llm

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def as_llm_tools(tools) -> list[dict]:
    """MCP tool definitions -> the tool format our LLM client expects."""
    return [{"name": t.name, "description": t.description or "", "parameters": t.input_schema}
            for t in tools]


async def run(stdio: bool) -> None:
    if stdio:
        target = StdioServerParameters(command=sys.executable,
                                       args=["-m", "chapters.ch37_mcp_server", "--stdio"], cwd=REPO)
    else:
        from chapters.ch37_mcp_server import mcp as server   # same process, no network
        target = server

    async with Client(target) as client:
        print(f"connected ({'stdio subprocess' if stdio else 'in-memory'}), "
              f"protocol {client.protocol_version}")

        # 1. Discovery: what can this server do?
        tools = (await client.list_tools()).tools
        print("tools  :", [t.name for t in tools])
        print("prompts:", [p.name for p in (await client.list_prompts()).prompts])

        # 2. The model decides which tool to call (MockLLM here; real LLM via env).
        llm = get_llm()
        question = "What is the claim status of CLM-101?"
        resp = llm.chat([{"role": "user", "content": question}], tools=as_llm_tools(tools))
        call = resp.tool_calls[0] if resp.tool_calls else {"name": "get_claim_status",
                                                            "arguments": {"claim_id": "CLM-101"}}
        if call["name"] == "get_claim_status":
            call["arguments"] = {"claim_id": "CLM-101"}   # mock LLM guesses args crudely
        print(f"model -> tools/call {call['name']}({call['arguments']})")

        # 3. The client executes the call on the server.
        result = await client.call_tool(call["name"], call["arguments"])
        payload = result.structured_content or json.loads(result.content[0].text)
        print("server ->", json.dumps(payload))

        # 4. Resource read (app-controlled context) and prompt fetch (user-controlled).
        doc = await client.read_resource("kb://docs/clm-002")
        print("resource kb://docs/clm-002 ->", doc.contents[0].text.replace("\n", " ")[:70], "...")
        prompt = await client.get_prompt("explain_claim", {"claim_id": "CLM-101"})
        print("prompt explain_claim ->", prompt.messages[0].content.text[:70], "...")

        # 5. A search call, as an agent would do before answering.
        hits = await client.call_tool("search_docs", {"query": "hurricane deductible", "k": 2})
        top = hits.structured_content["result"][0]
        print(f"search_docs top hit -> {top['id']} ({top['score']}): {top['title']}")


def main() -> None:
    asyncio.run(run(stdio="--stdio" in sys.argv))


if __name__ == "__main__":
    main()
