"""Chapter 37 - Build an MCP server (Model Context Protocol, spec 2026-07-28).

What it teaches
  * The three server primitives: a TOOL (model calls it), a RESOURCE (app reads
    it as context) and a PROMPT (user picks a ready-made template).
  * The Python SDK v2 API: `MCPServer` (v1 called it `FastMCP`).
  * Type hints + docstrings become the JSON Schema and description the model sees.
    That description is model-visible text, so keep it honest and short
    (a poisoned description is an attack, see chapter 38).

Run it
  python3 -m chapters.ch37_mcp_server            # prints what the server exposes
  python3 -m chapters.ch37_mcp_server --stdio    # serve over stdio (for a host / client)
  mcp dev chapters/ch37_mcp_server.py            # MCP Inspector UI (needs node)
Then run the client: python3 -m chapters.ch37_mcp_client
"""
from __future__ import annotations

import asyncio
import sys

from mcp.server import MCPServer

from common.corpus import DOCS
from common.embeddings import get_embedder

mcp = MCPServer(
    "insurance-knowledge",
    instructions="Read-only access to an insurance knowledge base and claim statuses.",
)

_emb = get_embedder()
_vecs = _emb.encode([d["title"] + ". " + d["text"] for d in DOCS])

# A fake claims system. In real life this is a DB or REST call behind auth.
_CLAIMS = {
    "CLM-101": {"status": "OPEN", "reserve": 12000, "line": "Homeowners"},
    "CLM-202": {"status": "CLOSED", "reserve": 0, "line": "Personal Auto"},
}


@mcp.tool()
def search_docs(query: str, k: int = 3) -> list[dict]:
    """Search the insurance knowledge base. Returns the k best passages with ids."""
    q = _emb.encode(query)
    scores = _vecs @ q
    top = scores.argsort()[::-1][: max(1, min(k, 5))]
    return [{"id": DOCS[i]["id"], "title": DOCS[i]["title"],
             "score": round(float(scores[i]), 3), "text": DOCS[i]["text"]} for i in top]


@mcp.tool()
def get_claim_status(claim_id: str) -> dict:
    """Look up the current status of one claim by id, e.g. CLM-101. Read-only."""
    claim = _CLAIMS.get(claim_id.upper())
    if claim is None:
        return {"claim_id": claim_id, "error": "not found"}
    return {"claim_id": claim_id.upper(), **claim}


@mcp.resource("kb://docs/{doc_id}")
def read_doc(doc_id: str) -> str:
    """One knowledge-base document as plain text (a RESOURCE: context, not an action)."""
    for d in DOCS:
        if d["id"] == doc_id:
            return f"{d['title']}\n\n{d['text']}"
    return "not found"


@mcp.prompt()
def explain_claim(claim_id: str) -> str:
    """A ready-made prompt the USER chooses in the host UI (a PROMPT primitive)."""
    return (f"Explain the status of claim {claim_id} to the policyholder in plain words. "
            "Call get_claim_status first and cite search_docs passages for any rule you mention.")


async def describe() -> None:
    tools = await mcp.list_tools()
    print("TOOLS (model-controlled):")
    for t in tools:
        print(f"  - {t.name}: {t.description}")
        print(f"    input_schema: {t.input_schema}")
    print("RESOURCE TEMPLATES (app-controlled):")
    for r in await mcp.list_resource_templates():
        print(f"  - {r.uri_template}")
    print("PROMPTS (user-controlled):")
    for p in await mcp.list_prompts():
        print(f"  - {p.name}: {p.description}")


def main() -> None:
    if "--stdio" in sys.argv:
        mcp.run(transport="stdio")        # a host launches us as a subprocess
    else:
        asyncio.run(describe())


if __name__ == "__main__":
    main()
