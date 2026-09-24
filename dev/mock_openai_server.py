"""A tiny OpenAI-compatible mock server for offline testing.

Run:   python dev/mock_openai_server.py   (listens on 127.0.0.1:8765)
Use:   OPENAI_API_KEY=sk-test OPENAI_BASE_URL=http://127.0.0.1:8765/v1

Endpoints
  POST /v1/chat/completions  json_schema outputs, tool calls, streaming
  POST /v1/embeddings        deterministic 1536-dim vectors (float or base64)
  POST /v1/responses         minimal output_text response

Behaviour
  * response_format json_schema -> content is valid JSON for that schema,
    filled with plausible values (heuristics on field names/descriptions,
    ids and quotes copied from the conversation where possible).
  * tools present, tool_choice != "none" and no `tool` message yet -> one
    tool call to the first tool (to every tool if parallel_tool_calls=True).
  * otherwise plain text (echoing tool results, so answers look grounded).
  * max_completion_tokens smaller than the reply -> truncated, "length".
  * embeddings: sum of hash-seeded random vectors per word (+ a whole-text
    component), normalised - deterministic, and similar texts are similar.
Set MOCKOAI_LOG=1 to print each request body.
"""
import base64
import hashlib
import json
import os
import random
import re
import time
import uuid

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="mockoai")
DIMS = 1536
STOP = {"the", "a", "an", "what", "what's", "how", "i", "my", "is", "are",
        "do", "does", "can", "when", "where", "why", "who", "please", "hi"}


# ---------------------------------------------------------------- helpers
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _seed(*parts) -> int:
    h = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(h[:12], 16)


class Ctx:
    """What the generator may copy from the conversation."""

    def __init__(self, messages: list[dict]):
        self.messages = messages
        users = [_text_of(m.get("content")) for m in messages
                 if m.get("role") == "user"]
        self.last_user = users[-1] if users else ""
        self.all_text = "\n".join(_text_of(m.get("content")) for m in messages)
        self.rng = random.Random(_seed(self.all_text))
        # bracketed ids such as [PAY-4.1] or [analyst], in order of appearance
        self.bracket_ids = _uniq(re.findall(r"\[([^\]\s]{1,40})\]", self.last_user))
        self.blocks = re.findall(r"\[[^\]\s]{1,40}\][^\n]*\n([^\n]+)", self.last_user)
        id_rx = r"\b[A-Za-z]{1,5}-?\d+(?:\.\d+)?\b"
        self.ids = _uniq(re.findall(id_rx, self.last_user)
                         + re.findall(id_rx, self.all_text))
        words = re.findall(r"\b[A-Z][a-z]+\b", self.last_user)
        self.proper = [w for w in words[1:] if w.lower() not in STOP]


def _uniq(items: list[str]) -> list[str]:
    seen, out = set(), []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _resolve(schema: dict, root: dict) -> dict:
    while isinstance(schema, dict) and "$ref" in schema:
        ref = schema["$ref"]
        node = root
        for part in ref.lstrip("#/").split("/"):
            node = node.get(part, {})
        schema = {**node, **{k: v for k, v in schema.items() if k != "$ref"}}
    return schema


def _range_from_description(desc: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-|–|\.\.|to)\s*(\d+(?:\.\d+)?)", desc)
    if not m:
        m = re.search(r"(\d+(?:\.\d+)?)\s*=.*?(\d+(?:\.\d+)?)\s*=", desc)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        if lo < hi:
            return lo, hi
    return None


# ---------------------------------------------------------------- generator
def gen(schema: dict, root: dict, ctx: Ctx, name: str = "", index: int = 0):
    schema = _resolve(schema, root)
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    for key in ("anyOf", "oneOf"):
        if key in schema:
            options = [_resolve(o, root) for o in schema[key]]
            non_null = [o for o in options if o.get("type") != "null"]
            return gen((non_null or options)[0], root, ctx, name, index)
    if "allOf" in schema:
        merged: dict = {}
        for part in schema["allOf"]:
            merged.update(_resolve(part, root))
        return gen(merged, root, ctx, name, index)
    typ = schema.get("type")
    if isinstance(typ, list):
        non_null = [t for t in typ if t != "null"]
        typ = non_null[0] if non_null else "null"
    if typ is None:
        typ = "object" if "properties" in schema else "string"
    if typ == "object":
        return _gen_object(schema, root, ctx, index)
    if typ == "array":
        lo = schema.get("minItems", 1)
        hi = max(lo, min(schema.get("maxItems", 2), 2))
        n = ctx.rng.randint(lo, hi) if hi > lo else lo
        return [gen(schema.get("items", {}), root, ctx, name, i) for i in range(n)]
    if typ in ("number", "integer"):
        return _gen_number(schema, typ, name, ctx)
    if typ == "boolean":
        return True
    if typ == "null":
        return None
    return _gen_string(schema, name, ctx, index)


def _gen_object(schema: dict, root: dict, ctx: Ctx, index: int = 0) -> dict:
    props = schema.get("properties", {})
    obj = {k: gen(v, root, ctx, k, index) for k, v in props.items()}
    # make totals consistent with their line items (e.g. total_amount)
    for key in obj:
        if key.lower().startswith("total") and isinstance(obj[key], (int, float)):
            for val in obj.values():
                if isinstance(val, list) and val and all(
                        isinstance(v, dict) and "amount" in v for v in val):
                    obj[key] = round(sum(v["amount"] for v in val), 2)
    return obj


def _gen_number(schema: dict, typ: str, name: str, ctx: Ctx):
    n = name.lower()
    lo = schema.get("minimum", schema.get("exclusiveMinimum"))
    hi = schema.get("maximum", schema.get("exclusiveMaximum"))
    rng = _range_from_description(schema.get("description", ""))
    if lo is None and hi is None and rng:
        lo, hi = rng
    if any(w in n for w in ("confidence", "probab")):
        value = 0.9 if hi is None or hi <= 1 else lo + 0.9 * (hi - lo)
    elif lo is not None and hi is not None:
        value = lo + (hi - lo) / 2
    elif "amount" in n or "price" in n or "cost" in n:
        value = round(ctx.rng.choice([10.0, 12.5, 15.0, 8.0]), 2)
    elif "day" in n:
        value = 3
    elif lo is not None:
        value = lo + 5
    elif hi is not None:
        value = hi - 1 if hi > 1 else hi / 2
    else:
        value = 3 if typ == "integer" else 10.0
    if "exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"]:
        value = schema["exclusiveMinimum"] + 1
    if "exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"]:
        value = schema["exclusiveMaximum"] - 1
    return int(round(value)) if typ == "integer" else round(float(value), 2)


def _pick(items: list[str], index: int):
    return items[index % len(items)] if items else None


def _gen_string(schema: dict, name: str, ctx: Ctx, index: int) -> str:
    n = name.lower()
    fmt = schema.get("format", "")
    if fmt == "date" or "date" in n:
        return "2026-03-03"
    if fmt == "date-time" or n.endswith("_at") or n == "timestamp":
        return "2026-03-03T10:00:00Z"
    if fmt == "email" or "email" in n:
        return "user@example.com"
    if "phone" in n:
        return "555-0142"
    if n in ("chunk_id", "agent", "source_id", "doc_id") and ctx.bracket_ids:
        return _pick(ctx.bracket_ids, index)
    if n == "quote" and ctx.blocks:
        return " ".join(_pick(ctx.blocks, index).split()[:5])
    if n.endswith("_id") or n.endswith("_number") or n in ("id", "sku"):
        return _pick(ctx.ids, index) or f"ID-{100 + index}"
    if n in ("city", "location", "name", "customer", "holder", "claimant_name"):
        if n in ("city", "location") and ctx.proper:
            return _pick(ctx.proper, index)
        return "Priya Sharma" if "name" in n or n == "holder" else "Pune"
    if n in ("expression",):
        return "31 - 14"
    if n in ("sql", "query"):
        return "SELECT 1"
    if n == "tier":
        return "gold"
    if "pattern" in schema:
        return "POL-123456"
    topic = " ".join(ctx.last_user.split()[:8]) or "your request"
    phrases = {
        "answer": f"Mock answer to: {topic}",
        "final_answer": "5 cents",
        "reasoning": "Mock reasoning: the facts were checked step by step.",
        "rationale": "Mock rationale based on the provided information.",
        "thought": "I need more information, so I will call a tool.",
    }
    if n in phrases:
        return phrases[n]
    if n in ("answer", "text", "description", "comment", "notes", "summary"):
        return f"Mock {n} about {topic}"
    return f"mock {n or 'text'} {index + 1}"


# ---------------------------------------------------------------- chat
def _usage(req: dict, completion_text: str) -> dict:
    prompt = _tokens(json.dumps(req.get("messages", req.get("input", ""))))
    completion = _tokens(completion_text)
    return {"prompt_tokens": prompt, "completion_tokens": completion,
            "total_tokens": prompt + completion}


def _plain_text(req: dict, ctx: Ctx) -> str:
    msgs = req.get("messages", [])
    tool_results = [_text_of(m.get("content")) for m in msgs if m.get("role") == "tool"]
    if tool_results:
        return ("Mock answer based on the tool results: "
                + " | ".join(r[:200] for r in tool_results[-3:]))
    topic = " ".join(ctx.last_user.split()[:12])
    return f"This is a mock reply from {req.get('model', 'model')} about: {topic}"


def _tool_calls(req: dict, ctx: Ctx) -> list[dict]:
    tools = [t for t in req.get("tools", []) if t.get("type") == "function"]
    if req.get("parallel_tool_calls") is not True:
        tools = tools[:1]
    calls = []
    for t in tools:
        fn = t["function"]
        params = fn.get("parameters") or {"type": "object", "properties": {}}
        args = gen(params, params, ctx)
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": fn["name"], "arguments": json.dumps(args)}})
    return calls


def _wants_tool(req: dict) -> bool:
    if not req.get("tools") or req.get("tool_choice") == "none":
        return False
    return not any(m.get("role") == "tool" for m in req.get("messages", []))


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    req = await request.json()
    if os.getenv("MOCKOAI_LOG"):
        print(json.dumps(req)[:3000], flush=True)
    ctx = Ctx(req.get("messages", []))
    content, tool_calls = None, None
    if _wants_tool(req):
        tool_calls = _tool_calls(req, ctx)
    else:
        fmt = req.get("response_format") or {}
        if fmt.get("type") == "json_schema":
            schema = fmt["json_schema"].get("schema", {})
            content = json.dumps(gen(schema, schema, ctx))
        elif fmt.get("type") == "json_object":
            content = json.dumps({"result": _plain_text(req, ctx)})
        else:
            content = _plain_text(req, ctx)
    finish = "tool_calls" if tool_calls else "stop"
    cap = req.get("max_completion_tokens") or req.get("max_tokens")
    if content and cap and _tokens(content) > cap:  # simulate hitting the cap
        content, finish = content[: max(1, cap * 4)], "length"
    usage = _usage(req, (content or "") + json.dumps(tool_calls or []))
    cid, created, model = f"chatcmpl-{uuid.uuid4().hex}", int(time.time()), \
        req.get("model", "mock")
    if req.get("stream"):
        return StreamingResponse(
            _stream(cid, created, model, content, tool_calls, finish, usage, req),
            media_type="text/event-stream")
    message = {"role": "assistant", "content": content, "refusal": None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return JSONResponse({
        "id": cid, "object": "chat.completion", "created": created, "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish,
                     "logprobs": None}],
        "usage": usage})


def _stream(cid, created, model, content, tool_calls, finish, usage, req):
    def chunk(delta, finish_reason=None, choices=True, with_usage=False):
        body = {"id": cid, "object": "chat.completion.chunk", "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta,
                             "finish_reason": finish_reason}] if choices else []}
        if with_usage:
            body["usage"] = usage
        return f"data: {json.dumps(body)}\n\n"

    yield chunk({"role": "assistant", "content": ""})
    if tool_calls:
        for i, tc in enumerate(tool_calls):
            yield chunk({"tool_calls": [{"index": i, **tc}]})
    else:
        for piece in re.findall(r"\S+\s*", content or ""):
            yield chunk({"content": piece})
    yield chunk({}, finish_reason=finish)
    if (req.get("stream_options") or {}).get("include_usage"):
        yield chunk(None, choices=False, with_usage=True)
    yield "data: [DONE]\n\n"


# ---------------------------------------------------------------- embeddings
def _vec(seed_text: str) -> np.ndarray:
    return np.random.default_rng(_seed("emb", seed_text)).standard_normal(DIMS)


def embed_text(text: str) -> np.ndarray:
    words = re.findall(r"[a-z0-9]+", text.lower())
    v = 0.5 * _vec("__text__" + text)  # unique part for every input
    for w in words:
        if w not in STOP:
            v = v + _vec(w)
    return (v / (np.linalg.norm(v) or 1.0)).astype(np.float32)


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    req = await request.json()
    inputs = req.get("input", [])
    if isinstance(inputs, str):
        inputs = [inputs]
    data = []
    for i, text in enumerate(inputs):
        v = embed_text(str(text))
        if req.get("dimensions"):
            v = v[: int(req["dimensions"])]
            v = v / (np.linalg.norm(v) or 1.0)
        if req.get("encoding_format") == "base64":
            emb = base64.b64encode(v.astype("<f4").tobytes()).decode()
        else:
            emb = [float(x) for x in v]
        data.append({"object": "embedding", "index": i, "embedding": emb})
    tokens = sum(_tokens(str(t)) for t in inputs)
    return {"object": "list", "data": data, "model": req.get("model", "mock"),
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}


# ---------------------------------------------------------------- responses
@app.post("/v1/responses")
async def responses(request: Request):
    req = await request.json()
    inp = req.get("input", "")
    text_in = inp if isinstance(inp, str) else json.dumps(inp)
    text = f"This is a mock response about: {' '.join(text_in.split()[:12])}"
    in_tok, out_tok = _tokens(text_in), _tokens(text)
    return {
        "id": f"resp_{uuid.uuid4().hex}", "object": "response",
        "created_at": int(time.time()), "status": "completed",
        "model": req.get("model", "mock"), "error": None,
        "incomplete_details": None, "instructions": req.get("instructions"),
        "output": [{"type": "message", "id": f"msg_{uuid.uuid4().hex}",
                    "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": text,
                                 "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        "usage": {"input_tokens": in_tok, "output_tokens": out_tok,
                  "total_tokens": in_tok + out_tok,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}}}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "mock", "object": "model",
                                        "created": 0, "owned_by": "mockoai"}]}


if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("MOCKOAI_HOST", "127.0.0.1"),
                port=int(os.getenv("MOCKOAI_PORT", "8765")), log_level="warning")
