"""Chapter 23 - A working LLM gateway in ~250 lines.

What it teaches
  An LLM gateway is a reverse proxy that sits between your apps and the
  model providers. Apps call ONE OpenAI-compatible endpoint; the gateway
  decides which real model serves the call and applies the shared rules:

    auth (virtual keys) -> rate limit (token bucket) -> PII redaction
    -> exact-match cache -> router -> fallback chain with retries
    -> cost / latency log (OpenTelemetry-style attributes)

Run it
    cd llm-mastery
    python3 -m chapters.ch23_llm_gateway          # offline demo, in-process
    uvicorn chapters.ch23_llm_gateway:app --port 8080   # real HTTP server

Then any OpenAI client can use it:
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8080/v1", api_key="team-claims")

Real products that do the same job: LiteLLM proxy, Portkey gateway, Kong AI
Gateway, Cloudflare AI Gateway, Azure API Management AI gateway policies.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from common.llm import BaseLLM, LLMResponse, MockLLM, get_llm


# ---------------------------------------------------------------- backends
class FlakyLLM(BaseLLM):
    """Simulates a provider that is down (HTTP 503) - lets us test fallbacks."""
    name = "flaky"

    def chat(self, messages, **kw) -> LLMResponse:
        raise RuntimeError("503 upstream overloaded")


@dataclass
class Backend:
    name: str                 # deployment name, e.g. "strong-primary"
    provider: str             # "openai", "anthropic", "vllm", ... (only a label here)
    llm: BaseLLM
    usd_in_per_1m: float      # price per 1M input tokens
    usd_out_per_1m: float     # price per 1M output tokens
    last_seen: list = field(default_factory=list)   # what the provider received (for the demo)

    def call(self, messages, temperature):
        self.last_seen = messages
        return self.llm.chat(messages, temperature=temperature)


# ---------------------------------------------------------------- policies
class TokenBucket:
    """Classic rate limiter. `capacity` requests can burst; the bucket then
    refills at `rate` tokens per second. Each request costs 1 token."""

    def __init__(self, capacity: float, rate: float):
        self.capacity, self.rate = capacity, rate
        self.tokens, self.t = capacity, time.monotonic()
        self.lock = threading.Lock()

    def allow(self, cost: float = 1.0) -> bool:
        with self.lock:
            now = time.monotonic()
            self.tokens = min(self.capacity, self.tokens + (now - self.t) * self.rate)
            self.t = now
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False


PII_PATTERNS = {   # order matters: card before phone
    "CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b"),
    "PHONE": re.compile(r"\+?\d{1,2}[ .-]?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b"),
}


def redact(text: str) -> tuple[str, list[str]]:
    """Mask PII BEFORE the prompt leaves your network (OWASP LLM02)."""
    found = []
    for label, rx in PII_PATTERNS.items():
        if rx.search(text):
            found.append(label)
            text = rx.sub(f"[{label}]", text)
    return text, found


HARD_WORDS = {"prove", "derive", "analyze", "analyse", "compare", "design", "explain why",
              "step by step", "legal", "code", "optimize", "trade-off"}


def route_auto(messages) -> str:
    """A toy cost/quality router (the idea behind RouteLLM).
    Real routers are trained classifiers; this one uses two cheap signals:
    prompt length and 'hard task' words."""
    text = " ".join(m["content"] for m in messages).lower()
    hard = sum(w in text for w in HARD_WORDS)
    return "smart" if hard >= 1 or len(text.split()) > 300 else "cheap"


# ---------------------------------------------------------------- gateway
class Gateway:
    def __init__(self, backends: dict[str, Backend], routes: dict[str, list[str]],
                 keys: dict[str, dict], retries: int = 1):
        self.backends, self.routes, self.keys, self.retries = backends, routes, keys, retries
        self.buckets = {k: TokenBucket(v["burst"], v["per_sec"]) for k, v in keys.items()}
        self.spent = {k: 0.0 for k in keys}
        self.cache: dict[str, dict] = {}
        self.log: list[dict] = []

    @staticmethod
    def _cache_key(model, messages, temperature):
        raw = json.dumps([model, messages, temperature], sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def handle(self, api_key: str, body: dict) -> tuple[int, dict, dict]:
        t0 = time.perf_counter()
        trace = {"trace_id": uuid.uuid4().hex[:8], "key": api_key,
                 "gen_ai.operation.name": "chat", "gen_ai.request.model": body.get("model")}

        # 1. auth: virtual keys map a team to its own limits and budget
        if api_key not in self.keys:
            return 401, {"error": {"message": "unknown API key"}}, trace
        policy = self.keys[api_key]
        # 2. rate limit and budget
        if not self.buckets[api_key].allow():
            trace.update(status="rate_limited")
            self.log.append(trace)
            return 429, {"error": {"message": "rate limit exceeded, retry later"}}, trace
        if self.spent[api_key] >= policy["budget_usd"]:
            return 402, {"error": {"message": "budget exhausted"}}, trace

        # 3. PII redaction on every user message
        messages, pii = [], []
        for m in body["messages"]:
            content, found = redact(m["content"]) if m["role"] == "user" else (m["content"], [])
            pii += found
            messages.append({"role": m["role"], "content": content})
        trace["pii_masked"] = sorted(set(pii))

        # 4. exact-match cache (only safe for deterministic calls: temperature 0)
        temperature = float(body.get("temperature", 0.0))
        alias = body.get("model", "auto")
        if alias == "auto":
            alias = route_auto(messages)
            trace["routed_to"] = alias
        ck = self._cache_key(alias, messages, temperature)
        if temperature == 0 and ck in self.cache:
            trace.update(cache="hit", latency_ms=round((time.perf_counter() - t0) * 1000, 2), cost_usd=0.0)
            self.log.append(trace)
            return 200, self.cache[ck], trace

        # 5. route + fallback chain with retries
        if alias not in self.routes or alias not in policy["models"]:
            return 403, {"error": {"message": f"model alias '{alias}' not allowed for this key"}}, trace
        attempts = []
        for name in self.routes[alias]:
            be = self.backends[name]
            for attempt in range(self.retries + 1):
                try:
                    r = be.call(messages, temperature)
                    attempts.append(f"{name}:ok")
                    break
                except Exception as e:                       # noqa: BLE001 - demo
                    attempts.append(f"{name}:{str(e)[:3]}")
                    time.sleep(0.01 * (2 ** attempt))        # exponential backoff
            else:
                continue          # this backend failed every retry -> next in chain
            break
        else:
            trace.update(status="all_backends_failed", attempts=attempts)
            self.log.append(trace)
            return 502, {"error": {"message": "all backends failed"}}, trace

        # 6. usage, cost, log, response in OpenAI format
        p_tok = r.usage.get("prompt_tokens") or len(" ".join(m["content"] for m in messages).split())
        c_tok = r.usage.get("completion_tokens") or len(r.text.split())
        cost = p_tok / 1e6 * be.usd_in_per_1m + c_tok / 1e6 * be.usd_out_per_1m
        self.spent[api_key] += cost
        resp = {"id": "chatcmpl-" + trace["trace_id"], "object": "chat.completion", "model": be.name,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": r.text}}],
                "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok,
                          "total_tokens": p_tok + c_tok}}
        if temperature == 0:
            self.cache[ck] = resp
        trace.update({"gen_ai.provider.name": be.provider, "gen_ai.response.model": be.name,
                      "attempts": attempts, "cache": "miss", "input_tokens": p_tok,
                      "output_tokens": c_tok, "cost_usd": round(cost, 6),
                      "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})
        self.log.append(trace)
        return 200, resp, trace


def default_gateway() -> Gateway:
    real = get_llm()     # MockLLM offline, or your real provider via env vars
    backends = {
        "small-fast": Backend("small-fast", "vllm", real if real.name != "mock" else MockLLM(), 0.10, 0.40),
        "strong-primary": Backend("strong-primary", "provider-a", FlakyLLM(), 3.00, 15.00),
        "strong-backup": Backend("strong-backup", "provider-b", real if real.name != "mock" else MockLLM(), 2.50, 10.00),
    }
    routes = {"cheap": ["small-fast"], "smart": ["strong-primary", "strong-backup"]}
    keys = {"team-claims": {"models": {"cheap", "smart"}, "burst": 3, "per_sec": 0.5, "budget_usd": 5.0},
            "team-intern": {"models": {"cheap"}, "burst": 2, "per_sec": 0.2, "budget_usd": 0.5}}
    return Gateway(backends, routes, keys)


GW = default_gateway()
app = FastAPI(title="Teaching LLM Gateway")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: str = Header(default="")):
    body = await request.json()
    key = authorization.removeprefix("Bearer ").strip()
    status, payload, trace = GW.handle(key, body)
    if status != 200:
        raise HTTPException(status_code=status, detail=payload["error"]["message"])
    return JSONResponse(payload, headers={"x-gateway-backend": payload["model"],
                                          "x-cache": trace.get("cache", "miss"),
                                          "x-trace-id": trace["trace_id"]})


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": a, "object": "model"} for a in [*GW.routes, "auto"]]}


# ---------------------------------------------------------------- demo
def main():
    from fastapi.testclient import TestClient
    global GW
    GW = default_gateway()
    c = TestClient(app)

    def call(key, model, text, temperature=0.0, label=""):
        r = c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                   json={"model": model, "temperature": temperature,
                         "messages": [{"role": "user", "content": text}]})
        tag = r.headers.get("x-gateway-backend", "-"), r.headers.get("x-cache", "-")
        print(f"{label:<28} HTTP {r.status_code}  backend={tag[0]:<15} cache={tag[1]}")
        return r

    print("== 1. normal call, then the identical call again (exact cache)")
    call("team-claims", "cheap", "What is a deductible?", label="first call")
    call("team-claims", "cheap", "What is a deductible?", label="same call again")

    print("\n== 2. 'smart' alias: primary is down (503) -> fallback to backup")
    time.sleep(2.1)
    call("team-claims", "smart", "Compare HO-3 and HO-5 coverage step by step", label="fallback demo")
    print("   attempts:", GW.log[-1]["attempts"])

    print("\n== 3. 'auto' router: easy question -> cheap, hard question -> smart")
    time.sleep(2.1)
    call("team-claims", "auto", "Hello, what are your office hours?", label="easy question")
    print("   routed_to:", GW.log[-1].get("routed_to"))
    time.sleep(2.1)
    call("team-claims", "auto", "Analyze why claim reserves rise in Q4", label="hard question")
    print("   routed_to:", GW.log[-1].get("routed_to"))

    print("\n== 4. PII redaction: what the provider actually receives")
    time.sleep(2.1)
    call("team-claims", "cheap", "My email is ann.lee@mail.com and SSN 123-45-6789, file my claim",
         label="message with PII")
    print("   provider saw:", GW.backends["small-fast"].last_seen[-1]["content"])

    print("\n== 5. rate limit: intern key bursts 4 calls (bucket = 2)")
    for i in range(4):
        call("team-intern", "cheap", f"question number {i}", temperature=0.7, label=f"burst call {i + 1}")

    print("\n== 6. policy: intern key may not use 'smart'; unknown key rejected")
    time.sleep(5.1)
    call("team-intern", "smart", "hi", label="intern asks for smart")
    call("stolen-key", "cheap", "hi", label="unknown key")

    print("\n== request log (OpenTelemetry-style attributes)")
    for t in GW.log:
        print(" ", {k: t[k] for k in ("trace_id", "key", "gen_ai.request.model", "gen_ai.response.model",
                                      "cache", "cost_usd", "latency_ms", "status") if k in t})
    print("\nspend per key (USD):", {k: round(v, 6) for k, v in GW.spent.items()})


if __name__ == "__main__":
    main()
