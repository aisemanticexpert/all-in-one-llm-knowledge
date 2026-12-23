"""One small LLM client used by every chapter.

Offline by default: MockLLM gives deterministic answers so every demo runs
without a GPU, an API key or internet. Point it at a real model with env vars:

    LLM_PROVIDER=openai     OPENAI_API_KEY=...     LLM_MODEL=<any current OpenAI chat model>
    LLM_PROVIDER=anthropic  ANTHROPIC_API_KEY=...  LLM_MODEL=<any current Claude model id>
    LLM_PROVIDER=ollama     LLM_MODEL=llama3.2      (local, free)
Model names change every few months, so none is hard-coded for the cloud APIs.
    LLM_PROVIDER=openai_compat LLM_BASE_URL=http://localhost:8000/v1  (vLLM, LiteLLM...)
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]  # {"role": "system"|"user"|"assistant"|"tool", "content": str}


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[dict] = field(default_factory=list)  # [{"name":..., "arguments": {...}}]
    usage: dict = field(default_factory=dict)
    model: str = ""


class BaseLLM:
    name = "base"

    def chat(self, messages: list[Message], tools: list[dict] | None = None,
             temperature: float = 0.0, max_tokens: int = 512,
             json_schema: dict | None = None) -> LLMResponse:
        raise NotImplementedError

    def complete(self, prompt: str, **kw) -> str:
        return self.chat([{"role": "user", "content": prompt}], **kw).text


class MockLLM(BaseLLM):
    """A tiny rule-based stand-in for a real model.

    It is NOT intelligent. It only exists so the plumbing (prompts, tools,
    agents, RAG, gateways) can be run and inspected offline. Rules:
      * a system/user message containing 'Return JSON' gets a JSON reply built
        from the schema's property names;
      * if tools are offered and the question mentions a tool's keyword, it
        emits a tool call;
      * if the prompt contains 'Context:' it answers by quoting the context
        sentence that overlaps most with the question (a crude 'grounded' answer).
    """
    name = "mock"

    def __init__(self, rules: dict[str, str] | None = None):
        self.rules = rules or {}

    @staticmethod
    def _words(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", s.lower()))

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512, json_schema=None):
        last_user = next((m["content"] for m in reversed(messages) if m["role"] in ("user", "tool")), "")
        full = "\n".join(str(m["content"]) for m in messages)
        usage = {"prompt_tokens": len(full.split()), "completion_tokens": 0}
        for key, reply in self.rules.items():          # 1. custom rules
            if key.lower() in last_user.lower():
                return LLMResponse(reply, usage=usage, model=self.name)
        if json_schema is not None or "return json" in full.lower():   # 2. structured output
            props = (json_schema or {}).get("properties", {"answer": {}})
            out = {k: self._fill(k, v, last_user) for k, v in props.items()}
            return LLMResponse(json.dumps(out), usage=usage, model=self.name)
        if tools and messages[-1]["role"] == "user":    # 3. tool calling
            q = self._words(last_user)
            for t in tools:
                kws = self._words(t["name"].replace("_", " ") + " " + t.get("description", ""))
                if len(q & kws) >= 2:
                    args = {p: self._guess_arg(p, last_user) for p in t.get("parameters", {}).get("properties", {})}
                    return LLMResponse("", tool_calls=[{"name": t["name"], "arguments": args}],
                                       usage=usage, model=self.name)
        if "Context:" in full:                           # 4. grounded answer
            ctx = full.split("Context:", 1)[1]
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n", ctx) if len(s.strip()) > 20]
            q = self._words(last_user.split("Context:")[0] if "Question:" not in last_user
                            else last_user.split("Question:")[-1])
            if sents:
                best = max(sents, key=lambda s: len(q & self._words(s)))
                if len(q & self._words(best)) >= 2:
                    return LLMResponse(best, usage=usage, model=self.name)
            return LLMResponse("I don't know based on the provided context.", usage=usage, model=self.name)
        if messages[-1]["role"] == "tool":
            return LLMResponse(f"Result: {last_user}", usage=usage, model=self.name)
        return LLMResponse(f"(mock) You asked: {last_user[:120]}", usage=usage, model=self.name)

    def _fill(self, key, spec, text):
        enum = spec.get("enum") if isinstance(spec, dict) else None
        if enum:
            words = self._words(text)
            return max(enum, key=lambda e: len(words & self._words(str(e))))
        t = spec.get("type") if isinstance(spec, dict) else None
        if t in ("number", "integer"):
            nums = re.findall(r"\d+(?:\.\d+)?", text)
            return float(nums[0]) if nums else 0
        if t == "boolean":
            return True
        if t == "array":
            return []
        return text[:80]

    @staticmethod
    def _guess_arg(param, text):
        nums = re.findall(r"\d+(?:\.\d+)?", text)
        if any(k in param for k in ("amount", "num", "count", "a", "b", "x", "y")) and nums:
            return float(nums.pop(0))
        caps = re.findall(r"\b[A-Z]{2,}-?\d*\b", text)
        return caps[0] if caps else text


class OpenAICompatLLM(BaseLLM):
    """Any server that speaks the OpenAI chat-completions API:
    OpenAI, vLLM, SGLang, LiteLLM proxy, Ollama (/v1), Together, Groq..."""
    name = "openai_compat"

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key: str | None = None):
        import httpx
        self.model, self.base_url = model, base_url.rstrip("/")
        self.http = httpx.Client(timeout=120, headers={"Authorization": f"Bearer {api_key or 'none'}"})

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512, json_schema=None):
        body: dict[str, Any] = {"model": self.model, "messages": messages,
                                "temperature": temperature, "max_tokens": max_tokens}
        if tools:
            body["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t.get("description", ""),
                "parameters": t.get("parameters", {"type": "object", "properties": {}})}} for t in tools]
        if json_schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "out", "schema": json_schema}}
        r = self.http.post(f"{self.base_url}/chat/completions", json=body)
        r.raise_for_status()
        d = r.json()
        msg = d["choices"][0]["message"]
        calls = [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"] or "{}")}
                 for c in msg.get("tool_calls") or []]
        return LLMResponse(msg.get("content") or "", calls, d.get("usage", {}), self.model)


class AnthropicLLM(BaseLLM):
    name = "anthropic"

    def __init__(self, model: str, api_key: str | None = None):
        import httpx
        self.model = model
        self.http = httpx.Client(timeout=120, headers={
            "x-api-key": api_key or os.environ.get("ANTHROPIC_API_KEY", ""),
            "anthropic-version": "2023-06-01", "content-type": "application/json"})

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512, json_schema=None):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [{"role": "user" if m["role"] == "tool" else m["role"], "content": m["content"]}
                for m in messages if m["role"] != "system"]
        body: dict[str, Any] = {"model": self.model, "max_tokens": max_tokens,
                                "temperature": temperature, "messages": msgs}
        if system:
            body["system"] = system
        if tools:
            body["tools"] = [{"name": t["name"], "description": t.get("description", ""),
                              "input_schema": t.get("parameters", {"type": "object", "properties": {}})}
                             for t in tools]
        r = self.http.post("https://api.anthropic.com/v1/messages", json=body)
        r.raise_for_status()
        d = r.json()
        text = "".join(b.get("text", "") for b in d["content"] if b["type"] == "text")
        calls = [{"name": b["name"], "arguments": b["input"]} for b in d["content"] if b["type"] == "tool_use"]
        return LLMResponse(text, calls, d.get("usage", {}), self.model)


def get_llm(provider: str | None = None, model: str | None = None) -> BaseLLM:
    provider = (provider or os.environ.get("LLM_PROVIDER", "mock")).lower()
    model = model or os.environ.get("LLM_MODEL", "")
    if provider in ("openai", "anthropic") and not model:
        raise SystemExit(f"Set LLM_MODEL to a current {provider} model id (see the provider's model list).")
    if provider == "openai":
        return OpenAICompatLLM(model, api_key=os.environ.get("OPENAI_API_KEY"))
    if provider == "anthropic":
        return AnthropicLLM(model)
    if provider == "ollama":
        return OpenAICompatLLM(model or "llama3.2", base_url=os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1"))
    if provider == "openai_compat":
        return OpenAICompatLLM(model, base_url=os.environ["LLM_BASE_URL"], api_key=os.environ.get("LLM_API_KEY"))
    return MockLLM()


if __name__ == "__main__":
    llm = get_llm()
    print(llm.name, "->", llm.complete("What is a token?"))
    print(llm.chat([{"role": "user", "content": "Question: what is RAG? Context: RAG means retrieval "
                    "augmented generation, it retrieves documents before answering. Cats sleep a lot."}]).text)
