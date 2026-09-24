# file: ch17_production/observability.py
"""Tracing, cost, dashboards, loop detection and alerting - from scratch."""
import json
import logging
import math
import threading
import time
import urllib.request
import uuid
from collections import defaultdict
from contextlib import contextmanager

from llm import client

log = logging.getLogger("obs")
# USD per 1M tokens (input, output) - as of September 2026, check the pricing page
PRICES = {"gpt-5.4-nano": (0.20, 1.25), "gpt-5.4-mini": (0.75, 4.50),
          "gpt-6-sol": (2.00, 10.00)}


class Tracer:
    """Writes OpenTelemetry-style spans as JSON lines."""

    def __init__(self, path: str = "traces.jsonl"):
        self.path, self._local, self._lock = path, threading.local(), threading.Lock()

    @contextmanager
    def span(self, name: str, **attributes):
        stack = self._local.__dict__.setdefault("stack", [])
        parent = stack[-1] if stack else None
        span = {"trace_id": parent["trace_id"] if parent else uuid.uuid4().hex,
                "span_id": uuid.uuid4().hex[:16],
                "parent_id": parent["span_id"] if parent else None,
                "name": name, "start": time.time(), "status": "OK",
                "attributes": dict(attributes)}
        stack.append(span)
        try:
            yield span
        except Exception as err:
            span["status"] = "ERROR"
            span["attributes"]["error"] = repr(err)
            raise
        finally:
            stack.pop()
            span["duration_ms"] = round((time.time() - span["start"]) * 1000, 1)
            self._write(span)

    def _write(self, span: dict) -> None:
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(span) + "\n")


def cost_usd(model: str, tokens_in: int, tokens_out: int) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return (tokens_in * price_in + tokens_out * price_out) / 1_000_000


def traced_chat(tracer: Tracer, **kwargs):
    """chat.completions.create wrapped in a span with model/tokens/cost."""
    with tracer.span("llm.chat", **{"gen_ai.request.model": kwargs["model"]}) as s:
        resp = client.chat.completions.create(**kwargs)
        u = resp.usage
        s["attributes"].update({
            "gen_ai.usage.input_tokens": u.prompt_tokens,
            "gen_ai.usage.output_tokens": u.completion_tokens,
            "cost_usd": cost_usd(kwargs["model"], u.prompt_tokens,
                                 u.completion_tokens)})
        return resp


class AgentLoopError(RuntimeError):
    pass


class LoopGuard:
    """Stops an agent that repeats itself or runs too long."""

    def __init__(self, max_steps: int = 6, max_repeats: int = 2):
        self.max_steps, self.max_repeats = max_steps, max_repeats
        self.steps, self.seen = 0, defaultdict(int)

    def check(self, tool: str, args: str) -> None:
        self.steps += 1
        self.seen[(tool, args)] += 1
        if self.seen[(tool, args)] > self.max_repeats:
            raise AgentLoopError(f"loop: {tool}({args}) repeated")
        if self.steps > self.max_steps:
            raise AgentLoopError(f"step limit {self.max_steps} exceeded")


class LogNotifier:
    def send(self, title: str, detail: str) -> None:
        log.warning("ALERT %s | %s", title, detail)


class SlackNotifier:
    """Posts to a Slack incoming webhook; prints instead if no URL is set."""

    def __init__(self, webhook_url: str | None = None):
        self.url = webhook_url

    def send(self, title: str, detail: str) -> None:
        body = json.dumps({"text": f"*{title}*\n{detail}"}).encode()
        if not self.url:
            print(f"[slack stub] would POST {body.decode()}")
            return
        req = urllib.request.Request(
            self.url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=5)


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile: good enough for dashboards."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered) / 100) - 1)]


def request_stats(path: str) -> dict[str, dict]:
    """Aggregate spans into per-version request metrics."""
    spans = [json.loads(line) for line in open(path, encoding="utf-8")]
    cost_by_trace = defaultdict(float)
    for s in spans:
        cost_by_trace[s["trace_id"]] += s["attributes"].get("cost_usd", 0.0)
    groups = defaultdict(list)
    for s in spans:
        if s["parent_id"] is None:  # root span = one user request
            groups[s["attributes"].get("version", "?")].append(s)
    stats = {}
    for version, roots in groups.items():
        lat = [r["duration_ms"] for r in roots]
        costs = [cost_by_trace[r["trace_id"]] for r in roots]
        quality = [r["attributes"].get("quality", 0) for r in roots]
        stats[version] = {
            "requests": len(roots),
            "error_rate": sum(r["status"] == "ERROR" for r in roots) / len(roots),
            "p50_ms": percentile(lat, 50), "p95_ms": percentile(lat, 95),
            "cost_per_req": sum(costs) / len(roots),
            "quality": sum(quality) / len(roots)}
    return stats


def print_dashboard(stats: dict[str, dict]) -> None:
    print(f"\n{'version':<8}{'reqs':>5}{'err%':>7}{'p50 ms':>9}{'p95 ms':>9}"
          f"{'$/req':>10}{'quality':>9}")
    for v, s in sorted(stats.items()):
        print(f"{v:<8}{s['requests']:>5}{s['error_rate'] * 100:>6.0f}%"
              f"{s['p50_ms']:>9.0f}{s['p95_ms']:>9.0f}{s['cost_per_req']:>10.5f}"
              f"{s['quality']:>9.2f}")


def check_alerts(stats: dict, notifiers: list, max_error_rate: float = 0.10,
                 max_cost_per_req: float = 0.01) -> None:
    """Threshold alerts on error rate and cost per request."""
    for version, s in stats.items():
        if s["error_rate"] > max_error_rate:
            for n in notifiers:
                n.send(f"High error rate on {version}",
                       f"{s['error_rate']:.0%} > {max_error_rate:.0%}")
        if s["cost_per_req"] > max_cost_per_req:
            for n in notifiers:
                n.send(f"Cost spike on {version}",
                       f"${s['cost_per_req']:.4f}/request")
