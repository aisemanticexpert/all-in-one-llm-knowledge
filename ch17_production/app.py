# file: ch17_production/app.py
"""A traced support agent with canary routing and automatic rollback."""
import hashlib
import json
import logging
import random
from pathlib import Path

from llm import CHEAP_MODEL, MODEL
from observability import (AgentLoopError, LogNotifier, LoopGuard, SlackNotifier,
                           Tracer, check_alerts, print_dashboard,
                           request_stats, traced_chat)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("app")

DEFAULT_REGISTRY = {
    "versions": {
        "v1": {"model": MODEL, "prompt": "You are Brambleway support. Use "
               "lookup_order for order questions. Reply in 2 sentences."},
        "v2": {"model": CHEAP_MODEL, "prompt": "You are Brambleway's friendly "
               "support agent. Check orders with lookup_order. Be brief."}},
    "stable": "v1", "canary": "v2", "canary_percent": 30, "history": []}
ORDERS = {"A100": "shipped", "A101": "delivered", "A102": "processing"}
FAULT_RATE = {"v2": 0.5}   # simulate a bad release: v2's tool call breaks
TOOLS = [{"type": "function", "function": {
    "name": "lookup_order", "description": "Get the status of an order",
    "parameters": {"type": "object", "required": ["order_id"],
                   "properties": {"order_id": {"type": "string"}}}}}]


class Registry:
    """Versioned prompt/model configs + which version gets traffic."""

    def __init__(self, path: str = "registry.json"):
        self.path = Path(path)
        if not self.path.exists():
            self.path.write_text(json.dumps(DEFAULT_REGISTRY, indent=2))
        self.data = json.loads(self.path.read_text())

    def save(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=2))

    def route(self, user_id: str) -> str:
        """Deterministic: the same user always lands in the same bucket."""
        canary = self.data["canary"]
        if not canary:
            return self.data["stable"]
        digest = hashlib.sha256(f"{canary}:{user_id}".encode()).hexdigest()
        bucket = int(digest[:8], 16) % 100          # 0..99
        in_canary = bucket < self.data["canary_percent"]
        return canary if in_canary else self.data["stable"]

    def rollback(self, reason: str) -> None:
        self.data["history"].append(
            {"event": "rollback", "version": self.data["canary"], "reason": reason})
        self.data["canary"], self.data["canary_percent"] = None, 0
        self.save()


def lookup_order(version: str, order_id: str) -> str:
    if random.random() < FAULT_RATE.get(version, 0.0):
        raise TimeoutError("order service timed out")
    return json.dumps({"order_id": order_id,
                       "status": ORDERS.get(order_id.upper(), "not found")})


def quality(answer: str, order_id: str) -> float:
    """Cheap online eval: mentions the real status and stays short."""
    ok_status = ORDERS.get(order_id, "not found") in answer.lower()
    return (0.7 if ok_status else 0.0) + (0.3 if len(answer.split()) < 60 else 0.0)


def handle(user_id: str, order_id: str, reg: Registry, tracer: Tracer) -> str:
    version = reg.route(user_id)
    cfg = reg.data["versions"][version]
    with tracer.span("request", version=version, user_id=user_id) as root:
        guard = LoopGuard(max_steps=4)
        messages = [{"role": "system", "content": cfg["prompt"]},
                    {"role": "user", "content": f"Where is my order {order_id}?"}]
        while True:
            resp = traced_chat(tracer, model=cfg["model"], messages=messages,
                               tools=TOOLS, reasoning_effort="none")
            msg = resp.choices[0].message
            if not msg.tool_calls:
                answer = msg.content or ""
                root["attributes"]["quality"] = quality(answer, order_id)
                return answer
            messages.append(msg)
            for tc in msg.tool_calls:
                guard.check(tc.function.name, tc.function.arguments)
                with tracer.span("tool.lookup_order", args=tc.function.arguments):
                    args = json.loads(tc.function.arguments)
                    result = lookup_order(version, args.get("order_id", ""))
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": result})


def evaluate_canary(reg: Registry, stats: dict, notifiers: list,
                    min_requests: int = 5) -> None:
    canary, stable = reg.data["canary"], reg.data["stable"]
    counts = [stats.get(v, {}).get("requests", 0) for v in (canary, stable)]
    if not canary or min(counts) < min_requests:
        log.info("canary: not enough data yet")
        return
    can, base = stats[canary], stats[stable]
    reasons = []
    if can["error_rate"] > base["error_rate"] + 0.05:
        reasons.append(f"error rate {can['error_rate']:.0%} "
                       f"vs {base['error_rate']:.0%}")
    if can["p95_ms"] > 1.5 * base["p95_ms"]:
        reasons.append(f"p95 {can['p95_ms']:.0f}ms vs {base['p95_ms']:.0f}ms")
    if can["quality"] < base["quality"] - 0.1:
        reasons.append(f"quality {can['quality']:.2f} vs {base['quality']:.2f}")
    if reasons:
        reg.rollback("; ".join(reasons))
        for n in notifiers:
            n.send(f"Rolled back {canary}", "; ".join(reasons))
    else:
        log.info("canary %s healthy - keep ramping", canary)


if __name__ == "__main__":
    random.seed(7)
    for f in ("traces.jsonl", "registry.json"):
        Path(f).unlink(missing_ok=True)       # fresh demo each run
    reg, tracer = Registry(), Tracer()
    notifiers = [LogNotifier(), SlackNotifier(webhook_url=None)]
    for i in range(30):
        user, order = f"user{i}", random.choice(list(ORDERS))
        try:
            handle(user, order, reg, tracer)
        except AgentLoopError as err:
            for n in notifiers:
                n.send("Agent loop detected", f"{user}: {err}")
        except Exception as err:               # the root span recorded it
            log.error("request failed for %s: %r", user, err)
    stats = request_stats("traces.jsonl")
    print_dashboard(stats)
    check_alerts(stats, notifiers)
    evaluate_canary(reg, stats, notifiers)
    print("registry now:", {k: reg.data[k] for k in ("stable", "canary",
                                                    "canary_percent")})
