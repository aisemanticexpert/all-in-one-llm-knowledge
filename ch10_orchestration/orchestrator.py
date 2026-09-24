# file: ch10_orchestration/orchestrator.py
"""Project 4: routing, permission scoping, parallel tools, conflict handling."""
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel

from llm import client, MODEL
from toolkit import ToolRegistry, resolve_conflicts

log = logging.getLogger("orchestrator")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())
TOOL_TIMEOUT = 2.0  # seconds we wait for a batch of parallel calls
EXECUTOR = ThreadPoolExecutor(max_workers=8)
registry = ToolRegistry()


# ---------- 1. Tools (mocks of real back-office systems) ----------
class SkuArgs(BaseModel):
    sku: str


class OrderArgs(BaseModel):
    order_id: str


class RefundArgs(BaseModel):
    order_id: str
    amount: float


def _ago(**delta) -> str:
    return (datetime.now(timezone.utc) - timedelta(**delta)).isoformat()


@registry.register("pricing:read", "price cost costs sell selling", priority=2)
def erp_price(args: SkuArgs) -> dict:
    """List price of a product from the ERP (updated nightly)."""
    time.sleep(0.8)
    return {"fact": f"price:{args.sku}", "value": 49.99, "as_of": _ago(days=2)}


@registry.register("pricing:read", "price cost costs promo discount", priority=1)
def pricing_service_price(args: SkuArgs) -> dict:
    """Live price of a product from the pricing service (includes promos)."""
    time.sleep(0.6)
    return {"fact": f"price:{args.sku}", "value": 44.99, "as_of": _ago(minutes=5)}


@registry.register("pricing:read", "price competitor competitors market")
def competitor_price_feed(args: SkuArgs) -> dict:
    """Competitor prices for a product (slow third-party feed)."""
    time.sleep(5)  # longer than TOOL_TIMEOUT: will time out
    return {"competitor_low": 42.00}


@registry.register("inventory:read", "stock inventory available warehouse")
def stock_level(args: SkuArgs) -> dict:
    """Units in stock for a product across warehouses."""
    time.sleep(0.7)
    return {"sku": args.sku, "units": 132}


@registry.register("refunds:write", "refund money back return")
def issue_refund(args: RefundArgs) -> dict:
    """Issue a refund for an order. Moves money: restricted."""
    return {"order_id": args.order_id, "refunded": args.amount}


# ---------- 2. Permission scoping, enforced at execution time ----------
ROLE_CAPS = {
    "support_agent": {"inventory:read", "pricing:read", "orders:read"},
    "finance_manager": {"pricing:read", "orders:read", "refunds:write"},
}


def execute(name: str, arguments: str, role: str) -> dict:
    tool = registry.tools.get(name)
    if tool is None:
        return {"error": f"Unknown tool '{name}'"}
    if tool.capability not in ROLE_CAPS.get(role, set()):
        log.warning(json.dumps({"event": "permission_denied", "role": role,
                                "tool": name}))
        return {"error": f"PERMISSION_DENIED: role '{role}' may not use {name}"}
    try:
        result = tool.func(tool.args_model.model_validate_json(arguments))
    except Exception as e:  # bad arguments or a failing tool
        return {"error": f"{type(e).__name__}: {e}"}
    if "fact" in result:
        result.update(source=name, priority=tool.priority)
    return result


# ---------- 3. Parallel execution with a timeout ----------
def run_parallel(tool_calls, role: str) -> dict[str, dict]:
    futures = {EXECUTOR.submit(execute, tc.function.name, tc.function.arguments,
                               role): tc.id for tc in tool_calls}
    done, _ = wait(futures, timeout=TOOL_TIMEOUT)
    results = {}
    for fut, call_id in futures.items():
        if fut in done:
            results[call_id] = fut.result()
        else:
            fut.cancel()  # we stop waiting (a running thread cannot be killed)
            results[call_id] = {"error": f"timed out after {TOOL_TIMEOUT}s"}
    return results


# ---------- 4. The orchestration loop ----------
def handle(request: str, role: str, max_rounds: int = 4) -> str:
    tools = registry.route(request, ROLE_CAPS.get(role, set()))
    log.info("Routed %d/%d tools: %s", len(tools), len(registry.tools),
             [t.name for t in tools])
    extra = {"tools": [t.schema() for t in tools], "parallel_tool_calls": True}
    messages = [{"role": "system", "content": "You are a retail back-office "
                 "assistant. Call independent tools in parallel. If a tool "
                 "result has a conflict_note, follow it."},
                {"role": "user", "content": request}]
    for _ in range(max_rounds):
        resp = client.chat.completions.create(model=MODEL, messages=messages,
                                              **(extra if tools else {}))
        msg = resp.choices[0].message
        if not msg.tool_calls:
            return msg.content or ""
        messages.append(msg)
        start = time.monotonic()
        results = run_parallel(msg.tool_calls, role)
        log.info("Ran %d tool calls in %.1fs", len(results), time.monotonic() - start)
        for note in resolve_conflicts(results):
            log.info(note)
        for tc in msg.tool_calls:
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(results[tc.id])})
    return "Stopped: too many tool rounds."


if __name__ == "__main__":
    @registry.register("orders:read", "order shipping delivery eta")  # at runtime
    def shipping_eta(args: OrderArgs) -> dict:
        """Estimated delivery date for an order."""
        return {"order_id": args.order_id, "eta": "2026-09-27"}

    print(handle("What price do we sell SKU-1042 at, what do competitors charge, "
                 "and how many units are in stock?", role="support_agent"))
    print(execute("issue_refund", '{"order_id": "5531", "amount": 20}',
                  role="support_agent"))  # a smuggled call is still blocked
    registry.unregister("competitor_price_feed")
    print(sorted(registry.tools))
