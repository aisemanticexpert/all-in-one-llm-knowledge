# file: ch10_orchestration/toolkit.py
"""Reusable pieces: a dynamic tool registry and conflict-resolution rules."""
import inspect
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Callable

import openai
from pydantic import BaseModel

FRESHNESS_GAP = timedelta(hours=1)  # newer data wins if it is this much fresher


# ---------- Dynamic tool registry ----------
@dataclass
class Tool:
    name: str
    func: Callable
    args_model: type[BaseModel]
    capability: str       # e.g. "pricing:read"
    keywords: set[str]
    priority: int = 0     # trust level used when sources disagree

    def schema(self) -> dict:
        return openai.pydantic_function_tool(
            self.args_model, name=self.name, description=self.func.__doc__)


class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}

    def register(self, capability: str, keywords: str, priority: int = 0):
        def decorator(func: Callable) -> Callable:
            first_param = next(iter(inspect.signature(func).parameters.values()))
            self.tools[func.__name__] = Tool(
                func.__name__, func, first_param.annotation, capability,
                set(keywords.split()), priority)
            return func
        return decorator

    def unregister(self, name: str) -> None:
        self.tools.pop(name, None)

    def route(self, request: str, allowed: set[str], k: int = 4) -> list[Tool]:
        """Capability filter first, then rank the rest by keyword overlap."""
        words = set(re.findall(r"[a-z]+", request.lower()))
        scored = [(len(words & t.keywords), t) for t in self.tools.values()
                  if t.capability in allowed]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [tool for score, tool in scored if score > 0][:k]


# ---------- Conflict resolution ----------
def pick_winner(facts: list[dict]) -> tuple[dict, str]:
    """Rules in order: majority vote, then freshness, then source priority."""
    value, votes = Counter(f["value"] for f in facts).most_common(1)[0]
    if len(facts) >= 3 and votes > len(facts) / 2:
        return next(f for f in facts if f["value"] == value), "majority vote"
    by_age = sorted(facts, key=lambda f: datetime.fromisoformat(f["as_of"]))
    oldest, newest = by_age[0], by_age[-1]
    gap = (datetime.fromisoformat(newest["as_of"])
           - datetime.fromisoformat(oldest["as_of"]))
    if gap > FRESHNESS_GAP:
        return newest, "freshest data"
    return max(facts, key=lambda f: f["priority"]), "source priority"


def resolve_conflicts(results: dict[str, dict]) -> list[str]:
    """Find facts the sources disagree on, pick a winner, annotate results."""
    groups: dict[str, list[dict]] = {}
    for r in results.values():
        if "fact" in r:
            groups.setdefault(r["fact"], []).append(r)
    notes = []
    for key, facts in groups.items():
        if len({f["value"] for f in facts}) < 2:
            continue  # all sources agree
        winner, rule = pick_winner(facts)
        seen = ", ".join(f"{f['source']}={f['value']}" for f in facts)
        note = (f"CONFLICT on {key}: {seen}. Use {winner['value']} "
                f"({winner['source']}, rule: {rule}) and mention the discrepancy.")
        for f in facts:
            f["conflict_note"] = note  # the model will see this in the result
        notes.append(note)
    return notes
