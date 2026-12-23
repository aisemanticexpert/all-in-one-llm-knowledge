"""Append-only audit trail: one JSON line per agent action.

Each line answers: who acted, what they did, on which inputs (as a hash), what
came out, which model and which prompt version produced it. Every line also
carries the hash of the line before it, so a line edited or deleted later
breaks the chain and `verify()` says where.

The file is opened in append mode only. Nothing in the app rewrites it.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from portfolio_app.models import AuditEvent

GENESIS = "0" * 64


def digest(obj) -> str:
    """sha256 of the canonical JSON form: same content, same hash, whatever the key order."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path, run_id: str):
        self.path, self.run_id = Path(path), run_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lines = self.path.read_text().splitlines() if self.path.exists() else []
        self.seq = len(lines)
        self.prev = hashlib.sha256(lines[-1].encode()).hexdigest() if lines else GENESIS

    def record(self, agent: str, action: str, inputs, outputs: dict, model: str = "code",
               prompt_version: str = "-") -> AuditEvent:
        self.seq += 1
        ev = AuditEvent(seq=self.seq, ts=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        run_id=self.run_id, agent=agent, action=action, inputs_hash=digest(inputs),
                        outputs=outputs, model=model, prompt_version=prompt_version, prev_hash=self.prev)
        line = json.dumps(ev.model_dump(), sort_keys=True, default=str)
        with self.path.open("a") as f:           # "a" = append: earlier lines are never touched
            f.write(line + "\n")
        self.prev = hashlib.sha256(line.encode()).hexdigest()
        return ev


def verify(path: str | Path) -> tuple[bool, str]:
    """Walk the chain. Returns (ok, message)."""
    prev = GENESIS
    lines = Path(path).read_text().splitlines()
    for n, line in enumerate(lines, 1):
        ev = json.loads(line)
        if ev["prev_hash"] != prev:
            return False, f"chain broken at line {n}: the line before it was changed or removed"
        prev = hashlib.sha256(line.encode()).hexdigest()
    return True, f"{len(lines)} events, chain intact"
