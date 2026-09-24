# file: ch12_hitl/approval_agent.py
"""Project 6: a refund agent that pauses for human approval when unsure."""
import hashlib
import json
import os
import sqlite3
import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from llm import client, MODEL

DB = sqlite3.connect("refund_desk.db")
DB.executescript("""
CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY, status TEXT, state TEXT, reasons TEXT, created REAL);
CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, actor TEXT, action TEXT,
    why TEXT, before TEXT, after TEXT, prev_hash TEXT, hash TEXT);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
""")

# ---------- mock core-banking system and schemas ----------
TRANSACTIONS = {
    "T100": {"merchant": "StreamCo", "amount": 18.50, "days_ago": 3},
    "T200": {"merchant": "Wrenfield Air", "amount": 950.00, "days_ago": 12},
    "T300": {"merchant": "CornerCo", "amount": 64.20, "days_ago": 140},
}

def issue_refund(txn_id: str, amount: float) -> str:  # irreversible!
    return f"REF-{uuid.uuid4().hex[:6].upper()} ({amount:.2f} for {txn_id})"

class RefundArgs(BaseModel):
    txn_id: str
    amount: float = Field(gt=0)

    @model_validator(mode="after")
    def check_against_ledger(self):
        txn = TRANSACTIONS.get(self.txn_id)  # always check the live ledger
        if txn is None or self.amount > txn["amount"]:
            raise ValueError("unknown transaction or refund > original charge")
        return self

class Proposal(BaseModel):
    action: Literal["issue_refund", "decline"]
    args: RefundArgs
    rationale: str
    confidence: float = Field(description="0.0-1.0: how sure you are")

class HumanDecision(BaseModel):
    reviewer: str
    decision: Literal["approve", "reject", "edit"]
    comment: str = ""
    new_args: RefundArgs | None = None

    @model_validator(mode="after")
    def edit_needs_args(self):
        if self.decision == "edit" and self.new_args is None:
            raise ValueError("an edit must include new_args")
        return self

# ---------- audit trail with a hash chain ----------
FIELDS = ("ts", "actor", "action", "why", "before", "after")

def digest(prev: str, record: dict) -> str:
    payload = prev + json.dumps(record, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()

def audit(actor: str, action: str, why: str, before=None, after=None) -> None:
    last = DB.execute("SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1")
    prev = (last.fetchone() or ["GENESIS"])[0]
    record = dict(zip(FIELDS, (time.time(), actor, action, why,
                               json.dumps(before), json.dumps(after))))
    DB.execute("INSERT INTO audit_log (ts, actor, action, why, before, after, "
               "prev_hash, hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
               (*record.values(), prev, digest(prev, record)))
    DB.commit()

def verify_chain() -> bool:
    prev = "GENESIS"
    for *values, prev_hash, this_hash in DB.execute(
            "SELECT ts, actor, action, why, before, after, prev_hash, hash "
            "FROM audit_log ORDER BY seq"):
        if prev_hash != prev or this_hash != digest(prev, dict(zip(FIELDS, values))):
            return False
        prev = this_hash
    return True

# ---------- 1. propose + detect uncertainty ----------
POLICY = """You are a refund agent at a bank. Policy: refund duplicate or
unauthorised charges in full; refund partial amounts only for proven errors;
decline requests older than 120 days. Be honest about your confidence."""
AUTO_LIMIT, MIN_CONFIDENCE = 200.0, 0.85

def propose(request: str, txn_id: str) -> Proposal:
    txn = {"txn_id": txn_id, **TRANSACTIONS[txn_id]}
    completion = client.chat.completions.parse(
        model=MODEL, response_format=Proposal,
        messages=[{"role": "system", "content": POLICY},
                  {"role": "user", "content": f"{request}\nTransaction: {txn}"}])
    return completion.choices[0].message.parsed

def risk_reasons(p: Proposal) -> list[str]:
    reasons = []
    if p.confidence < MIN_CONFIDENCE:
        reasons.append(f"low confidence ({p.confidence:.2f})")
    if p.action == "issue_refund" and p.args.amount > AUTO_LIMIT:
        reasons.append(f"amount {p.args.amount:.2f} > limit {AUTO_LIMIT:.2f}")
    if TRANSACTIONS[p.args.txn_id]["days_ago"] > 90:
        reasons.append("transaction older than 90 days")
    return reasons

# ---------- 2. execute, pause, resume ----------
def execute(p: Proposal, actor: str) -> str:
    if p.action == "decline":
        audit(actor, "declined", p.rationale, p.args.model_dump())
        return "declined"
    ref = issue_refund(p.args.txn_id, p.args.amount)
    audit(actor, "refund_issued", p.rationale, None, {"ref": ref})
    return ref

def handle(request: str, txn_id: str) -> str:
    p = propose(request, txn_id)
    audit("agent", "proposed", p.rationale, None, p.model_dump())
    reasons = risk_reasons(p)
    if not reasons:
        return "auto: " + execute(p, "agent")
    cp_id = uuid.uuid4().hex[:8]
    DB.execute("INSERT INTO checkpoints VALUES (?, 'pending', ?, ?, ?)",
               (cp_id, p.model_dump_json(), json.dumps(reasons), time.time()))
    DB.commit()
    audit("agent", "paused", "; ".join(reasons), None, {"checkpoint": cp_id})
    return f"paused -> checkpoint {cp_id}"

def resume(cp_id: str, raw_decision: dict) -> str:
    decision = HumanDecision.model_validate(raw_decision)  # may raise
    row = DB.execute("SELECT state FROM checkpoints WHERE id = ?", (cp_id,))
    p = Proposal.model_validate_json(row.fetchone()[0])
    before = p.args.model_dump()
    if decision.decision == "edit":  # re-check against the ledger *now*
        p.args = RefundArgs.model_validate(decision.new_args.model_dump())
    claimed = DB.execute("UPDATE checkpoints SET status = ? WHERE id = ? AND "
                         "status = 'pending'", (decision.decision, cp_id))
    DB.commit()
    if claimed.rowcount == 0:  # another reviewer got there first
        return f"checkpoint {cp_id} was already handled"
    audit(decision.reviewer, f"human_{decision.decision}", decision.comment,
          before, p.args.model_dump())
    return "rejected" if decision.decision == "reject" else execute(
        p, decision.reviewer)

def ask_human(cp_id: str) -> dict:
    state, reasons = DB.execute("SELECT state, reasons FROM checkpoints WHERE "
                                "id = ?", (cp_id,)).fetchone()
    print(f"\nAPPROVAL NEEDED [{cp_id}] because {reasons}\n{state}")
    raw = {"reviewer": os.getenv("USER", "reviewer"),
           "decision": input("approve / reject / edit? ").strip().lower(),
           "comment": input("comment: ")}
    if raw["decision"] == "edit":
        raw["new_args"] = {"txn_id": json.loads(state)["args"]["txn_id"],
                           "amount": input("new amount: ")}
    return raw

if __name__ == "__main__":
    for text, txn_id in [
            ("I was charged twice for StreamCo this month.", "T100"),
            ("My flight was cancelled; please refund the ticket.", "T200"),
            ("I don't recognise this CornerCo charge.", "T300")]:
        print(f"{txn_id}: {handle(text, txn_id)}")
    # Later (minutes or days, maybe another process) a reviewer works the queue.
    pending = DB.execute("SELECT id FROM checkpoints WHERE status = 'pending'")
    for (cp_id,) in pending.fetchall():
        while True:
            try:
                print("result:", resume(cp_id, ask_human(cp_id)))
                break
            except ValidationError as e:
                print("Invalid decision, try again:", e.errors()[0]["msg"])
    print("\nAudit chain intact:", verify_chain())
