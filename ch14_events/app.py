# file: ch14_events/app.py
"""Project 8: webhook -> queue -> worker that runs an LLM support workflow."""
import hashlib
import hmac
import json
import logging
import os
import queue
import random
import sqlite3
import threading
import time
from contextlib import asynccontextmanager, closing
from typing import Literal

import openai
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, ValidationError

from llm import client, chat, CHEAP_MODEL, MODEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("events")
# dev only: in production, fail if unset
SECRET = os.getenv("WEBHOOK_SECRET", "dev-secret").encode()
DB_PATH, MAX_ATTEMPTS = "events.db", 3
jobs: queue.Queue[str] = queue.Queue()   # in-process stand-in for SQS/Kafka

def db(sql: str, args: tuple = ()) -> list:
    with closing(sqlite3.connect(DB_PATH)) as con, con:   # close + commit
        return con.execute(sql, args).fetchall()

# ---------- the workflow: classify -> draft reply -> route ----------
class Ticket(BaseModel):
    ticket_id: str
    customer: str
    subject: str
    body: str
    simulate_failures: int = 0             # demo only: make the helpdesk flaky

class Triage(BaseModel):
    category: Literal["billing", "technical", "account", "other"]
    priority: Literal["low", "normal", "urgent"]

class TransientError(Exception):      # may succeed if we try again later
    pass

HELPDESK_CALLS: dict[str, int] = {}
TEAMS = {"billing": "finance-desk", "technical": "tier2-eng",
         "account": "account-care", "other": "general-queue"}

def post_to_helpdesk(t: Ticket, team: str, draft: str) -> str:   # mock API
    n = HELPDESK_CALLS[t.ticket_id] = HELPDESK_CALLS.get(t.ticket_id, 0) + 1
    if n <= t.simulate_failures:
        raise TransientError("helpdesk returned 503")
    return f"{t.ticket_id} -> {team} (draft {len(draft)} chars)"

def on_ticket_created(data: dict) -> dict:
    t = Ticket.model_validate(data)        # poison payloads fail here
    triage = client.chat.completions.parse(
        model=CHEAP_MODEL, response_format=Triage,
        messages=[{"role": "user", "content": f"Triage this support ticket:\n"
                   f"{t.subject}\n{t.body}"}]).choices[0].message.parsed
    draft = chat(f"Draft a short, polite reply to {t.customer} about:\n"
                 f"{t.body}\nDo not promise refunds or dates.", model=MODEL)
    team = "on-call" if triage.priority == "urgent" else TEAMS[triage.category]
    return {"triage": triage.model_dump(),
            "routed": post_to_helpdesk(t, team, draft)}

WORKFLOWS = {"ticket.created": on_ticket_created}
RETRYABLE = (TransientError, openai.RateLimitError, openai.APIConnectionError,
             openai.APITimeoutError, openai.InternalServerError)

# ---------- worker: idempotency, retries, dead letters ----------
def backoff(attempt: int, base: float = 0.5, cap: float = 30.0) -> float:
    return random.uniform(0, min(cap, base * 2 ** attempt))   # full jitter

def dead_letter(event_id: str, err: Exception) -> None:
    error = f"{type(err).__name__}: {str(err).splitlines()[0]}"
    db("UPDATE events SET status = 'dead', last_error = ? WHERE id = ?",
       (error, event_id))
    db("INSERT OR REPLACE INTO dead_letter VALUES (?, ?, ?)",
       (event_id, error, time.time()))
    log.error("dead-lettered %s: %s", event_id, error)

def process(event_id: str) -> None:
    etype, payload, status, attempts = db(
        "SELECT type, payload, status, attempts FROM events WHERE id = ?",
        (event_id,))[0]
    if status in ("done", "dead"):          # already handled: do nothing
        return
    attempts += 1
    db("UPDATE events SET status = 'processing', attempts = ? WHERE id = ?",
       (attempts, event_id))
    try:
        if etype not in WORKFLOWS:
            raise ValueError(f"no workflow for event type {etype!r}")
        result = WORKFLOWS[etype](json.loads(payload))
        db("UPDATE events SET status = 'done', result = ? WHERE id = ?",
           (json.dumps(result), event_id))
        log.info("done %s (attempt %d)", event_id, attempts)
    except RETRYABLE as e:
        if attempts >= MAX_ATTEMPTS:
            return dead_letter(event_id, e)
        delay = backoff(attempts)
        db("UPDATE events SET status = 'retrying', last_error = ? WHERE id = ?",
           (repr(e), event_id))
        log.warning("%s failed (%r); retry in %.1fs", event_id, e, delay)
        threading.Timer(delay, jobs.put, args=[event_id]).start()
    except Exception as e:                  # bad data, bugs: retrying won't help
        dead_letter(event_id, e)

def worker() -> None:
    while True:
        event_id = jobs.get()
        try:
            process(event_id)
        except Exception:
            log.exception("worker crashed on %s", event_id)

# ---------- the web layer ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    db("""CREATE TABLE IF NOT EXISTS events (id TEXT PRIMARY KEY, type TEXT,
          payload TEXT, status TEXT, attempts INT DEFAULT 0, last_error TEXT,
          result TEXT, received REAL)""")
    db("""CREATE TABLE IF NOT EXISTS dead_letter (event_id TEXT PRIMARY KEY,
          error TEXT, failed_at REAL)""")
    for (event_id,) in db("SELECT id FROM events WHERE status IN "
                          "('queued', 'processing', 'retrying')"):
        jobs.put(event_id)                 # recover work after a crash
    threading.Thread(target=worker, daemon=True).start()
    yield

app = FastAPI(lifespan=lifespan)

class Event(BaseModel):
    id: str
    type: str
    data: dict

def valid_signature(body: bytes, timestamp: str, signature: str) -> bool:
    if not timestamp.isdigit() or abs(time.time() - int(timestamp)) > 300:
        return False                       # missing or stale: maybe a replay
    signed = timestamp.encode() + b"." + body
    expected = hmac.new(SECRET, signed, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)

@app.post("/webhook", status_code=202)
async def webhook(request: Request, x_timestamp: str = Header(""),
                  x_signature: str = Header("")):
    body = await request.body()            # verify the RAW bytes, then parse
    if not valid_signature(body, x_timestamp, x_signature):
        raise HTTPException(401, "invalid signature")
    try:
        event = Event.model_validate_json(body)
    except ValidationError:
        raise HTTPException(422, "malformed event envelope")
    new = db("INSERT OR IGNORE INTO events (id, type, payload, status, "
             "received) VALUES (?, ?, ?, 'queued', ?) RETURNING id",
             (event.id, event.type, json.dumps(event.data), time.time()))
    if not new:
        return {"id": event.id, "status": "duplicate ignored"}
    jobs.put(event.id)
    return {"id": event.id, "status": "queued"}

@app.get("/events/{event_id}")
def get_event(event_id: str):
    rows = db("SELECT status, attempts, last_error, result FROM events "
              "WHERE id = ?", (event_id,))
    if not rows:
        raise HTTPException(404, "unknown event")
    return dict(zip(("status", "attempts", "last_error", "result"), rows[0]))

@app.get("/dead-letters")
def list_dead_letters():
    return db("SELECT event_id, error FROM dead_letter")

@app.post("/dead-letters/{event_id}/replay")
def replay(event_id: str):                 # after you fixed the root cause
    db("DELETE FROM dead_letter WHERE event_id = ?", (event_id,))
    db("UPDATE events SET status = 'queued', attempts = 0 WHERE id = ?",
       (event_id,))
    jobs.put(event_id)
    return {"id": event_id, "status": "replayed"}
