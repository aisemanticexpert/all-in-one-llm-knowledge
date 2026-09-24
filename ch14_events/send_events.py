# file: ch14_events/send_events.py
"""Pretend to be a helpdesk: send signed webhook events to app.py."""
import hashlib
import hmac
import json
import os
import time

import httpx

URL = os.getenv("APP_URL", "http://127.0.0.1:8000")
# dev only: in production, fail if unset
SECRET = os.getenv("WEBHOOK_SECRET", "dev-secret").encode()

def send(event: dict, secret: bytes = SECRET) -> None:
    body = json.dumps(event).encode()
    ts = str(int(time.time()))
    sig = hmac.new(secret, ts.encode() + b"." + body, hashlib.sha256).hexdigest()
    r = httpx.post(f"{URL}/webhook", content=body,
                   headers={"X-Timestamp": ts, "X-Signature": sig,
                            "Content-Type": "application/json"})
    print(f"sent {event['id']:<8} -> {r.status_code} {r.json()}")

def ticket(n: int, subject: str, body: str, failures: int = 0) -> dict:
    return {"ticket_id": f"T-{n}", "customer": "Priya", "subject": subject,
            "body": body, "simulate_failures": failures}

def wait_until_settled(ids: list[str], timeout: float = 90) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        states = {i: httpx.get(f"{URL}/events/{i}").json() for i in ids}
        if all(s["status"] in ("done", "dead") for s in states.values()):
            break
        time.sleep(1)
    for i, s in states.items():
        print(f"  {i:<8} {s['status']:<5} attempts={s['attempts']}")

if __name__ == "__main__":
    good = {"id": "evt_001", "type": "ticket.created", "data": ticket(
        1, "Charged twice", "My card was charged twice for order 5521.")}
    send(good)
    send(good)                                              # duplicate
    send({"id": "evt_002", "type": "ticket.created", "data": ticket(
        2, "App crashes", "The app crashes on login since today's update. "
        "Our whole team is blocked!", failures=1)})         # one blip
    send({"id": "evt_003", "type": "ticket.created",
          "data": {"ticket_id": "T-3"}})                    # poison message
    send({"id": "evt_004", "type": "ticket.created", "data": ticket(
        4, "Change email", "Please update my login email.", failures=4)})
    send({"id": "evt_005", "type": "invoice.paid", "data": {}})  # no workflow
    send({"id": "evt_006", "type": "ticket.created", "data": {}},
         secret=b"wrong-secret")                            # forged
    ids = ["evt_001", "evt_002", "evt_003", "evt_004", "evt_005"]
    wait_until_settled(ids)
    print("dead letters:", httpx.get(f"{URL}/dead-letters").json())
    print("helpdesk is healthy again - replaying evt_004")
    httpx.post(f"{URL}/dead-letters/evt_004/replay")
    wait_until_settled(["evt_004"])
