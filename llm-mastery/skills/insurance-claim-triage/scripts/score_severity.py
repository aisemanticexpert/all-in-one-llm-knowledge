"""Deterministic severity scoring. Skills put steps like this in a script
because code gives the same answer every time and costs no tokens to 'think'."""
import json
import sys


def score(fnol: dict) -> dict:
    amount = float(fnol.get("amount", 0) or 0)
    points = 0
    points += 3 if fnol.get("injuries") else 0
    points += 3 if amount >= 50_000 else 2 if amount >= 10_000 else 1 if amount >= 2_500 else 0
    points += 1 if str(fnol.get("cause", "")).lower() in {"fire", "flood", "hurricane"} else 0
    severity = "HIGH" if points >= 4 else "MEDIUM" if points >= 2 else "LOW"
    if fnol.get("injuries") and severity == "LOW":
        severity = "MEDIUM"
    queue = {"HIGH": "complex-claims", "MEDIUM": "standard-adjuster", "LOW": "fast-track"}[severity]
    return {"severity": severity, "points": points, "queue": queue}


if __name__ == "__main__":
    print(json.dumps(score(json.loads(sys.argv[1]))))
