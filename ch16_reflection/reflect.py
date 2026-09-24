# file: ch16_reflection/reflect.py
"""Project 10: execute -> judge -> critique -> regenerate -> log metrics."""
import json
import logging
import sqlite3
import time
import uuid

from pydantic import BaseModel, Field

from llm import client, MODEL, STRONG_MODEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("reflect")

THRESHOLD, MAX_ROUNDS, LOG_PATH = 8.5, 4, "reflection_log.jsonl"
SCHEMA = """
CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, email TEXT);
CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER,
                    amount REAL, status TEXT, created_at TEXT);
"""
SEED = """
INSERT INTO customers VALUES (1,'Asha','asha@example.com'),
  (2,'Ben','ben@example.com'),(3,'Chen','chen@example.com'),
  (4,'Dina','dina@example.com');
INSERT INTO orders VALUES (1,1,500,'paid','2025-03-01'),
  (2,1,300,'refunded','2025-04-02'),(3,2,450,'paid','2025-05-09'),
  (4,3,200,'paid','2025-06-11'),(5,3,150,'paid','2024-12-30'),
  (6,4,900,'paid','2026-01-05'),(7,2,100,'paid','2025-07-20');
"""
TASK = ("Write one SQLite query: the top 3 customers by total PAID order "
        "amount in calendar year 2025. Return name, email, total_spent, "
        "highest first.")


class Draft(BaseModel):
    sql: str = Field(description="A single SQLite SELECT statement")
    notes: str


class Judgement(BaseModel):
    correctness: int = Field(description="0-10: returns exactly what was asked")
    requirements: int = Field(description="0-10: filters, columns, order, limit")
    readability: int = Field(description="0-10: aliases, layout, clarity")
    critique: list[str] = Field(description="Specific, actionable fixes")


def make_db() -> sqlite3.Connection:
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA + SEED)
    return db


def generate(constraints: list[str]) -> tuple[Draft, int]:
    """Execute step. Constraints from earlier critiques are hard rules."""
    rules = "\n".join(f"- MUST: {c}" for c in constraints) or "- (none yet)"
    completion = client.chat.completions.parse(
        model=MODEL, response_format=Draft,
        messages=[{"role": "system", "content": "You write correct SQLite."},
                  {"role": "user", "content": f"Schema:\n{SCHEMA}\nTask: {TASK}"
                   f"\n\nConstraints learned from earlier attempts:\n{rules}"}])
    draft = completion.choices[0].message.parsed
    if draft is None:
        raise ValueError("generator refused")
    return draft, completion.usage.total_tokens


def deterministic_checks(db, sql: str) -> tuple[list[str], list]:
    """Cheap, exact checks that need no LLM."""
    problems, rows = [], []
    if not sql.strip().lower().startswith(("select", "with")):
        problems.append("Query must be read-only (SELECT or WITH).")
    try:
        cursor = db.execute(sql)
        rows = cursor.fetchall()
        cols = [c[0].lower() for c in cursor.description or []]
        if cols != ["name", "email", "total_spent"]:
            problems.append(f"Columns must be name, email, total_spent; got {cols}.")
        if len(rows) > 3:
            problems.append(f"Return at most 3 rows; got {len(rows)}.")
    except sqlite3.Error as err:
        problems.append(f"SQLite error: {err}")
    return problems, rows


def judge(sql: str, rows: list, problems: list[str]) -> tuple[Judgement, int]:
    """LLM-as-judge on a stronger, different model, grounded in real output."""
    completion = client.chat.completions.parse(
        model=STRONG_MODEL, response_format=Judgement,
        messages=[{"role": "system", "content":
                   "You are a strict SQL reviewer. Score with the rubric. "
                   "Length is not quality. Critique must be concrete fixes."},
                  {"role": "user", "content":
                   f"Schema:\n{SCHEMA}\nTask: {TASK}\n\nCandidate SQL:\n{sql}\n\n"
                   f"Result rows: {rows}\nAutomatic check failures: {problems}"}])
    verdict = completion.choices[0].message.parsed
    if verdict is None:
        raise ValueError("judge refused")
    return verdict, completion.usage.total_tokens


def score_of(j: Judgement, problems: list[str]) -> float:
    score = round((j.correctness + j.requirements + j.readability) / 3, 2)
    return min(score, 5.0) if problems else score  # failed checks cap it


def log_record(record: dict) -> None:
    """Append one iteration to the JSONL log (one JSON object per line)."""
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def add_constraints(constraints: list[str], problems: list[str],
                    critique: list[str]) -> None:
    """Critique becomes explicit rules; keep old rules, skip duplicates."""
    for rule in problems + critique:
        if rule not in constraints:
            constraints.append(rule)


def reflect_loop() -> list[dict]:
    db, run_id = make_db(), uuid.uuid4().hex[:8]
    constraints, history = [], []
    for it in range(1, MAX_ROUNDS + 1):
        start = time.perf_counter()
        draft, gen_tokens = generate(constraints)
        problems, rows = deterministic_checks(db, draft.sql)
        verdict, judge_tokens = judge(draft.sql, rows, problems)
        score = score_of(verdict, problems)
        prev = history[-1]["score"] if history else score
        record = {"run_id": run_id, "iteration": it, "score": score,
                  "delta": round(score - prev, 2), "failed_checks": len(problems),
                  "tokens": gen_tokens + judge_tokens,
                  "latency_s": round(time.perf_counter() - start, 2),
                  "sql": draft.sql, "critique": verdict.critique}
        history.append(record)
        log_record(record)
        log.info("iter %d score %.2f checks_failed %d", it, score, len(problems))
        if score >= THRESHOLD:
            log.info("threshold %.1f reached - stopping", THRESHOLD)
            break
        # Regenerate with constraints: critique becomes explicit rules.
        add_constraints(constraints, problems, verdict.critique)
    return history


def print_summary(history: list[dict]) -> None:
    print(f"\n{'iter':>4} {'score':>6} {'delta':>6} {'checks':>6} "
          f"{'tokens':>7} {'secs':>6}")
    for r in history:
        print(f"{r['iteration']:>4} {r['score']:>6.2f} {r['delta']:>+6.2f} "
              f"{r['failed_checks']:>6} {r['tokens']:>7} {r['latency_s']:>6.2f}")
    gain = history[-1]["score"] - history[0]["score"]
    total = sum(r["tokens"] for r in history)
    print(f"improvement {gain:+.2f} points for {total} tokens")


if __name__ == "__main__":
    runs = reflect_loop()
    print_summary(runs)
    best = max(runs, key=lambda r: r["score"])  # last is not always best
    print(f"\nBest SQL (iteration {best['iteration']}):\n{best['sql']}")
