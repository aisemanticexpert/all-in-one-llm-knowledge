# file: ch13_router/router.py
"""Project 7: route each task to the cheapest model that can handle it."""
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from typing import Literal

import openai
from pydantic import BaseModel, Field

from llm import client, CHEAP_MODEL, MODEL, STRONG_MODEL

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("router")

# USD per 1M tokens (input, output) - as of September 2026; check pricing page!
PRICES = {CHEAP_MODEL: (0.20, 1.25), MODEL: (0.75, 4.50),
          STRONG_MODEL: (2.00, 10.00)}
TIERS = [CHEAP_MODEL, MODEL, STRONG_MODEL]          # cheapest first
CONFIDENT = 0.80                                    # early-exit threshold

DB = sqlite3.connect("router_calls.db")
DB.execute("""CREATE TABLE IF NOT EXISTS calls (task_id TEXT, task_type TEXT,
    step TEXT, model TEXT, prompt_tokens INT, completion_tokens INT,
    cost REAL, latency REAL, confidence REAL, final INT)""")

def record(task_id, task_type, step, model, usage, cost, secs, conf, final):
    DB.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?,?,?)",
               (task_id, task_type, step, model, usage.prompt_tokens,
                usage.completion_tokens, cost, secs, conf, final))
    DB.commit()

def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price_in, price_out = PRICES[model]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6

def estimate_tokens(text: str) -> int:
    return len(text) // 4 + 1     # rough; use tiktoken for exact counts

# ---------- 1. token budget per task ----------
class BudgetExceeded(Exception):
    pass

@dataclass
class TaskBudget:
    max_usd: float
    max_output_tokens: int = 1500
    spent: float = 0.0

    def affordable(self, model: str, prompt: str) -> bool:
        worst = cost_usd(model, estimate_tokens(prompt), self.max_output_tokens)
        return self.spent + worst <= self.max_usd

# ---------- 2. complexity scoring: rules + cheap classifier ----------
class Complexity(BaseModel):
    task_type: Literal["faq", "extraction", "writing", "reasoning", "code"]
    score: int = Field(description="1 = trivial lookup ... 5 = expert, multi-step")

HARD_WORDS = r"\b(prove|step by step|trade-?offs?|legal|diagnos)"

def rule_signals(prompt: str) -> int:
    """Cheap, predictable signals that a task is harder than it looks."""
    long_input = estimate_tokens(prompt) > 1500
    hard_words = re.search(HARD_WORDS, prompt, re.IGNORECASE) is not None
    return int(long_input) + int(hard_words)

def classify(task_id: str, prompt: str, budget: TaskBudget) -> Complexity:
    t0 = time.perf_counter()
    completion = client.chat.completions.parse(
        model=CHEAP_MODEL, response_format=Complexity,
        messages=[{"role": "system", "content": "Classify the user's task and "
                   "rate how hard it is for a language model (1-5)."},
                  {"role": "user", "content": prompt}])
    c, u = completion.choices[0].message.parsed, completion.usage
    cost = cost_usd(CHEAP_MODEL, u.prompt_tokens, u.completion_tokens)
    budget.spent += cost                   # routing is not free: count it too
    record(task_id, c.task_type, "route", CHEAP_MODEL, u, cost,
           time.perf_counter() - t0, None, 1)
    return c

def start_tier(c: Complexity, prompt: str) -> int:
    score = min(5, c.score + rule_signals(prompt))
    return 0 if score <= 2 else 1 if score <= 3 else 2

# ---------- 3. answer with self-confidence; cascade upwards ----------
class Answer(BaseModel):
    answer: str
    confidence: float = Field(description="0.0-1.0 chance the answer is right")

def ask(model: str, prompt: str, budget: TaskBudget):
    t0 = time.perf_counter()
    try:
        completion = client.chat.completions.parse(
            model=model, response_format=Answer,
            max_completion_tokens=budget.max_output_tokens,
            messages=[{"role": "system", "content": "Answer briefly. Rate your "
                       "confidence honestly; use a low value if unsure."},
                      {"role": "user", "content": prompt}])
        answer = completion.choices[0].message.parsed   # None on refusal
    except openai.LengthFinishReasonError as e:         # hit the token cap
        completion, answer = e.completion, None          # tokens still billed!
    u = completion.usage
    cost = cost_usd(model, u.prompt_tokens, u.completion_tokens)
    budget.spent += cost
    return answer, u, cost, time.perf_counter() - t0

def run_task(task_id: str, prompt: str, max_usd: float) -> str:
    budget = TaskBudget(max_usd=max_usd)
    c = classify(task_id, prompt, budget)
    tier = start_tier(c, prompt)
    while tier > 0 and not budget.affordable(TIERS[tier], prompt):
        log.warning("%s: %s over budget; degrading", task_id, TIERS[tier])
        tier -= 1                       # degrade: a cheaper answer beats none
    log.info("%s: type=%s score=%d -> start at %s", task_id, c.task_type,
             c.score, TIERS[tier])
    best = None
    for model in TIERS[tier:]:
        if not budget.affordable(model, prompt):
            log.warning("%s: no budget left for %s", task_id, model)
            break
        ans, u, cost, secs = ask(model, prompt, budget)
        confidence = ans.confidence if ans else 0.0
        final = ans is not None and (confidence >= CONFIDENT
                                     or model == TIERS[-1])
        record(task_id, c.task_type, "answer", model, u, cost, secs,
               confidence, final)
        best = ans or best
        if final:                                        # early exit
            break
        log.info("%s: %s confidence %.2f < %.2f; escalating", task_id, model,
                 confidence, CONFIDENT)
    if best is None:
        raise BudgetExceeded(f"{task_id}: no model fits the ${max_usd} budget")
    return best.answer

# ---------- 4. cost-per-decision analytics ----------
def report() -> None:
    print(f"\n{'type':<11}{'tasks':>6}{'avg $/task':>12}{'escalated':>11}"
          f"{'avg s':>7}")
    for row in DB.execute("""
        SELECT task_type, COUNT(DISTINCT task_id), SUM(cost),
               COUNT(DISTINCT CASE WHEN final = 0 THEN task_id END),
               SUM(latency) / COUNT(DISTINCT task_id)
        FROM calls GROUP BY task_type ORDER BY SUM(cost) DESC"""):
        ttype, tasks, total, escalated, secs = row
        print(f"{ttype:<11}{tasks:>6}{total / tasks:>12.5f}"
              f"{escalated / tasks:>10.0%}{secs:>8.1f}")
    spent, p_tok, c_tok = DB.execute("SELECT SUM(cost), SUM(prompt_tokens),"
                                     " SUM(completion_tokens) FROM calls").fetchone()
    print(f"Total spent: ${spent:.5f} (all on {STRONG_MODEL}: "
          f"~${cost_usd(STRONG_MODEL, p_tok, c_tok):.5f})")

if __name__ == "__main__":
    tasks = {  # task_id: (prompt, budget in USD)
        "t1": ("What does HTTP status code 404 mean?", 0.01),
        "t2": ("Extract the date and amount: 'Paid Rs 4,500 to Rhea on 3 May'",
               0.01),
        "t3": ("Write a two-line apology for a late food delivery.", 0.01),
        "t4": ("A bat and a ball cost 1.10 in total. The bat costs 1.00 more "
               "than the ball. Explain step by step what the ball costs.", 0.01),
        "t5": ("Compare the legal trade-offs of storing EU customer data in a "
               "US cloud region versus an EU region, in five bullets.", 0.10),
        "t6": ("Summarise the plot of Hamlet.", 0.001),
    }
    for task_id, (prompt, max_usd) in tasks.items():
        try:
            print(f"{task_id}: {run_task(task_id, prompt, max_usd)[:70]}")
        except BudgetExceeded as e:
            print("REFUSED:", e)
    report()
