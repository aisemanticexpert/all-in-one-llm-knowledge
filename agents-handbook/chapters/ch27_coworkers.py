"""Chapter 27 - Coworkers: a writer and a reviewer as peers.

What it teaches
  "Coworker" is this book's word, not an industry standard: a PEER agent with its
  own speciality that reviews or collaborates as an equal. A worker takes a brief
  from a coordinator; a coworker is consulted, may ask questions back and may
  disagree. Neither peer can order the other.

  The review round has four messages:
    1. request   writer -> reviewer : draft + what to check
    2. critique  reviewer -> writer : issues with a severity, plus questions
    3. revise    writer -> reviewer : new draft; each issue fixed or declined (with a reason)
    4. sign-off  reviewer           : approve when no blocker or major issue is open
  Three stopping rules keep two peers from looping forever:
    approved | no progress (same open issues two rounds running) | MAX_ROUNDS
  The last two end in "escalate to a human", never in a silent approval.

Run:  python3 -m chapters.ch27_coworkers

What ran for real: both agent loops, each with its own message history kept across
rounds; the reviewer's number check against the seeded synthetic market; the
protocol and the stopping rules.
What is scripted: the model on both sides (ScriptedLLM rules). Run 1 has a
cooperative writer. Run 2 has a writer that refuses a major issue, to show the
no-progress stop.

Experiment: set MAX_ROUNDS = 1; change the severity of the wording issue to
"minor" and see the pair sign off with it declined.
Education, not investment advice. The tickers are made up.
"""
from __future__ import annotations

import json
import re

import numpy as np

from common.agent import Agent, ScriptedLLM, tool
from common.market import get_prices

MAX_ROUNDS = 3
BLOCKING = ("blocker", "major")            # a minor issue may stay open at sign-off
DISCLAIMER = "Education, not investment advice."
PRICES = get_prices()


def one_year(ticker: str) -> tuple[float, float]:
    c = PRICES.close[-253:, PRICES.tickers.index(ticker)]
    d = c[1:] / c[:-1] - 1
    return round(float(c[-1] / c[0] - 1) * 100, 1), round(float(d.std(ddof=1) * np.sqrt(252)) * 100, 1)


@tool
def check_numbers(draft: str) -> dict:
    """Compare every 'TICKER ... N%' pair in the draft with the data. Returns the mismatches."""
    wrong = []
    for t, n in re.findall(r"([A-Z]{4})[^.%]*?(-?\d+\.\d)%", draft):
        ret, vol = one_year(t)
        if float(n) not in (ret, vol):
            wrong.append({"ticker": t, "draft_says": float(n), "data_says": ret})
    return {"mismatches": wrong}


# ------------------------------------------------------------ scripted "brains"
def writer_brain(stubborn: bool):
    a, b = one_year("ALFA"), one_year("BANK")
    swapped = float(str(a[0])[1] + str(a[0])[0] + str(a[0])[2:])           # 37.0 -> 73.0, a typing slip

    def step(messages):
        ask = messages[-1]["content"]
        if "CRITIQUE" not in ask:                                           # first draft
            return json.dumps({"draft": f"ALFA returned {swapped}% and BANK {b[0]}% over one year, "
                                        f"so you should buy ALFA. ALFA vol was {a[1]}%.",
                               "replies": [], "answers": []})
        issues = json.loads(ask.split("CRITIQUE:")[1])
        draft = (f"ALFA returned {a[0]}% and BANK {b[0]}% over the last 252 trading days. "
                 f"ALFA vol was {a[1]}%, BANK {b[1]}%. ")
        replies = []
        for i in issues["issues"]:
            if i["id"] == "wording" and stubborn:
                replies.append({"id": i["id"], "action": "declined", "reason": "readers want a clear call"})
            elif i["severity"] == "minor":
                replies.append({"id": i["id"], "action": "declined",
                                "reason": "'vol' is the term these readers use"})
            else:
                replies.append({"id": i["id"], "action": "fixed", "reason": ""})
        draft += "You should buy ALFA." if stubborn else DISCLAIMER
        return json.dumps({"draft": draft, "replies": replies,
                           "answers": ["Period: last 252 trading days, now stated in the text."]})
    return step


def reviewer_brain(messages):
    obs = [m["content"] for m in messages if m["role"] == "tool"]
    turns = sum(1 for m in messages if m["role"] == "user")
    if len(obs) < turns:                                   # always verify before judging
        draft = json.loads(messages[-1]["content"].split("REQUEST:")[1])["draft"]
        return {"tool": "check_numbers", "args": {"draft": draft}}
    reqs = [json.loads(m["content"].split("REQUEST:")[1]) for m in messages if m["role"] == "user"]
    draft = reqs[-1]["draft"]
    # the reviewer's own history remembers what was declined in earlier rounds
    declined = {r["id"] for q in reqs for r in q["replies"] if r["action"] == "declined"}
    issues, questions = [], []
    for m in json.loads(obs[-1])["mismatches"]:
        issues.append({"id": f"number-{m['ticker']}", "severity": "blocker",
                       "text": f"{m['ticker']}: draft says {m['draft_says']}%, data says {m['data_says']}%"})
    if re.search(r"should (buy|sell)", draft):
        issues.append({"id": "wording", "severity": "major", "text": "advice wording: remove 'should buy'"})
    if DISCLAIMER not in draft and not re.search(r"should (buy|sell)", draft):
        issues.append({"id": "disclaimer", "severity": "major", "text": "add the disclaimer line"})
    if " vol " in draft and "vol-term" not in declined:    # a declined minor with a reason is accepted
        issues.append({"id": "vol-term", "severity": "minor", "text": "write 'volatility', not 'vol'"})
    if "252" not in draft:
        questions.append("Which period is 'one year': the last 252 trading days?")
    open_blocking = [i for i in issues if i["severity"] in BLOCKING]
    return json.dumps({"verdict": "changes" if open_blocking else "approve", "issues": issues,
                       "questions": questions})


# ------------------------------------------------------------ the protocol
def review_loop(writer: Agent, reviewer: Agent, task: str) -> dict:
    """Runs request -> critique -> revise -> sign-off until one stopping rule fires."""
    w_hist, r_hist = [], []                     # two separate contexts: neither peer sees the other's
    msg, last_open, crit = f"TASK: {task}", None, {"issues": []}
    for rnd in range(1, MAX_ROUNDS + 1):
        res = writer.run(msg, history=w_hist)                        # 1 request (round 1) / 3 revise
        w_hist = res.messages[1:]
        work = json.loads(res.output)
        print(f"  round {rnd} writer  : {work['draft']}")
        for r in work["replies"]:
            print(f"                    {r['id']}: {r['action']}" + (f" ({r['reason']})" if r["reason"] else ""))
        for a in work["answers"]:
            print(f"                    answer: {a}")

        res = reviewer.run("REQUEST: " + json.dumps(work), history=r_hist)   # 2 critique / 4 sign-off
        r_hist = res.messages[1:]
        crit = json.loads(res.output)
        for i in crit["issues"]:
            print(f"  round {rnd} reviewer: [{i['severity']:<7}] {i['id']}: {i['text']}")
        for q in crit["questions"]:
            print(f"  round {rnd} reviewer: question: {q}")

        open_now = sorted(i["id"] for i in crit["issues"] if i["severity"] in BLOCKING)
        if crit["verdict"] == "approve":
            return {"status": "approved", "rounds": rnd, "draft": work["draft"], "open": open_now,
                    "contexts": (len(w_hist), len(r_hist))}
        if open_now == last_open:               # same blocking issues as last round: talking in circles
            return {"status": "escalate: no progress", "rounds": rnd, "draft": work["draft"],
                    "open": open_now, "contexts": (len(w_hist), len(r_hist))}
        last_open = open_now
        msg = "CRITIQUE:" + json.dumps(crit)
    return {"status": "escalate: round limit", "rounds": MAX_ROUNDS, "draft": work["draft"],
            "open": last_open, "contexts": (len(w_hist), len(r_hist))}


def pair(stubborn: bool) -> tuple[Agent, Agent]:
    writer = Agent("writer", "You write short market notes. You own the draft. For each issue: fix it, "
                   "or decline it with a reason. Answer every question.",
                   llm=ScriptedLLM([writer_brain(stubborn)]))
    reviewer = Agent("reviewer", "You review a peer's draft. Check numbers with your tool first. Give each "
                     "issue an id and a severity (blocker, major, minor). You do not rewrite the draft.",
                     [check_numbers], llm=ScriptedLLM([reviewer_brain]))
    return writer, reviewer


def main():
    task = "Two sentences comparing ALFA and BANK over one year."
    for title, stubborn in [("RUN 1  cooperative writer", False), ("RUN 2  writer refuses a major issue", True)]:
        print(f"{title}\n  task: {task}")
        out = review_loop(*pair(stubborn), task)
        print(f"  RESULT: {out['status']} after {out['rounds']} round(s); open blocking issues: {out['open']}")
        print(f"          writer context {out['contexts'][0]} messages, reviewer context "
              f"{out['contexts'][1]} messages (separate)\n")


if __name__ == "__main__":
    main()
