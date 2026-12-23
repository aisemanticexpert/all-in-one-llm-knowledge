"""Chapter 26 - Workers and specialists.

What it teaches
  worker      any agent that takes a brief from a coordinator and returns a result
  specialist  a worker that is narrow on purpose:
                narrow instructions + narrow tools + its own context
                + (often) a skill + a typed result
  Part 1  a Specialist definition and a roster of four (researcher, analyst,
          writer, checker); what each one sees and what it hands back
  Part 2  the result contract as a pydantic model: a wrong reply is rejected,
          the error text goes into one retry
  Part 3  narrow tools as a fence: the writer asks for a tool it does not own
  Part 4  two ways to call a specialist: as a tool (the caller keeps the
          conversation) and by handoff (the specialist takes it over)

Run:  python3 -m chapters.ch26_workers_specialists

What ran for real: agent loops, tools on the seeded synthetic market, pydantic
validation, the retry, Agent.as_tool(), the handoff with history.
What is scripted: the model (ScriptedLLM rules), including the analyst's first
wrong reply and the writer's attempt to use a tool it was not given.

Experiment: give the writer the ticker_stats tool and see Part 3 change;
add a field to Analysis and watch the old reply fail validation.
Education, not investment advice. The tickers are made up.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from common.agent import Agent, ScriptedLLM, Tool, tool
from common.market import get_prices

PRICES = get_prices()
DISCLAIMER = "Education, not investment advice."


# ------------------------------------------------------------ tools
@tool
def ticker_stats(ticker: str) -> dict:
    """One-year return and annualised volatility (in %) for one ticker."""
    c = PRICES.close[-253:, PRICES.tickers.index(ticker)]
    d = c[1:] / c[:-1] - 1
    return {"ticker": ticker, "return_pct": round(float(c[-1] / c[0] - 1) * 100, 1),
            "vol_pct": round(float(d.std(ddof=1) * np.sqrt(252)) * 100, 1)}


@tool
def ratio(return_pct: float, vol_pct: float) -> float:
    """Return per unit of risk = return / volatility. Arithmetic belongs in code."""
    return round(return_pct / vol_pct, 2)


@tool
def numbers_match(draft: str, facts: str) -> dict:
    """List every number in the draft that does not appear in the facts."""
    known = set(re.findall(r"-?\d+\.\d+", facts))
    missing = [n for n in re.findall(r"-?\d+\.\d+", draft) if n not in known]
    return {"unsupported": missing}


# ------------------------------------------------------------ result contracts
class Fact(BaseModel):
    ticker: str
    return_pct: float
    vol_pct: float
    source: str


class Findings(BaseModel):
    facts: list[Fact] = Field(min_length=1)


class Ranked(BaseModel):
    ticker: str
    ratio: float                              # a number, not "high"


class Analysis(BaseModel):
    ranking: list[Ranked] = Field(min_length=1)
    caveat: str


class Draft(BaseModel):
    text: str = Field(max_length=400)


class Check(BaseModel):
    verdict: Literal["pass", "fail"]
    problems: list[str]


# ------------------------------------------------------------ scripted "brains"
def tickers_in(text: str) -> list[str]:
    return [w for w in dict.fromkeys(re.findall(r"[A-Z]{3,4}", text)) if w in PRICES.tickers]


def tool_obs(messages):
    return [m["content"] for m in messages if m["role"] == "tool"]


def researcher_brain(messages):
    todo, obs = tickers_in(messages[1]["content"]), tool_obs(messages)
    if len(obs) < len(todo):
        return {"tool": "ticker_stats", "args": {"ticker": todo[len(obs)]}}
    return json.dumps({"facts": [dict(json.loads(o), source=f"ticker_stats({json.loads(o)['ticker']})")
                                 for o in obs]})


PLANTED = {"analyst answers in words once"}     # demo faults, each used one time


def json_in(messages) -> dict:
    """The JSON object a caller put in the conversation (in the brief, or earlier in a handoff)."""
    text = next(m["content"] for m in messages if m["role"] != "system" and "{" in m["content"]
                and "tool_call" not in m["content"])
    return json.loads(text[text.index("{"):text.rindex("}") + 1])


def analyst_brain(messages):
    facts, obs = json_in(messages)["facts"], tool_obs(messages)
    if len(obs) < len(facts):
        f = facts[len(obs)]
        return {"tool": "ratio", "args": {"return_pct": f["return_pct"], "vol_pct": f["vol_pct"]}}
    typed = not PLANTED                        # the first reply ever uses words; later ones use numbers
    PLANTED.clear()
    rows = sorted(zip(facts, map(float, obs)), key=lambda p: -p[1])
    return json.dumps({"ranking": [{"ticker": f["ticker"], "ratio": r if typed else ("high" if r > 1 else "low")}
                                   for f, r in rows],
                       "caveat": "One year of history; past numbers do not predict the next year."})


def writer_brain(messages):
    if not tool_obs(messages):                 # planted: it tries to fetch data itself
        return {"tool": "ticker_stats", "args": {"ticker": "ALFA"}}
    a = json_in(messages)
    top, rest = a["ranking"][0], a["ranking"][1:]
    return json.dumps({"text": f"{top['ticker']} paid the most per unit of risk (ratio {top['ratio']}), ahead of "
                               + " and ".join(f"{r['ticker']} ({r['ratio']})" for r in rest)
                               + f". {a['caveat']} {DISCLAIMER}"})


def checker_brain(messages):
    brief, obs = messages[1]["content"], tool_obs(messages)
    if not obs:
        draft, facts = brief.split("DRAFT:")[1].split("FACTS:")
        return {"tool": "numbers_match", "args": {"draft": draft, "facts": facts}}
    bad = json.loads(obs[0])["unsupported"]
    problems = [f"number {n} is not in the facts" for n in bad]
    if DISCLAIMER not in brief:
        problems.append("disclaimer missing")
    return json.dumps({"verdict": "fail" if problems else "pass", "problems": problems})


# ------------------------------------------------------------ the definition
@dataclass
class Specialist:
    name: str
    description: str                 # one line: the coordinator picks by reading this
    instructions: str                # the narrow job, and what is out of scope
    tools: list[Tool]
    result: type[BaseModel]          # the contract for what comes back
    brain: Callable                  # scripted model for this demo
    skill: str = ""                  # procedure text loaded only into this agent
    seen: list = field(default_factory=list)     # (context tokens in, words out) per run
    last: object = None                          # RunResult of the latest run, for the trace

    def build(self) -> Agent:
        system = self.instructions + ("\n\nSKILL\n" + self.skill if self.skill else "")
        system += "\nReply with JSON for: " + json.dumps(self.result.model_json_schema()["properties"])
        return Agent(self.name, system, self.tools, llm=ScriptedLLM([self.brain]), max_steps=6)

    def run(self, brief: str, retries: int = 1) -> BaseModel:
        """Brief in, validated result out. A fresh Agent each attempt = a fresh context."""
        for attempt in range(retries + 1):
            res = self.last = self.build().run(brief)
            self.seen.append((res.tokens, len(res.output.split())))
            try:
                return self.result.model_validate_json(res.output)
            except ValidationError as e:
                err = e.errors()[0]
                why = f"{'.'.join(map(str, err['loc']))}: {err['msg']}"
                print(f"   {self.name}: reply REJECTED by {self.result.__name__} ({why})")
                brief += f"\nREJECTED last reply: {why}. Fix it."
        raise RuntimeError(f"{self.name} could not meet its contract")


RATIO_SKILL = ("risk-adjusted-return: 1) ratio = return_pct / vol_pct, use the ratio tool; "
               "2) rank high to low; 3) add one caveat; 4) never write buy, sell or hold.")

ROSTER = {s.name: s for s in [
    Specialist("researcher", "Fetches return and volatility for named tickers. No opinions.",
               "You collect facts with your tool. One fact per ticker, each with its source.",
               [ticker_stats], Findings, researcher_brain),
    Specialist("analyst", "Ranks tickers by return per unit of risk from given facts.",
               "You rank from the facts in the brief. You never fetch data.",
               [ratio], Analysis, analyst_brain, skill=RATIO_SKILL),
    Specialist("writer", "Writes two plain sentences from an analysis.",
               "You write for a non-expert from the analysis in the brief. No new numbers.",
               [], Draft, writer_brain),
    Specialist("checker", "Checks a draft against the facts. Pass or fail with reasons.",
               "You verify. You do not rewrite.", [numbers_match], Check, checker_brain),
]}


# ------------------------------------------------------------ demos
def part1_to_3(question: str):
    print("PART 1  the roster")
    print(f"   {'name':<11}{'tools':<16}{'skill':<7}{'returns':<10}description")
    for s in ROSTER.values():
        print(f"   {s.name:<11}{','.join(t.name for t in s.tools) or '-':<16}{'yes' if s.skill else '-':<7}"
              f"{s.result.__name__:<10}{s.description}")

    print("\nPART 2 and 3  brief in, validated result out")
    findings = ROSTER["researcher"].run(f"Collect facts for: {question}")
    print("   researcher ->", findings.model_dump_json()[:96], "...")
    analysis = ROSTER["analyst"].run("Rank these. FACTS: " + findings.model_dump_json())
    print("   analyst    ->", analysis.model_dump_json()[:96], "...")
    draft = ROSTER["writer"].run("Write it up. ANALYSIS: " + analysis.model_dump_json())
    fence = next(s.detail for s in ROSTER["writer"].last.steps if s.kind == "tool")
    print(f"   writer asked for a tool it does not own: {fence}")
    print("   writer     ->", draft.text)
    check = ROSTER["checker"].run(f"DRAFT: {draft.text} FACTS: {analysis.model_dump_json()}")
    print("   checker    ->", check.model_dump_json())

    print("\n   own context: tokens each specialist read vs words it handed back")
    for s in ROSTER.values():
        for i, (tok, out) in enumerate(s.seen, 1):
            print(f"   {s.name:<11} run {i}: read {tok:>4}, returned {out:>3}")
    return findings


def part4(findings: Findings):
    print("\nPART 4  agent-as-tool vs handoff")
    facts = findings.model_dump_json()
    analyst = ROSTER["analyst"].build()

    # (a) as a tool: the lead calls, waits, reads the result, and answers the user itself
    lead = Agent("lead", "Answer the user. Use the analyst tool for rankings.",
                 [analyst.as_tool("Ranks tickers from facts. Pass the facts as JSON in task.")],
                 llm=ScriptedLLM([
                     lambda m: {"tool": "analyst", "args": {"task": "Rank these. FACTS: " + facts}},
                     lambda m: "Top of the ranking: " + json.loads(m[-1]["content"])["ranking"][0]["ticker"] + "."]))
    res = lead.run("Which of these paid best for its risk?")
    print(f"   as tool : lead kept control, {len(res.messages)} messages in the lead's context; "
          f"analyst saw 1 task string\n             final answer by lead: {res.output}")

    # (b) handoff: the router picks a specialist and steps out; history goes with the user
    history = [{"role": "user", "content": "I hold ALFA, BANK and GOLD."},
               {"role": "assistant", "content": "Noted. FACTS: " + facts}]
    router = Agent("router", "Pick who should take over. Return JSON {handoff, reason}.",
                   llm=ScriptedLLM([json.dumps({"handoff": "analyst", "reason": "user asks for a ranking"})]))
    choice = json.loads(router.run("Rank them for me.", history=history).output)
    target = ROSTER[choice["handoff"]].build()
    res = target.run("Rank them for me.", history=history)   # the specialist owns the turn now
    print(f"   handoff : router chose '{choice['handoff']}' ({choice['reason']}); the analyst got "
          f"{len(history)} earlier messages\n             final answer by analyst: {res.output[:72]} ...")


def main():
    q = "ALFA, BANK and GOLD over the last year"
    print(f"QUESTION: {q}\n")
    part4(part1_to_3(q))


if __name__ == "__main__":
    main()
