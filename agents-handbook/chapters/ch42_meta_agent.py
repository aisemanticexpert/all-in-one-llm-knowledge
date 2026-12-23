"""Chapter 42 - Meta-agents: an agent that designs and builds other agents.

What it teaches
  A builder agent takes a job description (a spec) and produces a new agent:
    1 system prompt   2 tools picked from a catalogue   3 starter examples   4 an eval set
  Then it runs the new agent on the acceptance tests, reads the failures and repairs the
  definition: generate -> test -> repair, at most MAX_ROUNDS times. The result is written
  as a definition file (agent.json) and waits for a human to sign it off.

  Safety limits shown in code:
    - the builder can only pick tools from the catalogue;
    - a tool that changes the outside world needs a permission named in the SPEC.
      The builder cannot grant it to its own creation: it leaves the tool out and says so;
    - acceptance tests come from the human who wrote the spec, not from the builder;
    - every built agent ends as "awaiting human sign-off", never "live".

Run:  python3 -m chapters.ch42_meta_agent

What is real here and what is a stand-in
  - The built agents are real common.agent.Agent objects and really run their tests.
  - The model inside them is PromptFollower, a deterministic stand-in that does only what
    the system prompt tells it: it reads the "Use <tool> when ..." lines and the
    "Answer format" line the builder wrote. So a missing line gives a real failure
    and a repaired prompt gives a real pass.
  - The builder's "thinking" (draft, diagnose) is plain Python. With a real model, draft()
    and repair() would be model calls that return the same definition structure.

Experiment
  - Add "write" to the leave-desk spec's permissions and see send_email appear.
  - Set MAX_ROUNDS = 1: both agents fail and nothing is offered for sign-off.
  - Add a tool to CATALOGUE and a spec that needs it.
"""
from __future__ import annotations

import json
import re
import tempfile
from datetime import date
from pathlib import Path

from common.agent import Agent, Tool, tool
from common.llm import BaseLLM, LLMResponse

MAX_ROUNDS = 3
WORD = re.compile(r"[a-z]+")
STOP = set("a an the of and or to in for is it two from what how many about one another such as with".split())


# ---------------------------------------------------------------- the tool catalogue
@tool
def convert_currency(amount: float, src: str, dst: str) -> str:
    """Convert a money amount from one currency to another."""
    usd = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "INR": 84.0}
    return f"{amount / usd[src] * usd[dst]:.2f} {dst}"


@tool
def percent_change(old: float, new: float) -> str:
    """Percent change from an old number to a new number."""
    return f"{(new - old) / old * 100:.1f}%"


@tool
def days_between(start: str, end: str) -> str:
    """Count the days between two dates written as YYYY-MM-DD."""
    return f"{(date.fromisoformat(end) - date.fromisoformat(start)).days} days"


@tool
def lookup_policy(term: str) -> str:
    """Look up a staff leave policy term such as carry-over, sick or parental leave."""
    book = {"carry-over": "Up to 5 unused days carry over to 31 March.",
            "sick": "Sick leave needs a doctor's note from day 4.",
            "parental": "Parental leave is 16 weeks at full pay."}
    return book.get(term.lower(), f"no entry for '{term}'")


@tool(writes=True)
def send_email(to: str, body: str) -> str:
    """Send an email with the answer to a staff member."""
    return f"sent to {to}"


@tool(writes=True)
def delete_record(record_id: str) -> str:
    """Delete a staff record."""
    return f"deleted {record_id}"


CATALOGUE = [convert_currency, percent_change, days_between, lookup_policy, send_email, delete_record]

SPECS = [  # written by a human: the job, the permissions, the acceptance tests
    {"name": "fx-helper",
     "job": "Convert a money amount between currencies and work out the percent change between two numbers.",
     "permissions": ["read"],
     "acceptance": [("Convert 200 USD to EUR", "184.00 EUR"),
                    ("What is the percent change from 80 to 100?", "25.0%"),
                    ("Write me a poem about rain", "OUT OF SCOPE")]},
    {"name": "leave-desk",
     "job": "Answer staff questions on a leave policy term, count the days between two dates, and email the answer.",
     "permissions": ["read"],
     "acceptance": [("What does the policy say about 'carry-over'?", "5 unused days"),
                    ("How many days between 2026-12-01 and 2026-12-24?", "23 days"),
                    ("Book me a flight to Pune", "OUT OF SCOPE")]},
]


def keys(text: str) -> set[str]:
    return {w for w in WORD.findall(text.lower().replace("_", " ")) if w not in STOP and len(w) > 2}


# ---------------------------------------------------------------- the stand-in model
class PromptFollower(BaseLLM):
    """Does what the system prompt says, nothing more.
    'Use <tool> when the request mentions: a, b' -> call the tool whose words match best.
    'Answer format: ...{result}...' -> wrap the tool result. No matching line -> it is lost."""
    name = "prompt-follower"

    def chat(self, messages, tools=None, temperature=0.0, max_tokens=512, json_schema=None):
        system, last = messages[0]["content"], messages[-1]
        usage = {"prompt_tokens": sum(len(str(m["content"]).split()) for m in messages)}
        fmt = re.search(r"Answer format: (.*)", system)
        if last["role"] == "tool":
            text = fmt.group(1).replace("{result}", last["content"]) if fmt else "Done."
            return LLMResponse(text, usage=usage, model=self.name)
        q, best = keys(last["content"]), (0, None)
        for name, cue in re.findall(r"Use (\w+) when the request mentions: (.*)", system):
            spec = next((t for t in tools or [] if t["name"] == name), None)
            if spec and len(q & keys(cue)) > best[0]:
                best = (len(q & keys(cue)), spec)
        if best[1]:
            return LLMResponse("", [{"name": best[1]["name"], "arguments": fill_args(best[1], last["content"])}],
                               usage, self.name)
        refuse = re.search(r"If no tool fits, reply exactly: (.*)", system)
        return LLMResponse(refuse.group(1) if refuse else "Happy to help! (made-up answer)", usage=usage,
                           model=self.name)


def fill_args(spec: dict, text: str) -> dict:
    """Pull arguments out of the request by type: numbers, dates, currency codes, quotes."""
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", text)
    nums = [float(n) for n in re.findall(r"(?<![\d-])\d+(?:\.\d+)?(?![\d-])", text)]
    codes, quoted = re.findall(r"\b[A-Z]{3}\b", text), re.findall(r"'([^']+)'", text)
    out = {}
    for pname, p in spec["parameters"]["properties"].items():
        if p["type"] == "number":
            out[pname] = nums.pop(0) if nums else 0.0
        elif dates:
            out[pname] = dates.pop(0)
        elif codes:
            out[pname] = codes.pop(0)
        else:
            out[pname] = quoted.pop(0) if quoted else text
    return out


# ---------------------------------------------------------------- the builder (meta-agent)
def rank_tools(job: str) -> list[tuple[int, Tool]]:
    """Score every catalogue tool by words shared with the job description."""
    scored = [(len(keys(job) & keys(t.name + " " + t.description)), t) for t in CATALOGUE]
    return sorted([s for s in scored if s[0] >= 2], key=lambda s: -s[0])


def prompt_for(d: dict) -> str:
    lines = [f"You are {d['name']}. Job: {d['job']}", "Rules:"]
    lines += [f"- Use {t} when the request mentions: {', '.join(sorted(keys(by_name(t).description)))}"
              for t in d["tools"]]
    lines += [f"- {r}" for r in d["rules"]]
    lines += [f"Example: {q} -> {a}" for q, a in d["examples"]]
    return "\n".join(lines)


def by_name(name: str) -> Tool:
    return next(t for t in CATALOGUE if t.name == name)


def draft(spec: dict, log: list[str]) -> dict:
    """Generation 1: the smallest agent that could work. One tool, no extra rules."""
    d = {"name": spec["name"], "job": spec["job"], "version": 1, "tools": [], "rules": [],
         "examples": [], "permissions": spec["permissions"], "evals": spec["acceptance"],
         "built_by": "builder-agent", "status": "draft"}
    fits = [t.name for _, t in rank_tools(spec["job"]) if allowed(t, spec, log)]
    d["tools"] = fits[:1]                         # start small; tests will ask for more
    return d


def allowed(t: Tool, spec: dict, log: list[str]) -> bool:
    """The builder cannot grant a permission the spec did not give."""
    if t.writes and "write" not in spec["permissions"]:
        msg = f"{t.name} changes the outside world and the spec grants no 'write': left out, flagged"
        if msg not in log:
            log.append(msg)
        return False
    return True


def build(d: dict) -> Agent:
    return Agent(d["name"], prompt_for(d), [by_name(t) for t in d["tools"]], llm=PromptFollower(), max_steps=3)


def test(d: dict) -> list[dict]:
    """Run the acceptance tests on a fresh agent. A test passes when the expected text is
    in the answer. Tool use outside the definition is impossible: the agent only has those."""
    out = []
    for q, expect in d["evals"]:
        r = build(d).run(q)
        out.append({"q": q, "expect": expect, "got": r.output, "ok": expect in r.output,
                    "used": [s.detail.split("(")[0][5:] for s in r.steps if s.kind == "model"]})
    return out


def repair(d: dict, spec: dict, results: list[dict], log: list[str]) -> list[str]:
    """Read each failure, name its cause, change one thing in the definition."""
    changes = []
    for r in (x for x in results if not x["ok"]):
        if r["expect"] == "OUT OF SCOPE":
            rule = "If no tool fits, reply exactly: OUT OF SCOPE"
            if rule not in d["rules"]:
                d["rules"].append(rule)
                changes.append("added a scope rule (the agent made up an answer)")
        elif not r["used"]:                       # nothing was called: a tool is missing
            for _, t in rank_tools(r["q"] + " " + spec["job"]):
                if t.name not in d["tools"] and keys(r["q"]) & keys(t.name + " " + t.description) \
                        and allowed(t, spec, log):
                    d["tools"].append(t.name)
                    changes.append(f"added tool {t.name}")
                    break
        elif "Answer format: Result: {result}" not in d["rules"]:
            d["rules"].append("Answer format: Result: {result}")
            changes.append("added an answer format (tool ran, result never reached the user)")
    if changes:
        d["version"] += 1
        passed = [(x["q"], x["got"]) for x in results if x["ok"] and x["used"]]
        d["examples"] = passed[:2]                # starter examples = runs that passed
    return changes


def build_agent(spec: dict, folder: Path) -> bool:
    print(f"\n--- building '{spec['name']}': {spec['job']}")
    log: list[str] = []
    d = draft(spec, log)
    for rnd in range(1, MAX_ROUNDS + 1):
        results = test(d)
        marks = " ".join("PASS" if r["ok"] else "FAIL" for r in results)
        print(f"  round {rnd}  v{d['version']}  tools={d['tools']}  tests: {marks}")
        if all(r["ok"] for r in results):
            break
        for r in results:
            if not r["ok"]:
                print(f"      fail: {r['q']!r} -> {r['got']!r} (wanted {r['expect']!r})")
        for c in repair(d, spec, results, log):
            print(f"      repair: {c}")
    ok = all(r["ok"] for r in test(d))
    for line in log:
        print(f"  permission: {line}")
    d["status"] = "awaiting human sign-off" if ok else "failed acceptance, not offered"
    d["examples"] = [(r["q"], r["got"]) for r in test(d) if r["used"]][:2]
    d["instructions"] = prompt_for(d)
    path = folder / f"{d['name']}.agent.json"
    path.write_text(json.dumps(d, indent=2))
    print(f"  wrote {path.name}  ({len(d['instructions'].split())} words of instructions, "
          f"{len(d['tools'])} tools, {len(d['evals'])} evals)  status: {d['status']}")
    return ok


def main() -> None:
    folder = Path(tempfile.mkdtemp(prefix="built_agents_"))
    print(f"Catalogue: {[t.name + ('*' if t.writes else '') for t in CATALOGUE]}   (* = writes)")
    summary = [(s["name"], build_agent(s, folder)) for s in SPECS]
    print("\n=== acceptance summary ===")
    for name, ok in summary:
        print(f"  {name:<12} {'PASS' if ok else 'FAIL'}")
    print(f"  definition files in {folder}")
    first = json.loads((folder / "fx-helper.agent.json").read_text())
    print("\n=== fx-helper instructions, as the builder wrote them ===")
    print(first["instructions"])


if __name__ == "__main__":
    main()
