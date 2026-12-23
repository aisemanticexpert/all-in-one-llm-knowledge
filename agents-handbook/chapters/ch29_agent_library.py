"""Chapter 29 - The agent library.

What it teaches
  An agent library is a folder of agent definition files plus a registry that
  reads them. One file = one agent:

      library/agents/scanner.md
      ---                      <- YAML front matter: the facts ABOUT the agent
      name: scanner               (who it is, when to use it, what it may touch)
      description: ...
      tools: [scan_charts]
      ---
      # Role                   <- Markdown body: the agent's system prompt
      You are the scanner ...

  Part 1  load the folder and validate every file (bad files are reported, not loaded)
  Part 2  indexes: by tag, by role, by tool (the capability index)
  Part 3  find an agent for a task by description match (embedding similarity)
  Part 4  versions: newest production version by default, or pin an old one
  Part 5  instantiate a common.agent.Agent from a definition and run it
  Part 6  publish the definition as an A2A Agent Card (JSON)

Run:  python3 -m chapters.ch29_agent_library
      python3 -m chapters.ch29_agent_library --write-index   (regenerate index.yaml)

What ran for real: file loading, YAML parsing, pydantic validation, the indexes,
the embedding search (offline hash embedder), instantiation, the agent loop and
the scan tool on the seeded synthetic market.
What is scripted: the model (ScriptedLLM). With a real model the same Agent
object runs unchanged; set LLM_PROVIDER and pass llm_for=lambda tier: get_llm().

Experiment: copy scanner.md to my-agent.md, change name and description, run
again and search for it. Remove `scan_charts` from TOOLBOX and watch the
registry refuse to build the scanner. Break a file (name: My_Agent) and read
the validation report.
Education, not investment advice. The tickers are made up.
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from common.agent import Agent, ScriptedLLM, Tool, tool
from common.embeddings import get_embedder
from common.market import get_prices
from common.scanner import scan

ROOT = Path(__file__).resolve().parent.parent
AGENTS_DIR = ROOT / "library" / "agents"
PROMPT_INDEX = ROOT / "library" / "prompts" / "index.yaml"
SKILLS_DIR = ROOT / "library" / "skills"
NAME_RE = r"^[a-z0-9]+(-[a-z0-9]+)*$"          # same rule the Agent Skills spec uses for names
SEMVER_RE = r"^\d+\.\d+\.\d+$"


# ------------------------------------------------------------ the definition
class AgentDef(BaseModel):
    """One agent definition file, after parsing. Unknown keys are an error here
    (extra='forbid') so a misspelled field name fails loudly instead of being
    ignored, which is what Claude Code does with unknown subagent fields."""
    model_config = {"extra": "forbid"}

    name: str = Field(pattern=NAME_RE, max_length=64)
    description: str = Field(min_length=60, max_length=1024)   # what it does AND when to use it
    version: str = Field(pattern=SEMVER_RE)
    status: Literal["draft", "production", "deprecated"]
    role: Literal["coordinator", "worker", "coworker", "mentor", "grader"]
    model: Literal["fast", "balanced", "strong"]              # a tier, never a model name
    tools: list[str]
    skills: list[str]
    prompt: str | None                                        # "<prompt name>@<label>" or null
    inputs: dict[str, str] = Field(min_length=1)
    outputs: dict[str, str] = Field(min_length=1)
    max_steps: int = Field(ge=1, le=30)
    owner: str = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    examples: list[str] = []
    body: str = Field(min_length=200)                         # the system prompt
    path: str = ""

    @field_validator("skills")
    @classmethod
    def skill_names(cls, v):
        bad = [s for s in v if not re.match(NAME_RE, s)]
        if bad:
            raise ValueError(f"skill names must be lowercase-hyphen: {bad}")
        return v

    @property
    def key(self) -> tuple[int, ...]:
        return tuple(int(x) for x in self.version.split("."))

    @property
    def search_text(self) -> str:
        # what a caller's task is compared with: the description carries most of the weight
        return " ".join([self.description, *self.examples, *self.tags])


def parse_definition(text: str) -> tuple[dict, str]:
    """Split '---\\nyaml\\n---\\nbody'. The front matter must start on line 1."""
    if not text.startswith("---\n"):
        raise ValueError("front matter must start on line 1 with ---")
    try:
        _, fm, body = text.split("---\n", 2)
    except ValueError:
        raise ValueError("front matter is not closed with a second ---") from None
    meta = yaml.safe_load(fm)
    if not isinstance(meta, dict):
        raise ValueError("front matter is not a YAML mapping")
    return meta, body.strip()


# ------------------------------------------------------------ the registry
class AgentRegistry:
    def __init__(self, folder: Path = AGENTS_DIR, prompt_index: Path = PROMPT_INDEX):
        self.folder = Path(folder)
        self.defs: dict[str, dict[str, AgentDef]] = defaultdict(dict)   # name -> version -> def
        self.errors: list[tuple[str, str]] = []                          # (file, reason)
        self.warnings: list[tuple[str, str]] = []
        self.by_tag: dict[str, set[str]] = defaultdict(set)
        self.by_role: dict[str, set[str]] = defaultdict(set)
        self.by_tool: dict[str, set[str]] = defaultdict(set)
        self._prompts = self._load_prompt_index(prompt_index)
        self._embedder = get_embedder()
        self._names: list[str] = []
        self._vectors = np.zeros((0, 1))
        self.load()

    @staticmethod
    def _load_prompt_index(path: Path) -> dict | None:
        if not path.exists():
            return None                       # no prompt library next to us: skip that check
        return yaml.safe_load(path.read_text()).get("prompts", {})

    # -- Part 1: load + validate
    def load(self) -> None:
        for f in sorted(self.folder.rglob("*.md")):         # recursive, like .claude/agents/
            if f.name.lower() == "readme.md":
                continue
            rel = str(f.relative_to(self.folder))
            try:
                meta, body = parse_definition(f.read_text())
                d = AgentDef(**meta, body=body, path=rel)
                self._cross_checks(d, f)
            except ValidationError as e:
                for err in e.errors():
                    self.errors.append((rel, f"{'.'.join(map(str, err['loc']))}: {err['msg']}"))
                continue
            except ValueError as e:
                self.errors.append((rel, str(e)))
                continue
            self.defs[d.name][d.version] = d
        self._build_indexes()

    def _cross_checks(self, d: AgentDef, f: Path) -> None:
        """Checks that need more than one file."""
        if d.version in self.defs.get(d.name, {}):
            raise ValueError(f"duplicate {d.name} {d.version} (also in {self.defs[d.name][d.version].path})")
        stem = f.stem.split("@")[0]                          # researcher@1.0.0.md -> researcher
        if stem != d.name:
            raise ValueError(f"file name '{f.stem}' does not match name '{d.name}'")
        if d.prompt and self._prompts is not None:
            pname, _, label = d.prompt.partition("@")
            entry = self._prompts.get(pname)
            if entry is None:
                raise ValueError(f"prompt '{pname}' is not in the prompt library")
            if label and label != "latest" and label not in entry.get("labels", {}):
                raise ValueError(f"prompt '{pname}' has no label '{label}'")
        if SKILLS_DIR.exists() and any(SKILLS_DIR.iterdir()):   # a warning: skills ship separately
            for s in d.skills:
                if not (SKILLS_DIR / s / "SKILL.md").exists():
                    self.warnings.append((f.name, f"skill '{s}' is not in library/skills"))

    def _build_indexes(self) -> None:
        for m in (self.by_tag, self.by_role, self.by_tool):
            m.clear()
        current = [self.get(n) for n in sorted(self.defs)]
        for d in current:
            for t in d.tags:
                self.by_tag[t].add(d.name)
            for t in d.tools:
                self.by_tool[t].add(d.name)
            self.by_role[d.role].add(d.name)
        # one vector per agent, computed once at load: search is then one matrix product
        self._names = [d.name for d in current]
        if current:
            self._vectors = self._embedder.encode([d.search_text for d in current])

    # -- Part 4: versions
    def get(self, name: str, version: str | None = None) -> AgentDef:
        if name not in self.defs:
            raise KeyError(f"no agent named '{name}'")
        versions = self.defs[name]
        if version:                                           # a pin always wins, even on deprecated
            if version not in versions:
                raise KeyError(f"{name} has versions {sorted(versions)}, not {version}")
            return versions[version]
        live = [d for d in versions.values() if d.status == "production"] or list(versions.values())
        return max(live, key=lambda d: d.key)

    # -- Part 3: discovery
    def find(self, task: str, k: int = 3, min_score: float = 0.30) -> list[tuple[str, float]]:
        """Rank agents by cosine similarity between the task and each description.
        Returns [] when nothing clears min_score: 'no route' is a valid answer.
        0.30 was set by looking at scores on the tasks in part 3 (right agents
        score 0.42 or more, an unrelated request 0.22). A new embedder or a new
        library needs its own threshold, measured on labelled tasks."""
        q = self._embedder.encode(task)
        scores = self._vectors @ q                            # vectors are unit length
        order = np.argsort(-scores)[:k]
        return [(self._names[i], round(float(scores[i]), 3)) for i in order if scores[i] >= min_score]

    # -- Part 5: definition -> running agent
    def instantiate(self, name: str, toolbox: dict[str, Tool],
                    llm_for: Callable[[str], object], version: str | None = None) -> Agent:
        d = self.get(name, version)
        missing = [t for t in d.tools if t not in toolbox]
        if missing:                                           # fail closed: never run with fewer tools
            raise LookupError(f"{name} needs tools the app did not provide: {missing}")
        return Agent(name=d.name, instructions=d.body, tools=[toolbox[t] for t in d.tools],
                     llm=llm_for(d.model), max_steps=d.max_steps)

    # -- Part 6: the public face
    def agent_card(self, name: str, base_url: str) -> dict:
        """A2A v1.0 Agent Card built from the definition. The card says what the
        agent does and where to reach it; the system prompt stays private."""
        d = self.get(name)
        return {
            "name": d.name, "description": d.description, "version": d.version,
            "supportedInterfaces": [{"url": f"{base_url}/agents/{d.name}",
                                     "protocolBinding": "HTTP+JSON", "protocolVersion": "1.0"}],
            "capabilities": {"streaming": False, "pushNotifications": False},
            "defaultInputModes": ["text/plain"], "defaultOutputModes": ["application/json"],
            "skills": [{"id": d.name, "name": d.name.replace("-", " "), "description": d.description,
                        "tags": d.tags, "examples": d.examples}],
        }

    def index(self) -> dict:
        """The catalogue: one short entry per agent, generated from the files."""
        out = {}
        for n in sorted(self.defs):
            d = self.get(n)
            out[n] = {"description": d.description.split(". ")[0] + ".", "role": d.role, "model": d.model,
                      "version": d.version, "versions": sorted(self.defs[n], key=lambda v: tuple(map(int, v.split(".")))),
                      "tools": d.tools, "skills": d.skills, "tags": d.tags, "file": d.path}
        return {"library": "agents-handbook-agents", "schema": 1, "agents": out}


INDEX_HEADER = ("# Agent library index. GENERATED from the .md files by\n"
                "#   python3 -m chapters.ch29_agent_library --write-index\n"
                "# Do not edit by hand: edit the agent file and regenerate.\n")


def index_text(reg: AgentRegistry) -> str:
    return INDEX_HEADER + yaml.safe_dump(reg.index(), sort_keys=False, width=110)


# ------------------------------------------------------------ the app side: tools + models
PRICES = get_prices()


@tool
def scan_charts() -> dict:
    """Run the five chart rules over every liquid chart. Returns matches, most traded first."""
    r = scan(PRICES)
    return {"as_of": r["as_of"], "scanned": r["scanned"],
            "hits": [{"symbol": h["symbol"], "close": round(h["close"], 2), "setups": h["setups"]}
                     for h in r["hits"]]}


@tool
def asset_stats(tickers: list) -> dict:
    """One-year return and annualised volatility (in %) for each ticker."""
    out = {}
    for t in tickers:
        c = PRICES.close[-253:, PRICES.tickers.index(t)]
        d = c[1:] / c[:-1] - 1
        out[t] = {"return_pct": round(float(c[-1] / c[0] - 1) * 100, 1),
                  "vol_pct": round(float(d.std(ddof=1)) * 252 ** 0.5 * 100, 1)}
    return out


@tool
def risk_metrics(weights: dict) -> dict:
    """Annualised volatility (in %) of a weighted portfolio over the last year."""
    idx = [PRICES.tickers.index(t) for t in weights]
    c = PRICES.close[-253:, idx]
    port = (c[1:] / c[:-1] - 1) @ np.array(list(weights.values()))
    return {"vol_pct": round(float(port.std(ddof=1)) * 252 ** 0.5 * 100, 1), "days": 252}


# The app decides which real functions stand behind the tool NAMES in the files.
TOOLBOX: dict[str, Tool] = {t.name: t for t in (scan_charts, asset_stats, risk_metrics)}

NOTE = ("A scan is a list of charts that match a rule, not a list of stocks to buy. "
        "Education, not investment advice.")


def scanner_brain(messages: list[dict]) -> str:
    """Stands in for the model's second turn: read the tool result, apply the
    request filter, answer in the output contract."""
    res = json.loads(next(m["content"] for m in reversed(messages) if m["role"] == "tool"))
    ask = next(m["content"] for m in messages if m["role"] == "user").lower()
    words = {"breaking out": "breakout_20d", "breakout": "breakout_20d", "flag": "bull_flag",
             "reclaim": "reclaim_ma20", "oversold": "oversold", "bounce": "oversold_bounce"}
    wanted = {rule for word, rule in words.items() if word in ask}
    hits = [h for h in res["hits"] if not wanted or set(h["setups"]) & wanted]
    return json.dumps({"as_of": res["as_of"], "scanned": res["scanned"], "matches": hits, "note": NOTE})


def llm_for(tier: str):
    """Tier -> model client. The library says 'fast'; the deployment decides
    which model that is today. Offline every tier gets the same scripted model."""
    return ScriptedLLM([{"tool": "scan_charts", "args": {}}, scanner_brain])


# ------------------------------------------------------------ demo parts
def part1_load(reg: AgentRegistry) -> None:
    print("PART 1  load and validate", reg.folder.relative_to(ROOT))
    n_files = sum(len(v) for v in reg.defs.values())
    print(f"  {n_files} definition files, {len(reg.defs)} agents, {len(reg.errors)} errors, "
          f"{len(reg.warnings)} warnings")
    for f, why in reg.warnings:
        print(f"  warning {f}: {why}")
    print(f"  {'name':<19}{'ver':<7}{'role':<12}{'model':<9}{'tools':<46}skills")
    for n in sorted(reg.defs):
        d = reg.get(n)
        print(f"  {d.name:<19}{d.version:<7}{d.role:<12}{d.model:<9}{', '.join(d.tools) or '(none)':<46}"
              f"{', '.join(d.skills) or '-'}")
    # show the validator catching mistakes, on throwaway files so the real library stays clean
    with tempfile.TemporaryDirectory() as tmp:
        good = (AGENTS_DIR / "scanner.md").read_text()
        (Path(tmp) / "My_Agent.md").write_text(good.replace("name: scanner", "name: My_Agent"))
        (Path(tmp) / "vague.md").write_text(
            good.replace("name: scanner", "name: vague").replace(
                re.search(r"description: .*", good).group(0), "description: Helps with charts."))
        (Path(tmp) / "typo.md").write_text(good.replace("name: scanner", "name: typo").replace("tools:", "tool:"))
        (Path(tmp) / "notes.md").write_text("just some notes, no front matter\n")
        bad = AgentRegistry(Path(tmp))
        print("  four broken files in a temp folder:")
        seen = set()
        for f, why in bad.errors:
            if f not in seen or "tool" in why:
                print(f"    {f:<13} {why[:86]}")
            seen.add(f)


def part2_indexes(reg: AgentRegistry) -> None:
    print("\nPART 2  indexes built at load time")
    print("  by role :", {r: sorted(v) for r, v in sorted(reg.by_role.items()) if r != "worker"})
    print("  by tag  : finance ->", sorted(reg.by_tag["finance"]))
    print("            review  ->", sorted(reg.by_tag["review"]))
    print("  by tool : risk_metrics ->", sorted(reg.by_tool["risk_metrics"]), "(who may call it)")
    no_tools = sorted(n for n in reg.defs if not reg.get(n).tools)
    print("  agents with no tools at all:", no_tools)
    drift = "in sync" if (AGENTS_DIR / "index.yaml").exists() and \
        (AGENTS_DIR / "index.yaml").read_text() == index_text(reg) else "OUT OF DATE: run --write-index"
    print("  index.yaml vs the files:", drift)


def part3_find(reg: AgentRegistry) -> None:
    print("\nPART 3  find an agent for a task (cosine similarity, task vs description)")
    tasks = ["Which charts are breaking out or oversold today? Build a watchlist.",
             "Score this answer against the rubric and quote the evidence.",
             "Is this proposal inside the volatility limit? List every breach.",
             "Review the draft note before it goes to the client.",
             "Read the notes and find what shrinkage assumes, with sources.",
             "Book me a flight to Lisbon on Friday."]
    for t in tasks:
        hits = reg.find(t)
        best = f"{hits[0][0]} ({hits[0][1]})" if hits else "NO ROUTE (best score under 0.30)"
        runner = f"   next: {hits[1][0]} ({hits[1][1]})" if len(hits) > 1 else ""
        print(f"  {t[:58]:<58} -> {best}{runner}")


def part4_versions(reg: AgentRegistry) -> None:
    print("\nPART 4  versions")
    new, old = reg.get("researcher"), reg.get("researcher", "1.0.0")
    print(f"  get('researcher')          -> {new.version} [{new.status}] tools={new.tools} file={new.path}")
    print(f"  get('researcher', '1.0.0') -> {old.version} [{old.status}] tools={old.tools} file={old.path}")
    print(f"  what changed: tools +{sorted(set(new.tools) - set(old.tools))}, "
          f"outputs +{sorted(set(new.outputs) - set(old.outputs))}, max_steps {old.max_steps} -> {new.max_steps}")
    try:
        reg.get("researcher", "3.0.0")
    except KeyError as e:
        print("  get('researcher', '3.0.0') ->", str(e).strip('"'))


def part5_run(reg: AgentRegistry) -> None:
    print("\nPART 5  instantiate from the file and run")
    staffed, blocked = [], []
    for n in sorted(reg.defs):
        try:
            reg.instantiate(n, TOOLBOX, llm_for)
            staffed.append(n)
        except LookupError as e:
            blocked.append((n, str(e).split(": ")[1]))
    print(f"  this app's toolbox: {sorted(TOOLBOX)}")
    print(f"  can build: {staffed}")
    print(f"  refused  : {blocked[0][0]} (missing {blocked[0][1]}) and {len(blocked) - 1} more")

    task = "Which charts are breaking out or oversold today?"
    name = reg.find(task)[0][0]
    agent = reg.instantiate(name, TOOLBOX, llm_for)
    d = reg.get(name)
    print(f"  task: {task!r} -> {name} {d.version}, tier '{d.model}', "
          f"{len(agent.tools)} tool, prompt {len(agent.instructions.split())} words")
    res = agent.run(task)
    for line in res.trace().splitlines():
        print("   ", line[:104])
    out = json.loads(res.output)
    missing = set(d.outputs) - set(out)                      # the definition's contract, checked
    print(f"  output keys {sorted(out)} vs contract: {'OK' if not missing else 'missing ' + str(missing)}")
    for m in out["matches"]:
        print(f"    {m['symbol']:<5} {m['close']:>8.2f}  {', '.join(m['setups'])}")
    print("   ", out["note"])


def part6_card(reg: AgentRegistry) -> None:
    print("\nPART 6  A2A Agent Card for the scanner (what other systems see)")
    card = reg.agent_card("scanner", "https://agents.example.com")
    text = json.dumps(card, indent=1)
    for k, v in card.items():                                # one line per top-level field
        line = json.dumps(v)
        print(f"  {k:<20} {line if len(line) <= 82 else line[:79] + '...'}")
    print(f"  card size {len(text.encode())} bytes (one public registry caps cards at 10 KB); "
          f"the {len(reg.get('scanner').body.split())}-word system prompt is not in it")


def main() -> None:
    reg = AgentRegistry()
    if "--write-index" in sys.argv:
        (AGENTS_DIR / "index.yaml").write_text(index_text(reg))
        print(f"wrote {AGENTS_DIR / 'index.yaml'} with {len(reg.defs)} agents")
        return
    if reg.errors:                                           # the real library must be clean
        for f, why in reg.errors:
            print(f"ERROR {f}: {why}")
        raise SystemExit(1)
    part1_load(reg)
    part2_indexes(reg)
    part3_find(reg)
    part4_versions(reg)
    part5_run(reg)
    part6_card(reg)


if __name__ == "__main__":
    main()
