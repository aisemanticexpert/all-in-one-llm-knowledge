"""Chapter 36 - Agent Skills: discover, validate, select, load, run.

A skill is a FOLDER:  my-skill/SKILL.md  (+ optional scripts/, references/, assets/)
SKILL.md = YAML front matter (name, description) + Markdown instructions.

Progressive disclosure, 3 levels (this is the whole trick):
  L1  at startup   only `name: description` of every skill  (~100 tokens each)
  L2  when chosen  the SKILL.md body                         (< 5,000 tokens)
  L3  when needed  scripts run / reference files read        (0 tokens for code that runs)
So 50 installed skills cost ~5k tokens, not 250k.

Spec limits checked here (agentskills.io):
  name        1-64 chars, a-z 0-9 and single hyphens, must equal the folder name
  description 1-1024 chars, says WHAT it does and WHEN to use it
  body        keep under 500 lines

Run:  python3 -m chapters.ch36_skills
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from common.embeddings import get_embedder

ROOT = Path(__file__).resolve().parent.parent / "skills"
NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass
class Skill:
    name: str
    description: str
    path: Path
    body: str | None = None          # loaded lazily (level 2)

    def tokens_l1(self) -> int:
        return len(f"- {self.name}: {self.description}") // 4


def parse(md: Path) -> tuple[dict, str]:
    text = md.read_text()
    if not text.startswith("---"):
        raise ValueError(f"{md}: missing YAML front matter")
    _, front, body = text.split("---", 2)
    return yaml.safe_load(front), body.strip()


def validate(meta: dict, folder: str, body: str) -> list[str]:
    errs = []
    name, desc = meta.get("name", ""), meta.get("description", "")
    if not (1 <= len(name) <= 64) or not NAME_RE.match(name):
        errs.append("name must be 1-64 chars of a-z, 0-9 and single hyphens")
    if name != folder:
        errs.append(f"name '{name}' must match folder '{folder}'")
    if not (1 <= len(desc) <= 1024):
        errs.append("description must be 1-1024 chars")
    if "use when" not in desc.lower():
        errs.append("description should say WHEN to use it ('Use when ...')")
    if body.count("\n") > 500:
        errs.append("body over 500 lines: move detail into references/")
    return errs


def discover(root: Path = ROOT) -> list[Skill]:
    skills = []
    for md in sorted(root.glob("*/SKILL.md")):
        meta, body = parse(md)
        errs = validate(meta, md.parent.name, body)
        status = "ok" if not errs else "; ".join(errs)
        print(f"  found {md.parent.name:28s} -> {status}")
        if not errs:
            skills.append(Skill(meta["name"], meta["description"], md.parent))
    return skills


def level1_prompt(skills: list[Skill]) -> str:
    """What goes into the system prompt at startup. Bodies are NOT included."""
    return "Available skills (load one with load_skill(name)):\n" + \
        "\n".join(f"- {s.name}: {s.description}" for s in skills)


def select(request: str, skills: list[Skill], threshold: float = 0.08) -> Skill | None:
    """The description is the routing signal. A real agent lets the LLM pick from
    the level-1 list; here we use embedding similarity + a threshold, and return
    None (no skill) when nothing is close enough. The threshold is tuned for the
    offline hash embedder; trained embeddings give higher scores (try ~0.3)."""
    emb = get_embedder()
    q = emb.encode(request)
    scored = [(float(emb.encode(s.description) @ q), s) for s in skills]
    for sc, s in scored:
        print(f"    similarity {sc:.3f}  {s.name}")
    best_score, best = max(scored, key=lambda x: x[0])
    return best if best_score >= threshold else None


def load(skill: Skill) -> str:
    """Level 2: read the body only now."""
    _, skill.body = parse(skill.path / "SKILL.md")
    return skill.body


def run_script(skill: Skill, script: str, *args: str) -> dict:
    """Level 3: run bundled code. Only its OUTPUT enters the context."""
    out = subprocess.run([sys.executable, str(skill.path / "scripts" / script), *args],
                         capture_output=True, text=True, timeout=30, check=True)
    return json.loads(out.stdout)


def main() -> None:
    print("1. discover + validate")
    skills = discover()
    l1 = level1_prompt(skills)
    print("\n2. level-1 system prompt (" + str(sum(s.tokens_l1() for s in skills)) + " tokens):")
    print(l1)

    request = ("FNOL: kitchen fire at 12 Oak St on 3 March, house damaged, "
               "no injuries, estimate 18000 dollars. How should we route this new claim?")
    print(f"\n3. select a skill for: {request[:70]}...")
    skill = select(request, skills)
    if skill is None:
        print("   no skill matched; answer normally")
        return
    print(f"   -> {skill.name}")

    body = load(skill)
    print(f"\n4. level-2 body loaded ({len(body) // 4} tokens, {body.count(chr(10)) + 1} lines)")
    print("   " + body.splitlines()[0])

    # Step 1 of the skill (extraction) is LLM work; we hard-code its output here.
    fnol = {"loss_date": "2026-03-03", "cause": "fire", "location": "12 Oak St",
            "injuries": False, "amount": 18000, "line": None}
    result = run_script(skill, "score_severity.py", json.dumps(fnol))
    print(f"\n5. level-3 script score_severity.py -> {result}")
    lob = "Homeowners" if re.search(r"house|kitchen|roof", request, re.I) else "unknown"
    print(f"   final: severity={result['severity']}, line={lob}, queue={result['queue']}")

    print("\n6. second skill, check_citations.py on a draft answer:")
    other = next(s for s in skills if s.name == "rag-answer-with-citations")
    draft = "The hurricane deductible is 2 percent [pol-002]. It replaces the standard deductible."
    print("  ", run_script(other, "check_citations.py", draft, "pol-001,pol-002"))


if __name__ == "__main__":
    main()
