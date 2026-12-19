"""Chapter 25 - A prompt library (registry) with versions, labels and evals.

What it teaches
  Prompts change model behaviour as much as code does, so treat them like
  code: name them, version them, review them, test them, roll them back.
  The pattern used by Langfuse (labels) and the MLflow Prompt Registry
  (aliases) is the same:

      immutable versions  v1  v2  v3      <- never edited after publishing
      movable labels      production -> v2,  staging -> v3

  Apps ask for "rag_answer@production". Promotion and rollback = moving a
  label, no code deploy.

Files: prompts/*.yaml (one file per prompt).
Run:   python3 -m chapters.ch25_prompt_library
"""
from __future__ import annotations

import copy
import datetime as dt
import hashlib
import re
from pathlib import Path

import numpy as np
import yaml

from common.corpus import DOCS, QA
from common.embeddings import get_embedder
from common.llm import get_llm

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
VAR = re.compile(r"{{\s*(\w+)\s*}}")


class PromptRegistry:
    def __init__(self, folder: Path = PROMPT_DIR):
        self.prompts = {}
        for f in sorted(folder.glob("*.yaml")):
            d = yaml.safe_load(f.read_text())
            self.prompts[d["name"]] = d
        self.audit: list[str] = []

    # -- read side ---------------------------------------------------------
    def get(self, name: str, label: str = "production", version: int | None = None) -> dict:
        p = self.prompts[name]
        v = version if version is not None else p["labels"][label]   # KeyError = no silent fallback
        return next(x for x in p["versions"] if x["version"] == v)

    def render(self, name: str, label: str = "production", version: int | None = None, **values) -> tuple[str, str]:
        v = self.get(name, label, version)
        missing = set(VAR.findall(v["template"])) - set(values)
        if missing:
            raise ValueError(f"missing variables {missing} for {name} v{v['version']}")
        text = VAR.sub(lambda m: str(values[m.group(1)]), v["template"])
        return text, f"{name}@v{v['version']}"            # the ref goes into every trace / log

    # -- write side ----------------------------------------------------------
    def publish(self, name: str, template: str, commit: str, author: str) -> int:
        p = self.prompts[name]
        new_v = max(x["version"] for x in p["versions"]) + 1
        p["versions"].append({"version": new_v, "created": str(dt.date.today()), "author": author,
                              "commit": commit, "variables": sorted(set(VAR.findall(template))),
                              "template": template,
                              "sha": hashlib.sha256(template.encode()).hexdigest()[:10]})
        self.audit.append(f"publish {name} v{new_v} by {author}: {commit}")
        return new_v

    def set_label(self, name: str, label: str, version: int, who: str):
        old = self.prompts[name]["labels"].get(label)
        self.prompts[name]["labels"][label] = version
        self.audit.append(f"label {name}:{label} v{old} -> v{version} by {who}")


# ------------------------------------------------------------ evaluation
def fact_recall(pred: str, gold: str) -> float:
    """Share of the gold answer's words that appear in the prediction.
    Simple, transparent, good enough to compare two prompt versions."""
    p = set(re.findall(r"[a-z0-9]+", pred.lower().replace(",", "")))
    g = re.findall(r"[a-z0-9]+", gold.lower().replace(",", ""))
    return sum(w in p for w in g) / len(g)


def evaluate(reg: PromptRegistry, version: int) -> float:
    """Run the golden QA set through retrieval + this prompt version."""
    emb, llm = get_embedder(), get_llm()
    texts = [d["text"] for d in DOCS]
    X = emb.encode(texts)
    scores = []
    for item in QA:
        best = int(np.argmax(X @ emb.encode(item["q"])))       # top-1 retrieval
        prompt, _ = reg.render("rag_answer", version=version, question=item["q"], context=texts[best])
        answer = llm.complete(prompt)
        scores.append(fact_recall(answer, item["a"]))
    return float(np.mean(scores))


def main():
    reg = PromptRegistry()
    print("== prompts in the library:", list(reg.prompts))
    text, ref = reg.render("rag_answer", question="Is flood covered?", context="Flood is excluded.")
    print(f"\n== render rag_answer@production -> {ref}\n{text}")

    print("== A/B evaluation on the golden QA set (fact recall)")
    results = {v["version"]: evaluate(reg, v["version"]) for v in reg.prompts["rag_answer"]["versions"]}
    for v, s in results.items():
        label = [k for k, x in reg.prompts["rag_answer"]["labels"].items() if x == v]
        print(f"   v{v} {str(label):<16} score = {s:.2f}")

    winner = max(results, key=results.get)
    if winner != reg.prompts["rag_answer"]["labels"]["production"]:
        reg.set_label("rag_answer", "production", winner, who="eval-gate")
    print("\n== promote the winner, then a bad v3 and a rollback")
    bad = copy.deepcopy(reg.get("rag_answer", version=winner)["template"]).replace(
        "Context:", "Notes:")              # a 'harmless' wording change...
    v3 = reg.publish("rag_answer", bad, commit="reword header", author="intern")
    s3 = evaluate(reg, v3)
    print(f"   v{v3} score = {s3:.2f}  (the wording change broke grounding)")
    if s3 < results[winner]:
        print("   eval gate: v3 NOT promoted; production stays on", f"v{winner}")
    else:
        reg.set_label("rag_answer", "production", v3, who="eval-gate")
    print("\n== audit log")
    for line in reg.audit:
        print("  ", line)
    try:
        reg.render("claim_triage")
    except ValueError as e:
        print("\n== missing variable is caught before any API call:", e)


if __name__ == "__main__":
    main()
