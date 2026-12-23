"""Chapter 32 - Testing skills: an offline eval harness for the skill library.

What it teaches
  A skill is tested like any other change: the same task is run WITH the skill
  and WITHOUT it (the baseline), each run is graded against written assertions,
  and the two pass rates are compared. A second, separate test asks whether the
  skill's description makes it trigger on the right requests.

  Part 1  load the eval cases       library/skills/<skill>/evals/<case>/
                                    prompt.md + case.yaml + graders/NN-*.md + files/
  Part 2  run each case twice       with_skill and without_skill
  Part 3  grade                     every assertion -> {text, passed, evidence}
  Part 4  benchmark                 pass rate, time, tokens, delta; analyst notes
  Part 5  trigger eval              description vs should / should-not queries,
                                    60/40 train/test split, precision and recall

Run:  python3 -m chapters.ch32_skill_evals
      python3 -m chapters.ch32_skill_evals --skill chart-scan-daily
      python3 -m chapters.ch32_skill_evals --workspace /tmp/ws   # keep the run files

What is real here and what is a stand-in
  Real: the case folders (the format `claude plugin eval` reads), the skill
  scripts (they are executed), the grading and benchmark file shapes, the
  train/test discipline of the trigger eval.
  Stand-in: the "agent". With the skill it does what SKILL.md's quick start
  says (runs the bundled script on the input files). Without the skill it is
  common.llm.get_llm(), a mock offline. So the pass rates below measure the
  harness and the scripts, not a model. With a real model you would start two
  agent runs per case in the same turn and feed their outputs into grade().
  Stand-in: the trigger scorer is the hash embedder in common/embeddings.py.
  A real trigger eval asks the model itself, 3 times per query.

Experiment: edit one grader file, or blank a skill's description, and rerun.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import yaml

from common.embeddings import cosine, get_embedder
from common.llm import get_llm

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "library" / "skills"
WORKSPACE = ROOT / "library" / "skills-workspace"      # trigger query sets live here
CHARS_PER_TOKEN = 4          # rough English average; good enough to compare two runs
TRAIN_SHARE = 0.6            # 60% of queries tune the threshold, 40% are held out


def say(stage: str):
    print(f"\n{'=' * 8} {stage} {'=' * max(4, 62 - len(stage))}")


# ------------------------------------------------------------ part 1: load
def front_matter(text: str) -> tuple[dict, str]:
    """Split '---\\nyaml\\n---\\nbody' into (dict, body)."""
    m = re.match(r"^---\n(.*?)\n---\n?(.*)$", text, re.S)
    return (yaml.safe_load(m.group(1)) or {}, m.group(2)) if m else ({}, text)


def load_skill(folder: Path) -> dict:
    meta, body = front_matter((folder / "SKILL.md").read_text())
    return {"name": meta["name"], "description": meta["description"], "body": body, "dir": folder}


def load_cases(skill_dir: Path) -> list[dict]:
    cases = []
    for d in sorted(p for p in (skill_dir / "evals").iterdir() if (p / "case.yaml").exists()):
        _, prompt = front_matter((d / "prompt.md").read_text())      # drop the settings block
        prompt = prompt.strip()
        files = []
        m = re.search(r"^Input files:\s*(.+)$", prompt, re.M)        # order matters to the script
        if m:
            files = [d / "files" / f.strip() for f in m.group(1).split(",")]
        graders = [front_matter(g.read_text())[1].strip() for g in sorted((d / "graders").glob("*.md"))]
        cases.append({"name": d.name, "prompt": prompt, "files": files, "assertions": graders,
                      "expected": yaml.safe_load((d / "case.yaml").read_text())["expected_outcome"].strip()})
    return cases


# ------------------------------------------------------------ part 2: run
def tokens(*texts: str) -> int:
    return sum(len(t) for t in texts) // CHARS_PER_TOKEN


def run_with_skill(skill: dict, case: dict) -> dict:
    """Stand-in agent that follows the skill: run the quick-start script on the inputs."""
    m = re.search(r"```bash\n\s*python (scripts/\S+\.py)", skill["body"])
    t0 = time.perf_counter()
    if not m:
        out = "(the stand-in agent found no quick-start script in SKILL.md)"
    else:
        r = subprocess.run([sys.executable, str(skill["dir"] / m.group(1)), *map(str, case["files"])],
                           capture_output=True, text=True, timeout=60, cwd=ROOT)
        # A script that refuses its input explains why on stderr; the agent relays that.
        out = r.stdout if r.returncode == 0 else r.stderr
    # Level 1 + level 2 of progressive disclosure are in context, then the script's output.
    return {"output": out.strip(), "seconds": time.perf_counter() - t0,
            "tokens": tokens(skill["description"], skill["body"], case["prompt"], out)}


def run_without_skill(case: dict) -> dict:
    """Baseline: the same prompt and files, no skill. Offline this is the mock model."""
    t0 = time.perf_counter()
    attached = "".join(f"\n\n[{f.name}]\n{f.read_text()[:400]}" for f in case["files"])
    reply = get_llm().chat([{"role": "user", "content": case["prompt"] + attached}]).text
    return {"output": reply.strip(), "seconds": time.perf_counter() - t0,
            "tokens": tokens(case["prompt"], attached, reply)}


# ------------------------------------------------------------ part 3: grade
def grade(assertion: str, output: str) -> dict:
    """Check one assertion. Returns the grading.json fields: text, passed, evidence.

    Offline we can only check assertions that quote the exact text they look for:
        ... contains the text "X"          ... does not contain the text "X"
        ... does not contain the word "X"  (whole word, any case)
    Anything else needs a judge model that reads the output; passed stays None.
    """
    quoted = [q.replace('\\"', '"') for q in re.findall(r'"((?:[^"\\]|\\.)*)"', assertion)]
    low = output.lower()
    if not quoted or "contain" not in assertion:
        return {"text": assertion, "passed": None, "evidence": "needs a judge model (no quoted text to look for)"}
    if "does not contain the word" in assertion:
        hits = [q for q in quoted if re.search(rf"\b{re.escape(q.lower())}\w*", low)]
        ok, ev = not hits, (f"found the word {hits[0]!r}" if hits else f"no word {quoted[0]!r} in the output")
    elif "does not contain" in assertion:
        hits = [q for q in quoted if q.lower() in low]
        ok, ev = not hits, (f"found {hits[0]!r}" if hits else f"{quoted[0]!r} is absent")
    else:
        missing = [q for q in quoted if q.lower() not in low]
        if missing:
            ok, ev = False, f"{missing[0][:50]!r} not found; output starts {output[:50]!r}"
        else:
            i = low.index(quoted[0].lower())
            line = output[output.rfind("\n", 0, i) + 1:].split("\n")[0]
            ok, ev = True, f"found in line: {line[:70]!r}"
    return {"text": assertion, "passed": ok, "evidence": ev}


def grade_run(case: dict, run: dict) -> dict:
    exps = [grade(a, run["output"]) for a in case["assertions"]]
    scored = [e for e in exps if e["passed"] is not None]
    passed = sum(e["passed"] for e in scored)
    return {"expectations": exps,
            "summary": {"passed": passed, "failed": len(scored) - passed, "total": len(scored),
                        "pass_rate": round(passed / len(scored), 2) if scored else None,
                        "needs_judge": len(exps) - len(scored)}}


# ------------------------------------------------------------ part 4: benchmark
def stat(xs: list[float]) -> dict:
    return {"mean": round(statistics.mean(xs), 3), "stddev": round(statistics.pstdev(xs), 3),
            "min": round(min(xs), 3), "max": round(max(xs), 3)}


def benchmark(skill: dict, cases: list[dict], out_dir: Path) -> dict:
    """Run every case in both configurations and write the skill-creator workspace layout."""
    runs = []
    for case in cases:
        cdir = out_dir / skill["name"] / "iteration-1" / case["name"]
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "eval_metadata.json").write_text(json.dumps(
            {"eval_name": case["name"], "prompt": case["prompt"], "assertions": case["assertions"]}, indent=2))
        for config, run in (("with_skill", run_with_skill(skill, case)), ("without_skill", run_without_skill(case))):
            g = grade_run(case, run)
            rdir = cdir / config
            (rdir / "outputs").mkdir(parents=True, exist_ok=True)
            (rdir / "outputs" / "reply.md").write_text(run["output"] + "\n")
            (rdir / "grading.json").write_text(json.dumps(g, indent=2))
            (rdir / "timing.json").write_text(json.dumps(
                {"total_tokens": run["tokens"], "duration_ms": round(run["seconds"] * 1000),
                 "total_duration_seconds": round(run["seconds"], 2)}, indent=2))
            runs.append({"eval_id": case["name"], "eval_name": case["name"], "configuration": config,
                         "run_number": 1, "expectations": g["expectations"],
                         "result": {"pass_rate": g["summary"]["pass_rate"], "passed": g["summary"]["passed"],
                                    "failed": g["summary"]["failed"], "total": g["summary"]["total"],
                                    "time_seconds": round(run["seconds"], 3), "tokens": run["tokens"], "errors": 0}})
    summary = {}
    for config in ("with_skill", "without_skill"):
        rs = [r["result"] for r in runs if r["configuration"] == config]
        summary[config] = {"pass_rate": stat([r["pass_rate"] or 0.0 for r in rs]),
                           "time_seconds": stat([r["time_seconds"] for r in rs]),
                           "tokens": stat([r["tokens"] for r in rs])}
    w, b = summary["with_skill"], summary["without_skill"]
    summary["delta"] = {"pass_rate": f"{w['pass_rate']['mean'] - b['pass_rate']['mean']:+.2f}",
                        "time_seconds": f"{w['time_seconds']['mean'] - b['time_seconds']['mean']:+.2f}",
                        "tokens": f"{w['tokens']['mean'] - b['tokens']['mean']:+.0f}"}
    bench = {"metadata": {"skill_name": skill["name"], "skill_path": str(skill["dir"]),
                          "executor_model": "stand-in (script runner vs mock model)",
                          "evals_run": [c["name"] for c in cases], "runs_per_configuration": 1},
             "runs": runs, "run_summary": summary, "notes": analyst_notes(runs)}
    (out_dir / skill["name"] / "iteration-1" / "benchmark.json").write_text(json.dumps(bench, indent=2))
    return bench


def analyst_notes(runs: list[dict]) -> list[str]:
    """What the averages hide: assertions that cannot tell the two configurations apart."""
    notes = []
    by_case: dict[str, dict] = {}
    for r in runs:
        by_case.setdefault(r["eval_name"], {})[r["configuration"]] = r["expectations"]
    for case, cfg in by_case.items():
        for w, b in zip(cfg["with_skill"], cfg["without_skill"]):
            short = w["text"] if len(w["text"]) < 78 else w["text"][:75] + "..."
            if w["passed"] is None:
                notes.append(f"{case}: needs a judge or a human: {short}")
            elif w["passed"] and b["passed"]:
                notes.append(f"{case}: passes with and without the skill, so it proves nothing alone: {short}")
            elif not w["passed"]:
                notes.append(f"{case}: FAILS with the skill: {short}")
    return notes


# ------------------------------------------------------------ part 5: trigger eval
def split(queries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Deterministic 60/40 split that keeps the should / should-not mix in both halves."""
    train, test = [], []
    for flag in (True, False):
        group = [q for q in queries if q["should_trigger"] is flag]
        cut = round(len(group) * TRAIN_SHARE)
        train += group[:cut]
        test += group[cut:]
    return train, test


def prf(rows: list[tuple[bool, bool]]) -> tuple[float, float, float]:
    """rows = (should_trigger, did_trigger). Returns precision, recall, F1."""
    tp = sum(s and d for s, d in rows)
    fp = sum((not s) and d for s, d in rows)
    fn = sum(s and (not d) for s, d in rows)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def fires(name: str, query: str, vec: dict, emb, tau: float) -> bool:
    """Descriptions compete, as they do in the model's skill list: a skill triggers when
    its description is the closest one in the library and clears the floor tau."""
    q = emb.encode(query)
    scores = {k: cosine(v, q) for k, v in vec.items()}
    return max(scores, key=scores.get) == name and scores[name] >= tau


def accuracy(rows: list[tuple[bool, bool]]) -> float:
    return sum(s == d for s, d in rows) / len(rows)


def run_queries(sets: dict, part: int, vec: dict, emb, tau: float, only: str | None = None):
    """(should, did) for every query in the train (0) or test (1) part."""
    return [(q["should_trigger"], fires(n, q["query"], vec, emb, tau))
            for n, parts in sets.items() if only in (None, n) for q in parts[part]]


def trigger_eval(skills: list[dict]):
    emb = get_embedder()
    vec = {s["name"]: emb.encode(s["description"]) for s in skills}
    sets = {}
    for s in skills:
        f = WORKSPACE / s["name"] / "trigger-eval.json"
        if f.exists():
            sets[s["name"]] = split(json.loads(f.read_text()))
    # The floor is tuned on TRAIN queries only. Ties go to the higher floor (trigger less).
    floors = [x / 100 for x in range(0, 31)]
    tau = max(floors, key=lambda t: (accuracy(run_queries(sets, 0, vec, emb, t)), t))
    n_tr, n_te = (sum(len(x[i]) for x in sets.values()) for i in (0, 1))
    print(f"{n_tr + n_te} queries over {len(sets)} skills: {n_tr} train, {n_te} held out for test")
    print(f"a skill triggers when its description is the closest of the {len(vec)} and cosine >= {tau:.2f}")
    print(f"(floor tuned on train: accuracy {accuracy(run_queries(sets, 0, vec, emb, tau)):.2f})\n")
    print(f"{'skill':26} {'test q':>6} {'precision':>9} {'recall':>6}  first miss on the test queries")
    for name, (_, test) in sets.items():
        rows = run_queries(sets, 1, vec, emb, tau, only=name)
        p, r, _ = prf(rows)
        wrong = [("missed: " if y else "false trigger: ") + q["query"][:40]
                 for q, (y, d) in zip(test, rows) if y != d]
        print(f"{name:26} {len(test):>6} {p:>9.2f} {r:>6.2f}  {wrong[0] if wrong else '-'}")
    every = run_queries(sets, 1, vec, emb, tau)
    p, r, _ = prf(every)
    print(f"{'ALL (test)':26} {len(every):>6} {p:>9.2f} {r:>6.2f}  accuracy {accuracy(every):.2f}")
    print("Four test queries per skill is too few to trust one row: one query moves recall by 0.50.\n"
          "That is why a real set has about 20 queries per skill.")
    return sets, vec, tau, emb


def description_experiment(skill: dict, sets: dict, vec: dict, tau: float, emb):
    """Same queries, same library, three drafts of one description. Pick by TEST score."""
    name = skill["name"]
    train, test = sets[name]
    drafts = [("vague", "Helps with charts."),
              ("what only", "Scans daily closing prices against five chart rules."),
              ("what + when (shipped)", skill["description"])]
    print(f"\ndescription experiment on {name} ({len(train)} train / {len(test)} test queries)")
    print(f"{'draft':22} {'chars':>5} {'train acc':>9} {'test acc':>8} {'test P':>6} {'test R':>6}")
    for label, text in drafts:
        trial = dict(vec, **{name: emb.encode(text)})          # swap one description, keep the rest
        tr = run_queries(sets, 0, trial, emb, tau, only=name)
        te = run_queries(sets, 1, trial, emb, tau, only=name)
        p, r, _ = prf(te)
        print(f"{label:22} {len(text):>5} {accuracy(tr):>9.2f} {accuracy(te):>8.2f} {p:>6.2f} {r:>6.2f}")
    print("Recall 0.00 is undertriggering: the skill exists and is never picked.\n"
          "A real trigger eval asks the model, 3 runs per query, and uses the trigger rate; this\n"
          "embedder is deterministic, so 1 run is enough. It only sees shared words, which is why\n"
          "near-miss negatives that reuse the skill's vocabulary still fool it.")


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skill", help="run one skill only")
    ap.add_argument("--workspace", help="keep run files here (default: a temp folder)")
    args = ap.parse_args()

    skills = [load_skill(p.parent) for p in sorted(SKILLS.glob("*/SKILL.md"))]
    chosen = [s for s in skills if args.skill in (None, s["name"])]
    if not chosen:
        sys.exit(f"no skill named {args.skill}; choose from: {', '.join(s['name'] for s in skills)}")
    tmp = None if args.workspace else tempfile.TemporaryDirectory()
    out_dir = Path(args.workspace or tmp.name)

    say("1. LOAD: one eval case, as stored on disk")
    demo_skill = next((s for s in chosen if s["name"] == "chart-scan-daily"), chosen[0])
    demo = next((c for c in load_cases(demo_skill["dir"]) if "buy" in c["name"]), load_cases(demo_skill["dir"])[0])
    print(f"case      {demo_skill['name']}/evals/{demo['name']}/")
    print(f"prompt    {demo['prompt'].splitlines()[0]}")
    print(f"files     {', '.join(f.name for f in demo['files']) or '(none)'}")
    print(f"expected  {demo['expected'][:150]}")
    for i, a in enumerate(demo["assertions"], 1):
        print(f"grader {i}  {a}")

    say("2+3. RUN both configurations and GRADE this case")
    for label, run in (("with_skill", run_with_skill(demo_skill, demo)), ("without_skill", run_without_skill(demo))):
        g = grade_run(demo, run)
        print(f"\n[{label}] output starts: {run['output'].splitlines()[0][:66]!r}")
        for e in g["expectations"]:
            mark = {True: "PASS", False: "FAIL", None: "JUDGE"}[e["passed"]]
            print(f"  {mark:5} {e['text'][:58]:58} | {e['evidence'][:52]}")
        print(f"  summary: {json.dumps(g['summary'])}")

    say("4. BENCHMARK: every case of every skill, with vs without")
    print(f"{'skill':28} {'cases':>5} {'checks':>6} {'with':>6} {'without':>8} {'delta':>6} "
          f"{'sec':>5} {'tok with':>8} {'tok w/o':>8}")
    notes, tot = [], {"with": [0, 0], "without": [0, 0]}
    for s in chosen:
        cases = load_cases(s["dir"])
        b = benchmark(s, cases, out_dir)
        rs = b["run_summary"]
        for key, config in (("with", "with_skill"), ("without", "without_skill")):
            for r in (r for r in b["runs"] if r["configuration"] == config):
                tot[key][0] += r["result"]["passed"]
                tot[key][1] += r["result"]["total"]
        checks = sum(r["result"]["total"] for r in b["runs"] if r["configuration"] == "with_skill")
        print(f"{s['name']:28} {len(cases):>5} {checks:>6} {rs['with_skill']['pass_rate']['mean']:>6.0%} "
              f"{rs['without_skill']['pass_rate']['mean']:>8.0%} {rs['delta']['pass_rate']:>6} "
              f"{rs['with_skill']['time_seconds']['mean']:>5.2f} {rs['with_skill']['tokens']['mean']:>8.0f} "
              f"{rs['without_skill']['tokens']['mean']:>8.0f}")
        notes += b["notes"]
    print(f"\nassertions passed: with skill {tot['with'][0]}/{tot['with'][1]}, "
          f"without {tot['without'][0]}/{tot['without'][1]}")
    print("The skill costs tokens (its body is loaded) and buys a higher pass rate. That is the trade.")
    kinds = [("FAILS with the skill", "fix the skill, or the assertion if it tests the wrong thing"),
             ("passes with and without", "non-discriminating: keep only next to a positive assertion"),
             ("needs a judge", "left for a judge model or the human review")]
    print("\nanalyst notes (what the averages hide):")
    for key, meaning in kinds:
        group = [n for n in notes if key in n]
        print(f"  {len(group):>2} x {key}: {meaning}")
        for n in group[:2]:
            print(f"       {n[:104]}")
    one = out_dir / demo_skill["name"] / "iteration-1" / demo["name"]
    print(f"\nrun files for one case (layout the skill-creator viewer reads):")
    for p in sorted(one.rglob("*")):
        if p.is_file():
            print(f"  {demo_skill['name']}/iteration-1/{p.relative_to(one.parent)}")

    say("5. TRIGGER EVAL: does the description fire on the right requests?")
    sets, vec, tau, emb = trigger_eval(skills)
    if "chart-scan-daily" in sets:
        description_experiment(next(s for s in skills if s["name"] == "chart-scan-daily"), sets, vec, tau, emb)
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
