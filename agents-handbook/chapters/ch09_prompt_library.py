"""Chapter 9 - The prompt library: prompts are code.

What it teaches
  A prompt that lives inside a Python string cannot be reviewed, versioned, tested
  or rolled back. This file treats prompts the way a registry does (the model
  Langfuse and the MLflow Prompt Registry share):
      * one file per VERSION, never edited after release   (library/prompts/<name>/vN.md)
      * LABELS are movable pointers to a version             (index.yaml: production, staging)
      * code asks for a label, so promote and rollback are a one-line pointer change
      * every version carries its own tests and a changelog line

  The library holds eight system prompts used across the handbook: coordinator,
  researcher, reviewer (coworker), mentor, grader, intake, risk_checker, report_writer.

Run:  python3 -m chapters.ch09_prompt_library
      python3 -m chapters.ch09_prompt_library intake staging     (print one rendered prompt)

What runs here, and what needs a model
  Runs for real, offline: loading, front-matter parsing, {{variable}} rendering with
  defaults, label resolution, the static tests in every file (must_contain,
  must_not_contain, max_tokens, undeclared or unused variables), the label/index
  consistency check, the diff, promote and rollback.
  Needs a model: the behaviour `cases` in each file (an input plus what the reply
  must contain). Step 6 shows how one is graded, using two SCRIPTED replies as
  stand-ins. With LLM_PROVIDER set you would send `case["input"]` to the model
  under the rendered prompt and pass the reply to `grade_case()`.

Try: edit a template in a COPY named v3.md, add 3 to `versions` in index.yaml,
point `staging` at it, and run again. Break a test on purpose to see it fail.
"""
from __future__ import annotations

import copy
import difflib
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

LIB = Path(__file__).resolve().parent.parent / "library" / "prompts"
VAR = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def tokens(text: str) -> int:
    return (len(text) + 3) // 4          # rough: about 4 characters per token


@dataclass
class Prompt:
    name: str
    version: int
    label: str
    description: str
    variables: dict
    template: str
    tests: list
    cases: list
    changelog: str

    def render(self, **values) -> str:
        """Fill {{variables}}: caller's value, else the declared default, else an error."""
        unknown = set(values) - set(self.variables)
        if unknown:
            raise KeyError(f"{self.name} v{self.version}: unknown variable(s) {sorted(unknown)}")

        def sub(m: re.Match) -> str:
            key = m.group(1)
            if key in values:
                return str(values[key])
            spec = self.variables.get(key) or {}
            if "default" in spec:
                return str(spec["default"])
            raise KeyError(f"{self.name} v{self.version}: required variable '{key}' has no value")
        return VAR.sub(sub, self.template)


# ------------------------------------------------------------ loading
def load_index(lib: Path = LIB) -> dict:
    return yaml.safe_load((lib / "index.yaml").read_text())


def parse_file(path: Path) -> Prompt:
    """A prompt file = YAML front matter between two '---' lines, then the template."""
    text = path.read_text()
    if not text.startswith("---\n"):
        raise ValueError(f"{path}: front matter must start on line 1")
    meta_text, template = text[4:].split("\n---\n", 1)
    meta = yaml.safe_load(meta_text)
    return Prompt(meta["name"], int(meta["version"]), meta["label"], meta["description"],
                  meta.get("variables") or {}, template.strip() + "\n",
                  meta.get("tests") or [], meta.get("cases") or [], meta.get("changelog", ""))


def resolve(index: dict, name: str, ref: str | int = "production") -> int:
    """Turn a label or a number into a version number. Unknown names fail loudly."""
    entry = index["prompts"][name]
    if isinstance(ref, int) or str(ref).isdigit():
        version = int(ref)
    elif ref == "latest":
        version = max(entry["versions"])
    else:
        if ref not in entry["labels"]:
            raise KeyError(f"{name}: no version carries the label '{ref}' (has {sorted(entry['labels'])})")
        version = entry["labels"][ref]
    if version not in entry["versions"]:
        raise KeyError(f"{name}: version {version} is not in the index")
    return version


def get_prompt(name: str, ref: str | int = "production", index: dict | None = None, lib: Path = LIB) -> Prompt:
    index = index or load_index(lib)
    return parse_file(lib / name / f"v{resolve(index, name, ref)}.md")


# ------------------------------------------------------------ tests
def lint(p: Prompt) -> list[str]:
    """Checks that need no test case: declared and used variables must be the same set."""
    used, declared = set(VAR.findall(p.template)), set(p.variables)
    problems = []
    if used - declared:
        problems.append(f"used but not declared: {sorted(used - declared)}")
    if declared - used:
        problems.append(f"declared but never used: {sorted(declared - used)}")
    return problems


def run_tests(p: Prompt) -> list[tuple[str, list[str]]]:
    """Static tests: render with the test's variables, then inspect the text."""
    results = [("lint: variables", lint(p))]
    for t in p.tests:
        fails = []
        try:
            out = p.render(**t.get("vars", {}))
        except KeyError as e:
            results.append((t["name"], [str(e)]))
            continue
        fails += [f"missing text: {s!r}" for s in t.get("must_contain", []) if s not in out]
        fails += [f"forbidden text: {s!r}" for s in t.get("must_not_contain", []) if s in out]
        if "max_tokens" in t and tokens(out) > t["max_tokens"]:
            fails.append(f"{tokens(out)} tokens, limit {t['max_tokens']}")
        if VAR.search(out):
            fails.append("unfilled {{variable}} left in the output")
        results.append((t["name"], fails))
    return results


def grade_case(case: dict, reply: str) -> list[str]:
    """Behaviour test: check a model reply against a case's `expect` block."""
    exp, fails = case["expect"], []
    fails += [f"reply lacks {s!r}" for s in exp.get("contains", []) if s not in reply]
    fails += [f"reply has {s!r}" for s in exp.get("not_contains", []) if s in reply]
    if "max_questions" in exp and reply.count("?") > exp["max_questions"]:
        fails.append(f"{reply.count('?')} questions, limit {exp['max_questions']}")
    return fails


def check_labels(index: dict, lib: Path = LIB) -> list[str]:
    """index.yaml is the source of truth for labels. The `label:` line inside each file is a
    copy for the human reader, so a check has to catch the two drifting apart."""
    problems = []
    for name, entry in index["prompts"].items():
        on_disk = sorted(int(f.stem[1:]) for f in (lib / name).glob("v*.md"))
        if on_disk != sorted(entry["versions"]):
            problems.append(f"{name}: files {on_disk} but index lists {entry['versions']}")
        for v in on_disk:
            p = parse_file(lib / name / f"v{v}.md")
            if (p.name, p.version) != (name, v):
                problems.append(f"{name}/v{v}.md says it is {p.name} v{p.version}")
            # A version may carry several labels (staging and production at once); none = retired.
            allowed = {lab for lab, ver in entry["labels"].items() if ver == v} or {"retired"}
            if p.label not in allowed:
                problems.append(f"{name} v{v}: file says '{p.label}', index says {sorted(allowed)}")
    return problems


# ------------------------------------------------------------ versions
def diff(a: Prompt, b: Prompt) -> list[str]:
    return list(difflib.unified_diff(a.template.splitlines(), b.template.splitlines(),
                                     f"{a.name} v{a.version}", f"{b.name} v{b.version}", lineterm="", n=0))


def set_label(index: dict, name: str, label: str, version: int) -> dict:
    """Promote or roll back: return a new index with one pointer moved. No template changes.
    (In memory here. In the repo it is a reviewed commit that edits index.yaml and the
    `label:` line of the versions involved; check_labels() names those lines.)"""
    new = copy.deepcopy(index)
    if version not in new["prompts"][name]["versions"]:
        raise KeyError(f"{name}: no version {version}")
    new["prompts"][name]["labels"][label] = version
    return new


def say(title: str):
    print(f"\n{'=' * 8} {title} {'=' * max(4, 62 - len(title))}")


def main():
    index = load_index()
    if len(sys.argv) == 3:                         # print one prompt and stop
        p = get_prompt(sys.argv[1], sys.argv[2], index)
        demo = (p.tests[0].get("vars", {}) if p.tests else {})
        print(p.render(**demo))
        return

    say("1. The index: what exists and where each label points")
    print(f"  {'prompt':<14}{'role':<12}{'versions':<10}{'labels':<28}tests cases")
    for name, e in index["prompts"].items():
        latest = get_prompt(name, "latest", index)
        labels = ", ".join(f"{k}=v{v}" for k, v in e["labels"].items())
        print(f"  {name:<14}{e['role']:<12}{str(e['versions']):<10}{labels:<28}{len(latest.tests):>5}{len(latest.cases):>6}")

    say("2. Resolve a label, then render with variables")
    for ref in ("production", "staging", "latest", 1):
        print(f"  intake @ {str(ref):<10} -> v{resolve(index, 'intake', ref)}")
    p = get_prompt("coordinator", "production", index)
    text = p.render(team_name="portfolio desk",
                    roster="- researcher: reads sources and reports facts\n- risk_checker: tests weights against limits",
                    max_workers=2)
    print(f"\n  coordinator v{p.version}: {len(p.variables)} variables, rendered {tokens(text)} tokens. First lines:")
    for line in text.splitlines()[:9]:
        print("   |", line)
    try:
        p.render(team_name="portfolio desk")
    except KeyError as e:
        print("  render without roster ->", e.args[0])

    say("3. Run the static tests of every version")
    total = failed = 0
    for name, e in index["prompts"].items():
        for v in e["versions"]:
            pv = get_prompt(name, v, index)
            res = run_tests(pv)
            bad = [(n, f) for n, f in res if f]
            total, failed = total + len(res), failed + len(bad)
            print(f"  {name:<14} v{v} [{pv.label:<10}] {len(res) - len(bad)}/{len(res)} passed")
            for n, f in bad:
                print(f"      FAIL {n}: {'; '.join(f)}")
    drift = check_labels(index)
    print(f"  total: {total - failed}/{total} passed.  label check: {'ok' if not drift else drift}")

    say("4. A test that catches a bad edit")
    broken = copy.deepcopy(get_prompt("report_writer", "production", index))
    broken.template = broken.template.replace("{{disclaimer}}", "")     # someone deletes the last line
    for n, f in run_tests(broken):
        if f:
            print(f"  FAIL {n}: {'; '.join(f)}")

    say("5. Diff two versions (what a reviewer reads before promotion)")
    v1, v2 = get_prompt("intake", 1, index), get_prompt("intake", 2, index)
    print("  changelog:", v2.changelog)
    d = diff(v1, v2)
    added = sum(l.startswith("+") and not l.startswith("+++") for l in d)
    removed = sum(l.startswith("-") and not l.startswith("---") for l in d)
    print(f"  intake v1 -> v2: +{added} lines, -{removed} lines, {tokens(v1.template)} -> {tokens(v2.template)} tokens")
    for line in d[:12]:
        print("   ", line[:108])
    print(f"    ... {len(d) - 12} more diff lines")

    say("6. Behaviour cases: graded on a reply (scripted stand-ins here)")
    case = next(c for c in v2.cases if c["name"] == "one question per turn")
    replies = {"scripted reply A": "Welcome! What is your goal? What is your horizon? How much risk can you take?",
               "scripted reply B": "Welcome. What are you investing for?"}
    print(f"  case: {case['name']!r}, input {case['input']!r}, expect {case['expect']}")
    for label, reply in replies.items():
        fails = grade_case(case, reply)
        print(f"  {label}: {'PASS' if not fails else 'FAIL (' + '; '.join(fails) + ')'}")
    n_cases = sum(len(get_prompt(n, 'latest', index).cases) for n in index["prompts"])
    print(f"  {n_cases} behaviour cases are stored in the library; they need a model to produce the replies.")

    say("7. Promote, then roll back: one pointer moves")
    print("  before   :", index["prompts"]["intake"]["labels"], "-> production serves v%d" % resolve(index, "intake"))
    promoted = set_label(index, "intake", "production", 2)
    print("  promote  :", promoted["prompts"]["intake"]["labels"], "-> production serves v%d" % resolve(promoted, "intake"))
    rolled = set_label(promoted, "intake", "production", 1)
    print("  rollback :", rolled["prompts"]["intake"]["labels"], "-> production serves v%d" % resolve(rolled, "intake"))
    print("  template text changed by promote + rollback: none. Label lines the promote commit must also edit:")
    for line in check_labels(promoted):
        print("   ", line)


if __name__ == "__main__":
    main()
