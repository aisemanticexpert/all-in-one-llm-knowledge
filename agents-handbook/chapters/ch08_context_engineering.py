"""Chapter 8 - Context engineering: the window is a budget.

What it teaches
  Every model call re-reads the whole window: system prompt, tool schemas,
  history, retrieved data and tool results. A long agent run fills it. This file
  builds a `ContextManager` that keeps a run inside a token budget with five moves:
      1. trim one tool result as it arrives        (cap + "ask for a narrower range")
      2. just-in-time retrieval                    (keep a path, read 12 lines when needed)
      3. clear old tool results                    (the lightest clean-up)
      4. compaction                                (summarise old turns, keep recent ones)
      5. notes file + sub-agent with a short summary (state that lives outside the window)

Run:  python3 -m chapters.ch08_context_engineering

Everything here runs offline and is real code, with two stand-ins:
  * token counts are an estimate (about 4 characters per token);
  * the summariser is extractive (it keeps lines that carry a decision, a number
    or an open item). In production that function is one model call with a
    compaction prompt; `ContextManager.compact(summarise=...)` takes any callable.

Try: change BUDGET, KEEP_RECENT or COMPACT_AT and watch when compaction fires.
Set FAST=1 to run 12 steps instead of 24.
"""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

BUDGET = 1500          # tokens the window may hold (tiny on purpose, so the demo overflows quickly)
COMPACT_AT = 0.80      # compact when the window is 80% full, not at 100%: the reply needs room too
KEEP_RECENT = 4        # newest messages that compaction never touches
TOOL_RESULT_CAP = 150  # tokens one tool result may add


PINNED = ("system", "tools", "task")


def tokens(text: str) -> int:
    return (len(text) + 3) // 4


@dataclass
class Msg:
    role: str                  # system | user | assistant | tool
    content: str
    kind: str = "history"      # system | tools | task | history | retrieved | tool_result | summary | notes

    @property
    def tokens(self) -> int:
        return tokens(self.content)


def extractive_summary(messages: list[Msg]) -> str:
    """Offline stand-in for the compaction model call. Keeps what a later step needs:
    decisions, findings with numbers, and open items. Recall first, then cut."""
    keep = []
    for m in messages:
        for line in m.content.splitlines():
            if re.match(r"\s*(DECISION|FINDING|TODO|ERROR)\b", line):
                keep.append(line.strip())
    return "Summary of earlier work:\n" + "\n".join(f"- {k}" for k in dict.fromkeys(keep))


@dataclass
class ContextManager:
    budget: int = BUDGET
    keep_recent: int = KEEP_RECENT
    notes_path: Path | None = None
    messages: list[Msg] = field(default_factory=list)
    log: list[str] = field(default_factory=list)

    # ---- measuring
    def total(self) -> int:
        return sum(m.tokens for m in self.messages)

    def breakdown(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for m in self.messages:
            out[m.kind] = out.get(m.kind, 0) + m.tokens
        return out

    # ---- adding
    def add(self, role: str, content: str, kind: str = "history") -> None:
        self.messages.append(Msg(role, content, kind))

    def add_tool_result(self, name: str, content: str, cap: int = TOOL_RESULT_CAP) -> None:
        """Move 1: trim at the door. The tail tells the agent how to get the rest."""
        n = tokens(content)
        if n > cap:
            content = (content[:cap * 4].rsplit("\n", 1)[0] +
                       f"\n[{name}: showing {cap} of {n} tokens. Ask for a line range or a filter.]")
        self.add("tool", content, "tool_result")

    # ---- cleaning
    def clear_old_tool_results(self, keep_last: int = 2) -> int:
        """Move 3: old tool output is the cheapest thing to drop. Leave a stub so the
        agent knows the call happened and can repeat it."""
        idx = [i for i, m in enumerate(self.messages) if m.kind == "tool_result"]
        saved = 0
        for i in idx[:-keep_last] if keep_last else idx:
            m = self.messages[i]
            if m.content.startswith("[cleared"):
                continue
            stub = f"[cleared tool result, {m.tokens} tokens. Re-run the tool if you need it.]"
            saved += m.tokens - tokens(stub)
            m.content = stub
        return saved

    def compact(self, summarise=extractive_summary) -> tuple[int, int]:
        """Move 4: replace everything between the pinned head and the recent tail by one summary."""
        before = self.total()
        # Pinned: instructions, tool schemas and the original task never get summarised away.
        head = [m for m in self.messages if m.kind in PINNED]
        body = [m for m in self.messages if m.kind not in PINNED]
        old, recent = body[:-self.keep_recent], body[-self.keep_recent:]
        if not old:
            return before, before
        summary = Msg("user", summarise(old), "summary")
        self.messages = head + [summary] + self._notes_message() + \
            [m for m in recent if m.kind != "notes"]
        return before, self.total()

    def maybe_compact(self, step: int) -> None:
        if self.total() <= COMPACT_AT * self.budget:
            return
        saved = self.clear_old_tool_results()
        if self.total() <= COMPACT_AT * self.budget:
            self.log.append(f"step {step}: cleared old tool results, saved {saved} tokens")
            return
        before, after = self.compact()
        self.log.append(f"step {step}: compacted {before} -> {after} tokens")

    # ---- notes outside the window (move 5)
    def note(self, text: str) -> None:
        with open(self.notes_path, "a") as f:
            f.write(text.rstrip() + "\n")

    def _notes_message(self) -> list[Msg]:
        if self.notes_path and self.notes_path.exists():
            return [Msg("user", "NOTES.md (your own notes, re-read after compaction):\n" +
                        self.notes_path.read_text(), "notes")]
        return []


# ------------------------------------------------------------ a fake workload
SYSTEM = ("You are a claims research agent. Review every claim file in the batch, "
          "record a finding for each, and finish with a list of files that need an adjuster.")
TOOL_SCHEMAS = ('list_files() -> names and sizes\n'
                'read_lines(path, start, count) -> those lines of a file\n'
                'search(path, pattern) -> matching lines with line numbers')


def claim_file(i: int) -> str:
    """A long file with one line that matters. Most of any real file is like this."""
    lines = [f"claim-{i:03d} line {n}: routine correspondence, no new facts recorded." for n in range(1, 41)]
    amount = 900 + 650 * i
    lines[17] = f"claim-{i:03d} line 18: estimate {amount} for repair; injury reported: {'yes' if i % 4 == 0 else 'no'}."
    return "\n".join(lines)


def step_messages(i: int, managed: bool) -> list[tuple[str, str, str]]:
    """One agent step = think, call a tool, read the result, record a finding."""
    path = f"claims/claim-{i:03d}.txt"
    doc = claim_file(i)
    needs = "adjuster" if i % 4 == 0 else "fast track"
    finding = f"FINDING {path}: estimate {900 + 650 * i}, route {needs}."
    if managed:   # just-in-time: search first, then read only the lines around the hit
        call = f"search('{path}', 'estimate')"
        result = "\n".join(doc.splitlines()[15:20])
    else:         # eager: the whole file goes into the window
        call = f"read_lines('{path}', 1, 40)"
        result = doc
    return [("assistant", f"I need the estimate and injury flag for {path}. Calling {call}.", "history"),
            ("tool", result, "tool_result"),
            ("assistant", finding, "history")]


def run(steps: int, managed: bool, notes_dir: Path) -> tuple[ContextManager, list[int]]:
    cm = ContextManager(notes_path=notes_dir / "NOTES.md" if managed else None)
    cm.add("system", SYSTEM, "system")
    cm.add("system", TOOL_SCHEMAS, "tools")
    cm.add("user", f"Review claims 1 to {steps} and report.", "task")
    sizes = []
    for i in range(1, steps + 1):
        for role, content, kind in step_messages(i, managed):
            if kind == "tool_result" and managed:
                cm.add_tool_result("search", content)
            else:
                cm.add(role, content, kind)
        if managed:
            if i % 4 == 0:                      # the agent writes its own progress down
                cm.note(f"- done through claim-{i:03d}; adjuster needed: claim-{i:03d}")
            cm.maybe_compact(i)
        sizes.append(cm.total())
    return cm, sizes


def subagent_demo() -> tuple[int, int]:
    """Move 5b: a worker reads ten files in its OWN window and hands back a short summary."""
    worker = ContextManager(budget=10 ** 6)
    worker.add("system", "You are a worker. Read the files you are given and report estimates over 5,000.", "system")
    for i in range(1, 11):
        worker.add("tool", claim_file(i), "tool_result")
    over = [f"claim-{i:03d} ({900 + 650 * i})" for i in range(1, 11) if 900 + 650 * i > 5000]
    summary = "Worker report: 10 files read. Estimates over 5,000: " + ", ".join(over) + "."
    return worker.total(), tokens(summary)


def bar(n: int, scale: int = 100) -> str:
    return "#" * max(1, n // scale)


def main():
    steps = 12 if os.environ.get("FAST") else 24
    with tempfile.TemporaryDirectory() as d:
        notes_dir = Path(d)

        print("=" * 8, "1. What fills the window (unmanaged run, after 6 steps)", "=" * 8)
        cm6, _ = run(6, managed=False, notes_dir=notes_dir)
        for kind, n in sorted(cm6.breakdown().items(), key=lambda kv: -kv[1]):
            print(f"  {kind:<12}{n:>6} tokens  {100 * n // cm6.total():>3}%  {bar(n)}")
        print(f"  {'total':<12}{cm6.total():>6} tokens   budget {BUDGET}")

        print("\n" + "=" * 8, "2. Trim one tool result at the door", "=" * 8)
        t = ContextManager()
        t.add_tool_result("read_lines", claim_file(3))
        print(f"  raw file {tokens(claim_file(3))} tokens -> kept {t.total()} tokens")
        print("  last line the agent sees:", t.messages[0].content.splitlines()[-1])

        print("\n" + "=" * 8, "3. Just-in-time: a path and 5 lines instead of the whole file", "=" * 8)
        eager, jit = step_messages(3, False)[1][1], step_messages(3, True)[1][1]
        print(f"  eager read_lines(1, 40): {tokens(eager)} tokens      search + 5 lines: {tokens(jit)} tokens")

        print("\n" + "=" * 8, f"4. {steps} steps: unmanaged vs managed (budget {BUDGET})", "=" * 8)
        _, raw = run(steps, managed=False, notes_dir=notes_dir)
        cm, kept = run(steps, managed=True, notes_dir=notes_dir)
        overflow = next((i + 1 for i, n in enumerate(raw) if n > BUDGET), None)
        print("  step  unmanaged  managed")
        for i in range(0, steps, max(1, steps // 8)):
            flag = "  <- over budget" if raw[i] > BUDGET else ""
            print(f"  {i + 1:>4}  {raw[i]:>9}  {kept[i]:>7}{flag}")
        print(f"  unmanaged run passes the budget at step {overflow}; final size {raw[-1]} tokens")
        print(f"  managed run peaks at {max(kept)} tokens; final size {kept[-1]} tokens")
        print("  what the manager did:")
        for line in cm.log:
            print("   ", line)

        print("\n" + "=" * 8, "5. The managed window at the end of the run", "=" * 8)
        for m in cm.messages[:5]:
            first = m.content.splitlines()
            print(f"  [{m.kind:<8}{m.tokens:>4}t] {first[0][:70]}")
            for extra in first[1:3]:
                print(f"  {'':15}{extra[:70]}")
        print("\n  NOTES.md on disk (survives any compaction):")
        print("   ", cm.notes_path.read_text().strip().replace("\n", "\n    "))

    print("\n" + "=" * 8, "6. Sub-agent isolation", "=" * 8)
    spent, returned = subagent_demo()
    print(f"  worker window: {spent} tokens     handed back to the lead: {returned} tokens "
          f"({100 * returned / spent:.1f}%)")


if __name__ == "__main__":
    main()
