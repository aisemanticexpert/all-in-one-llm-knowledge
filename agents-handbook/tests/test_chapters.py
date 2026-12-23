"""Runs every chapter's main() in FAST mode, the way a reader would.

    pytest -q                 # everything (a few minutes on a laptop CPU)
    pytest -q -k langgraph    # only files whose name contains "langgraph"
"""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHAPTERS = sorted(p.stem for p in (ROOT / "chapters").glob("ch*.py"))


@pytest.mark.parametrize("module", CHAPTERS)
def test_chapter_runs(module):
    env = dict(os.environ, FAST="1", LLM_PROVIDER=os.environ.get("LLM_PROVIDER", "mock"))
    r = subprocess.run([sys.executable, "-m", f"chapters.{module}"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip(), "a chapter should print what it is doing"


def test_common_layer():
    import numpy as np
    from common.agent import Agent, ScriptedLLM, tool
    from common.market import get_prices
    from common.portfolio import min_variance, shrunk_cov
    from common.scanner import scan

    @tool
    def add(a: float, b: float) -> float:
        """Add two numbers."""
        return a + b

    r = Agent("calc", "Use tools.", [add], llm=ScriptedLLM([{"tool": "add", "args": {"a": 2, "b": 3}}, "5"])).run("2+3?")
    assert r.output == "5" and r.stopped == "final"
    px = get_prices()
    w = min_variance(shrunk_cov(px.returns())[0], cap=0.2)
    assert abs(w.sum() - 1) < 1e-6 and w.max() <= 0.2 + 1e-6
    assert scan(px)["scanned"] == len(px.tickers)
