"""Runs every chapter's main() in FAST mode, the same way a reader would.

    pytest -q                 # all chapters (a few minutes on a laptop CPU)
    pytest -q -k rag          # only the chapters whose file name contains "rag"
"""
import os
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CHAPTERS = sorted(p.stem for p in (ROOT / "chapters").glob("ch*.py")
                  if p.stem != "ch37_mcp_server")  # the server is started by ch37_mcp_client


@pytest.mark.parametrize("module", CHAPTERS)
def test_chapter_runs(module):
    env = dict(os.environ, FAST="1", LLM_PROVIDER=os.environ.get("LLM_PROVIDER", "mock"))
    r = subprocess.run([sys.executable, "-m", f"chapters.{module}"], cwd=ROOT, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip(), "a chapter should print what it is doing"


def test_common_layer():
    from common.corpus import DOCS, QA, load_training_text
    from common.embeddings import cosine, get_embedder
    from common.llm import get_llm
    assert len(DOCS) >= 10 and len(QA) >= 5
    assert len(load_training_text(50_000)) > 10_000
    e = get_embedder()
    a, b, c = e.encode(["flood is excluded", "flood excluded from cover", "a cat sat"])
    assert cosine(a, b) > cosine(a, c)
    assert get_llm("mock").complete("hello")
