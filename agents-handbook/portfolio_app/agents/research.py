"""Research agent: per-asset statistics and a short note for the optimiser."""
from __future__ import annotations

from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "research/1.0.0"
PROMPT = """You are the research agent. Call asset_stats once and write a note of at most four
sentences for the optimiser: how much data there is and where it came from, which assets are the
calmest and the wildest, how correlated the universe is.
Rules: use only numbers the tool returned. Past returns are a description of the sample, not a
forecast: say "over the sample". Do not recommend any asset. Education, not investment advice."""
TOOLS = [T.asset_stats]


def run() -> AgentRun:
    ws = T.current()

    def final(_messages) -> str:
        r = ws.research
        a = r["assets"]
        by_vol = sorted(a, key=lambda t: a[t]["vol"])
        return (f"{len(a)} assets, {r['days']} daily returns, source: {r['source']}. Over the sample the calmest "
                f"are {by_vol[0]} ({a[by_vol[0]]['vol']:.1%} volatility) and {by_vol[1]} ({a[by_vol[1]]['vol']:.1%}); "
                f"the wildest is {by_vol[-1]} ({a[by_vol[-1]]['vol']:.1%}). Average pairwise correlation is "
                f"{r['avg_corr']:.2f}, so diversification has something to work with.")

    return run_agent("research", PROMPT, PROMPT_VERSION, TOOLS, "Describe the investable universe.",
                     [{"tool": "asset_stats", "args": {}}, final], required=("research",))
