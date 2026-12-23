"""Scanner agent: which charts match a rule today.

Its output is a watchlist and a small, bounded tilt. It is never a buy list:
the optimiser may nudge an expected return by tools.TILT for a matching chart,
inside the same caps as everything else, and nothing more.
"""
from __future__ import annotations

from portfolio_app import tools as T
from portfolio_app.agents._runtime import AgentRun, run_agent

PROMPT_VERSION = "scanner/1.0.0"
PROMPT = """You are the scanner agent. Call scan_charts once, then report what it found.
Wording rules:
- Say "chart matches <rule>". Never say buy, sell, signal, opportunity or "will".
- A match is a pattern in past closes. It is not a forecast.
- List every match the tool returned and nothing else. If there are none, say so.
Education, not investment advice."""
TOOLS = [T.scan_charts]


def run() -> AgentRun:
    ws = T.current()

    def final(_messages) -> str:
        w = ws.watchlist
        if not w["hits"]:
            return f"Scanned {w['scanned']} charts as of {w['as_of']}: none matches a rule today."
        hits = "; ".join(f"{h['symbol']} matches {', '.join(h['setups'])}" for h in w["hits"])
        return (f"Scanned {w['scanned']} charts as of {w['as_of']}. {len(w['hits'])} match a rule: {hits}. "
                f"Watchlist only. {len(w['tilt'])} of them get the small tilt; none is a buy.")

    return run_agent("scanner", PROMPT, PROMPT_VERSION, TOOLS, "Scan the investable universe.",
                     [{"tool": "scan_charts", "args": {}}, final], required=("watchlist",))
