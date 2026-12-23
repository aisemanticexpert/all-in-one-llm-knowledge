"""Chapter 45. Finance tools and data: the LLM plans and explains, code does the maths.

What it teaches
  1. Simple vs log returns and how to annualise them, on real numbers from the
     offline market in common/market.py.
  2. How to wrap the market functions as @tool tools with typed arguments, so
     the model can only ask for numbers and never has to compute them.
  3. A small agent that answers "What was ALFA's annual volatility?" by calling
     a tool. The number in its answer is copied from the tool result.

Run
    cd agents-handbook && python3 -m chapters.ch45_finance_tools

Experiment
  * Change TICKER below to BOND or BYTE and compare the volatility.
  * Ask for a ticker that does not exist ("ZZZZ") and watch the tool return an
    error string that the model can read and recover from.
  * MARKET_DATA=stooq uses real daily closes on a machine with internet
    (check the data provider's terms first).

The market here is synthetic: seeded, made-up prices, the same on every
machine. Education only. Not investment advice.
"""
from __future__ import annotations

import ast
import json
import math
import operator

import numpy as np

from common.agent import Agent, ScriptedLLM, tool
from common.market import TRADING_DAYS, UNIVERSE, get_prices, sector_of

TICKER = "ALFA"

# One download for the whole program. Always load the full market and pick
# columns from it: the synthetic generator draws its random numbers in ticker
# order, so asking it for a shorter ticker list would give different prices.
PX = get_prices()


def _closes(ticker: str) -> np.ndarray:
    if ticker not in PX.tickers:
        raise ValueError(f"unknown ticker {ticker!r}; known: {', '.join(PX.tickers)}")
    return PX.col(ticker)


# ---------- the tools ---------------------------------------------------------
@tool
def get_price_history(ticker: str, days: int = 5) -> dict:
    """Last `days` daily closes for one ticker, oldest first. Use for 'what is the price' questions."""
    c = _closes(ticker)[-days:]
    return {"ticker": ticker, "dates": [str(d) for d in PX.dates[-days:]],
            "closes": [float(x) for x in c], "source": PX.source}


@tool
def get_return_stats(ticker: str) -> dict:
    """Annualised return and volatility of one ticker from its daily closes. Returns fractions (0.25 = 25%)."""
    c = _closes(ticker)
    r = c[1:] / c[:-1] - 1.0
    years = len(r) / TRADING_DAYS
    return {"ticker": ticker, "days": int(len(r)),
            "total_return": round(float(c[-1] / c[0] - 1), 4),
            "cagr": round(float((c[-1] / c[0]) ** (1 / years) - 1), 4),
            "mean_annual": round(float(r.mean() * TRADING_DAYS), 4),
            "vol_annual": round(float(r.std(ddof=1) * math.sqrt(TRADING_DAYS)), 4),
            "source": PX.source}


@tool
def get_correlation(ticker_a: str, ticker_b: str) -> dict:
    """Correlation of the daily returns of two tickers, between -1 and 1."""
    a, b = _closes(ticker_a), _closes(ticker_b)
    ra, rb = a[1:] / a[:-1] - 1, b[1:] / b[:-1] - 1
    return {"pair": [ticker_a, ticker_b], "correlation": round(float(np.corrcoef(ra, rb)[0, 1]), 3)}


@tool
def get_sector(ticker: str) -> dict:
    """Company name and sector of a ticker."""
    if ticker not in UNIVERSE:
        raise ValueError(f"unknown ticker {ticker!r}")
    return {"ticker": ticker, "name": UNIVERSE[ticker][0], "sector": sector_of(ticker)}


@tool
def get_fundamentals(ticker: str) -> dict:
    """Revenue, margins and EPS for a ticker. A stub offline: it says so instead of inventing numbers."""
    # The honest stub. On a real machine this is where a call to a filings
    # source would go. Returning "not available" stops the model from filling
    # the gap with a number it made up.
    return {"ticker": ticker, "available": False,
            "reason": "made-up ticker in the offline market; no filings exist"}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "abs": abs, "round": round}


def _eval(node):
    # Walk the parsed expression and allow only numbers, + - * / ** and a few
    # maths functions. eval() on model output would run any Python it wrote.
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("only numbers, + - * / ** and sqrt/log/exp/abs/round are allowed")


@tool
def calculator(expression: str) -> float:
    """Evaluate one arithmetic expression, e.g. '0.0188 * sqrt(252)'. Use it for ANY arithmetic."""
    return round(float(_eval(ast.parse(expression, mode="eval").body)), 6)


TOOLS = [get_price_history, get_return_stats, get_correlation, get_sector, get_fundamentals, calculator]


# ---------- the lesson on returns ---------------------------------------------
def returns_lesson(ticker: str = TICKER) -> None:
    c = _closes(ticker)
    print(f"1) Returns by hand for {ticker} ({PX.source} market, {len(c)} closes)")
    print(f"   first closes : {c[:4].tolist()}")
    p0, p1 = c[0], c[1]
    simple, log = p1 / p0 - 1, math.log(p1 / p0)
    print(f"   day 1 simple return = {p1}/{p0} - 1 = {simple:+.5f}")
    print(f"   day 1 log return    = ln({p1}/{p0}) = {log:+.5f}")
    r = c[1:] / c[:-1] - 1
    lr = np.log(c[1:] / c[:-1])
    print(f"   product of (1 + simple) over {len(r)} days - 1 = {np.prod(1 + r) - 1:+.4f}")
    print(f"   exp(sum of log returns) - 1                  = {math.exp(lr.sum()) - 1:+.4f}")
    print(f"   last/first - 1 = {c[-1]}/{c[0]} - 1           = {c[-1] / c[0] - 1:+.4f}")
    years = len(r) / TRADING_DAYS
    print(f"2) Annualising ({TRADING_DAYS} trading days a year, {years:.2f} years of data)")
    print(f"   mean daily return {r.mean():.6f} x 252        = {r.mean() * 252:.4f}  (arithmetic mean)")
    print(f"   (last/first)^(1/years) - 1                  = {(c[-1] / c[0]) ** (1 / years) - 1:.4f}  (CAGR, what you earned)")
    print(f"   daily std {r.std(ddof=1):.6f} x sqrt(252)={math.sqrt(252):.3f}   = {r.std(ddof=1) * math.sqrt(252):.4f}  (volatility)")
    # arithmetic mean - variance/2 is the usual bridge between the two return numbers
    print(f"   check: mean - vol^2/2 = {r.mean() * 252 - (r.std(ddof=1) ** 2 * 252) / 2:.4f}, close to the log-return mean x 252 = {lr.mean() * 252:.4f}")


def show_schema() -> None:
    print("3) What the model sees for one tool (built from type hints + docstring)")
    print("   " + json.dumps(get_return_stats.spec()))


# ---------- the agent ---------------------------------------------------------
INSTRUCTIONS = (
    "You are a finance data assistant. Never do arithmetic in your head and never quote a "
    "number from memory: every number in your answer must come from a tool result. "
    "State the data source. This is education, not investment advice.")


def _answer_from_tool(messages: list[dict]) -> str:
    """Stands in for the model's last turn: it reads the tool result and words it.
    A real model does the same thing; the number is copied, not computed."""
    stats = json.loads(messages[-1]["content"])
    return (f"{stats['ticker']}'s annual volatility was {stats['vol_annual']:.1%} over "
            f"{stats['days']} trading days ({stats['source']} data). Figure from get_return_stats. "
            "Education, not investment advice.")


def run_agent(ticker: str = TICKER) -> None:
    print(f"4) Agent: \"What was {ticker}'s annual volatility?\"")
    llm = ScriptedLLM([{"tool": "get_return_stats", "args": {"ticker": ticker}}, _answer_from_tool])
    agent = Agent("finance-data", INSTRUCTIONS, TOOLS, llm=llm, max_steps=4)
    res = agent.run(f"What was {ticker}'s annual volatility?")
    for line in res.trace().splitlines():
        print("   " + line)
    print("   answer:", res.output)


def run_bad_ticker() -> None:
    print("5) A wrong ticker: the tool error goes back to the model as text, the loop does not crash")
    llm = ScriptedLLM([{"tool": "get_return_stats", "args": {"ticker": "ZZZZ"}},
                       lambda m: "I could not find ZZZZ. " + m[-1]["content"].split(";")[0] + "."])
    res = Agent("finance-data", INSTRUCTIONS, TOOLS, llm=llm).run("Volatility of ZZZZ?")
    print("   tool said:", res.steps[1].detail[:78])
    print("   answer   :", res.output)


def run_calculator() -> None:
    print("6) calculator tool: arithmetic the model must not do itself")
    for e in ["0.018759 * sqrt(252)", "(149.86 / 75.99) ** (1 / 2.996) - 1", "__import__('os')"]:
        try:
            print(f"   {e:38} -> {calculator(expression=e)}")
        except Exception as err:
            print(f"   {e:38} -> refused: {err}")


def main() -> None:
    returns_lesson()
    show_schema()
    run_agent()
    run_bad_ticker()
    run_calculator()
    print(f"   sector lookup: {get_sector(ticker=TICKER)}   corr: {get_correlation(ticker_a='ALFA', ticker_b='BOND')}")
    print(f"   fundamentals : {get_fundamentals(ticker=TICKER)}")


if __name__ == "__main__":
    main()
