# file: ch05_tools/tools.py
import ast
import operator

FAKE_WEATHER = {"pune": (31, "sunny"), "london": (14, "light rain"),
                "tokyo": (22, "cloudy")}


def get_weather(city: str) -> str:
    """Mock weather lookup. A real version would call a weather API."""
    temp, sky = FAKE_WEATHER.get(city.lower(), (None, None))
    if temp is None:
        return f"No weather data for {city}."
    return f"{city}: {temp}°C, {sky}"


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}


def _evaluate(node: ast.AST) -> float:
    """Walk the parsed expression, allowing only numbers and + - * /."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_evaluate(node.operand))
    raise ValueError("only numbers and + - * / are allowed")


def calculator(expression: str) -> str:
    """Safely evaluate an arithmetic expression such as '48213 * 7907'."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_evaluate(tree.body))
    except (SyntaxError, ValueError, ZeroDivisionError) as err:
        return f"error: {err}"
