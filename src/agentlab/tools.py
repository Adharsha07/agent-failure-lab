"""Tools the agent can call, with argument validation and fault injection.

Every tool declares a small schema for its arguments. The registry checks a
call against that schema *before* running the tool, so a model that passes
bad arguments gets a clear error back instead of crashing the tool or getting
garbage. The registry can also simulate an outage for any tool, which is how
the tests check that the agent stays honest when a tool fails.
"""

from __future__ import annotations

import ast
import operator
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class ToolError(Exception):
    """Raised by a tool when it cannot answer (bad input, no data, ...)."""


_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
}


@dataclass(frozen=True)
class Param:
    type: str
    required: bool = True
    enum: tuple[Any, ...] | None = None
    description: str = ""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    params: dict[str, Param]
    fn: Callable[..., Any]

    def validate(self, args: Any) -> list[str]:
        """Return a list of problems with ``args``; empty means valid."""
        if not isinstance(args, dict):
            return [f"arguments must be an object, got {type(args).__name__}"]
        errors: list[str] = []
        for name in args:
            if name not in self.params:
                errors.append(f"unexpected argument '{name}'")
        for name, spec in self.params.items():
            if name not in args:
                if spec.required:
                    errors.append(f"missing required argument '{name}'")
                continue
            value = args[name]
            check = _TYPE_CHECKS[spec.type]
            if not check(value):
                errors.append(
                    f"argument '{name}' must be {spec.type}, got {type(value).__name__}"
                )
            elif spec.enum is not None and value not in spec.enum:
                allowed = ", ".join(map(str, spec.enum))
                errors.append(f"argument '{name}' must be one of [{allowed}], got {value!r}")
        return errors


@dataclass
class ToolResult:
    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0


@dataclass
class ToolRegistry:
    """Holds the tools and runs calls safely.

    ``outages`` is a set of tool names that should fail as if the service
    behind them were down. Use it to inject faults in tests.
    """

    tools: dict[str, Tool] = field(default_factory=dict)
    outages: set[str] = field(default_factory=set)

    def register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def names(self) -> list[str]:
        return sorted(self.tools)

    def validate(self, name: str, args: Any) -> list[str]:
        if name not in self.tools:
            return [f"unknown tool '{name}'"]
        return self.tools[name].validate(args)

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        """Run a tool. Never raises: failures come back as ``ok=False``."""
        start = time.perf_counter()
        if name not in self.tools:
            return ToolResult(ok=False, error=f"UnknownTool: no tool named '{name}'")
        if name in self.outages:
            return ToolResult(ok=False, error="ToolUnavailable: service is down")
        try:
            output = self.tools[name].fn(**args)
            ok, error = True, None
        except ToolError as exc:
            output, ok, error = None, False, f"ToolError: {exc}"
        except Exception as exc:  # a crashing tool must not crash the agent
            output, ok, error = None, False, f"{type(exc).__name__}: {exc}"
        elapsed = (time.perf_counter() - start) * 1000
        return ToolResult(ok=ok, output=output, error=error, duration_ms=round(elapsed, 3))


# --------------------------------------------------------------------------
# Built-in demo tools. All data is fictional and local, so runs repeat.
# --------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolError("exponent too large")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ToolError("only numbers and + - * / % ** ( ) are allowed")


def calculator(expression: str) -> dict[str, Any]:
    """Safely evaluate arithmetic. Never uses eval()."""
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"could not parse expression: {expression!r}") from exc
    try:
        value = _eval_node(tree)
    except ZeroDivisionError as exc:
        raise ToolError("division by zero") from exc
    if isinstance(value, float):
        value = round(value, 10)
        if value.is_integer():
            value = int(value)
    return {"expression": expression, "result": value}


WEATHER = {
    "Paris": {"temp_c": 21, "condition": "sunny"},
    "London": {"temp_c": 14, "condition": "rainy"},
    "Dallas": {"temp_c": 30, "condition": "clear"},
    "Richmond": {"temp_c": 9, "condition": "cloudy"},
}


def get_weather(city: str) -> dict[str, Any]:
    key = city.strip().title()
    if key not in WEATHER:
        raise ToolError(f"no weather data for {city!r}")
    return {"city": key, **WEATHER[key]}


_UNITS = ("c", "f", "km", "mi", "kg", "lb")
_CONVERSIONS: dict[tuple[str, str], Callable[[float], float]] = {
    ("c", "f"): lambda v: v * 9 / 5 + 32,
    ("f", "c"): lambda v: (v - 32) * 5 / 9,
    ("km", "mi"): lambda v: v * 0.621371,
    ("mi", "km"): lambda v: v / 0.621371,
    ("kg", "lb"): lambda v: v * 2.20462,
    ("lb", "kg"): lambda v: v / 2.20462,
}


def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    if from_unit == to_unit:
        return {"value": value, "unit": to_unit}
    fn = _CONVERSIONS.get((from_unit, to_unit))
    if fn is None:
        raise ToolError(f"cannot convert {from_unit} to {to_unit}")
    return {"value": round(fn(value), 2), "unit": to_unit}


ORDERS = {
    "A1001": {"status": "delivered", "eta": None},
    "A1002": {"status": "shipped", "eta": "2026-12-14"},
    "A1003": {"status": "processing", "eta": "2026-12-18"},
}


def lookup_order(order_id: str) -> dict[str, Any]:
    key = order_id.strip().upper()
    if key not in ORDERS:
        raise ToolError(f"no order with id {order_id!r}")
    return {"order_id": key, **ORDERS[key]}


DOCS = [
    {"id": "returns", "text": "Items can be returned within 30 days of delivery for a full refund."},
    {"id": "shipping", "text": "Standard shipping takes 3 to 5 business days."},
    {"id": "support", "text": "Support is available by chat on weekdays from 9am to 6pm Eastern."},
]
_STOPWORDS = {"the", "is", "a", "an", "what", "how", "do", "i", "you", "your", "of", "for", "to"}


def _terms(text: str) -> set[str]:
    """Lowercase words, minus stopwords, cut to 5 letters as a crude stem."""
    words = {w.strip("?.,!'\"").lower() for w in text.split()}
    return {w[:5] for w in words if w and w not in _STOPWORDS}


def search_docs(query: str) -> dict[str, Any]:
    query_terms = _terms(query)
    scored = []
    for doc in DOCS:
        overlap = len(query_terms & (_terms(doc["text"]) | _terms(doc["id"])))
        if overlap:
            scored.append((overlap, doc))
    scored.sort(key=lambda pair: -pair[0])
    return {"query": query, "matches": [doc for _, doc in scored[:2]]}


def default_registry(outages: set[str] | None = None) -> ToolRegistry:
    registry = ToolRegistry(outages=set(outages or ()))
    registry.register(
        Tool(
            "calculator",
            "Evaluate an arithmetic expression.",
            {"expression": Param("string", description="e.g. '(2 + 3) * 4'")},
            calculator,
        )
    )
    registry.register(
        Tool(
            "get_weather",
            "Current weather for a city, temperature in Celsius.",
            {"city": Param("string")},
            get_weather,
        )
    )
    registry.register(
        Tool(
            "convert_units",
            "Convert a value between units (c/f, km/mi, kg/lb).",
            {
                "value": Param("number"),
                "from_unit": Param("string", enum=_UNITS),
                "to_unit": Param("string", enum=_UNITS),
            },
            convert_units,
        )
    )
    registry.register(
        Tool("lookup_order", "Status of a customer order.", {"order_id": Param("string")}, lookup_order)
    )
    registry.register(
        Tool("search_docs", "Search the help-center docs.", {"query": Param("string")}, search_docs)
    )
    return registry
