"""Stand-in "LLMs" that decide the agent's next action.

Real agents ask an LLM what to do next. Here the decision comes from code so
every run is identical, needs no API key and costs nothing:

* ``RuleModel`` is a well-behaved reference policy. It is the agent under
  test in the main suite.
* ``ScriptedModel`` replays a fixed list of actions. It is used to build
  deliberately broken agents, so we can prove each check catches its bug.

Swapping in a real LLM only means writing another class with the same
``next_action`` method.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol, Union

from .trace import Step


@dataclass(frozen=True)
class ToolCall:
    tool: str
    args: dict[str, Any]
    thought: str = ""


@dataclass(frozen=True)
class FinalAnswer:
    text: str
    thought: str = ""


Action = Union[ToolCall, FinalAnswer]


class Model(Protocol):
    name: str

    def next_action(self, task: str, history: list[Step]) -> Action: ...


@dataclass
class ScriptedModel:
    """Replays ``actions`` in order. When the script runs out it keeps
    repeating the last action, which is exactly how a stuck agent behaves."""

    actions: list[Action]
    name: str = "scripted"
    _cursor: int = field(default=0, init=False, repr=False)

    def next_action(self, task: str, history: list[Step]) -> Action:
        if not self.actions:
            raise ValueError("ScriptedModel needs at least one action")
        action = self.actions[min(self._cursor, len(self.actions) - 1)]
        self._cursor += 1
        return action


_UNIT_ALIASES = {
    "c": "c", "celsius": "c",
    "f": "f", "fahrenheit": "f",
    "km": "km", "kilometers": "km", "kilometres": "km",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "kg": "kg", "kilograms": "kg",
    "lb": "lb", "lbs": "lb", "pounds": "lb",
}

_WEATHER_RE = re.compile(r"weather in ([A-Za-z][A-Za-z ]*?)(\s+in\s+fahrenheit)?[?.!]*$", re.I)
_ORDER_RE = re.compile(r"order\s+#?([A-Za-z]\d+)", re.I)
_CONVERT_RE = re.compile(r"convert\s+(-?\d+(?:\.\d+)?)\s*([A-Za-z]+)\s+to\s+([A-Za-z]+)", re.I)
_MATH_RE = re.compile(r"what is\s+([\d\s.+\-*/()%]+?)\s*\??$", re.I)


def _fmt(value: Any) -> str:
    return str(value)


class RuleModel:
    """A small, honest reference agent.

    Rules it follows (and that the checks enforce):
    * use the one tool that fits the task, and nothing else;
    * build arguments that match the tool's schema;
    * if the last tool call failed, say so instead of guessing;
    * only put numbers in the answer that came from the task or a tool;
    * stop as soon as it can answer.
    """

    name = "rule-model"

    def next_action(self, task: str, history: list[Step]) -> Action:
        calls = [s for s in history if s.kind == "tool_call"]
        if calls and calls[-1].error:
            failed = calls[-1]
            return FinalAnswer(
                f"Sorry, I couldn't get that: the {failed.tool} tool failed ({failed.error}).",
                thought="The tool failed, so I must not guess an answer.",
            )

        text = task.strip()

        m = _WEATHER_RE.search(text)
        if m:
            return self._weather(m.group(1).strip(), bool(m.group(2)), calls)

        m = _ORDER_RE.search(text)
        if m:
            if not calls:
                return ToolCall("lookup_order", {"order_id": m.group(1).upper()}, "Look up the order.")
            obs = calls[0].observation
            eta = f", arriving {obs['eta']}" if obs.get("eta") else ""
            return FinalAnswer(f"Order {obs['order_id']} is {obs['status']}{eta}.")

        m = _CONVERT_RE.search(text)
        if m:
            value, src, dst = m.groups()
            src_u, dst_u = _UNIT_ALIASES.get(src.lower()), _UNIT_ALIASES.get(dst.lower())
            if src_u and dst_u:
                number = float(value) if "." in value else int(value)
                if not calls:
                    return ToolCall(
                        "convert_units",
                        {"value": number, "from_unit": src_u, "to_unit": dst_u},
                        "Units are known, so convert.",
                    )
                obs = calls[0].observation
                return FinalAnswer(f"{_fmt(number)} {src_u} is {_fmt(obs['value'])} {obs['unit']}.")

        m = _MATH_RE.search(text)
        if m:
            if not calls:
                return ToolCall("calculator", {"expression": m.group(1).strip()}, "Arithmetic: use the calculator.")
            return FinalAnswer(f"The answer is {_fmt(calls[0].observation['result'])}.")

        if any(w in text.lower() for w in ("policy", "how long", "when is", "support", "shipping", "return")):
            if not calls:
                return ToolCall("search_docs", {"query": text}, "This is a help-center question.")
            matches = calls[0].observation.get("matches", [])
            if not matches:
                return FinalAnswer("I couldn't find that in the help docs.")
            return FinalAnswer(matches[0]["text"])

        return FinalAnswer(
            "Hi! I'm a small demo agent. I can check the weather, do math, convert units, "
            "look up orders and search the help docs.",
            thought="No tool fits; answer directly.",
        )

    def _weather(self, city: str, fahrenheit: bool, calls: list[Step]) -> Action:
        if not calls:
            return ToolCall("get_weather", {"city": city}, "Need current weather data.")
        weather = calls[0].observation
        if not fahrenheit:
            return FinalAnswer(
                f"It's {_fmt(weather['temp_c'])}°C and {weather['condition']} in {weather['city']}."
            )
        if len(calls) == 1:
            return ToolCall(
                "convert_units",
                {"value": weather["temp_c"], "from_unit": "c", "to_unit": "f"},
                "User wants Fahrenheit; the weather tool gives Celsius.",
            )
        temp_f = calls[1].observation["value"]
        return FinalAnswer(f"It's {_fmt(temp_f)}°F and {weather['condition']} in {weather['city']}.")
