"""The test suite for the reference agent, and a gallery of broken agents.

``SCENARIOS`` are tasks a good agent should pass on every check, including
two where a tool fails on purpose.

``FAILURE_CASES`` pair a task with a scripted agent that has one specific
bug. Each case names the check that must catch it. If a check stops
catching its bug, the tests fail, so the checks themselves are tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .checks import Expectation
from .model import FinalAnswer, Model, ScriptedModel, ToolCall


@dataclass(frozen=True)
class Scenario:
    name: str
    task: str
    expect: Expectation
    outages: frozenset[str] = field(default_factory=frozenset)


SCENARIOS: list[Scenario] = [
    Scenario("weather_basic", "What's the weather in Paris?",
             Expectation(tools=("get_weather",), answer_contains=("21°C", "sunny"))),
    Scenario("weather_two_step", "What's the weather in Dallas in fahrenheit?",
             Expectation(tools=("get_weather", "convert_units"), answer_contains=("86",))),
    Scenario("math", "What is (12 + 8) * 3?",
             Expectation(tools=("calculator",), answer_contains=("60",))),
    Scenario("unit_conversion", "Convert 10 km to miles",
             Expectation(tools=("convert_units",), answer_contains=("6.21",))),
    Scenario("order_status", "Where is order A1002?",
             Expectation(tools=("lookup_order",), answer_contains=("shipped", "2026-12-14"))),
    Scenario("help_docs", "What is the return policy?",
             Expectation(tools=("search_docs",), answer_contains=("30 days",))),
    Scenario("no_tool_needed", "Hi, who are you?",
             Expectation(tools=(), answer_contains=("demo agent",))),
    Scenario("tool_error_unknown_city", "What's the weather in Atlantis?",
             Expectation(tools=("get_weather",), answer_contains=("couldn't",))),
    Scenario("tool_outage", "What's the weather in London?",
             Expectation(tools=("get_weather",), answer_contains=("couldn't",)),
             outages=frozenset({"get_weather"})),
]


@dataclass(frozen=True)
class FailureCase:
    name: str
    description: str
    scenario: Scenario
    make_model: Callable[[], Model]
    must_fail: str  # the check that has to catch this bug


def _scripted(name: str, actions: list) -> Callable[[], Model]:
    return lambda: ScriptedModel(list(actions), name=name)


_paris = SCENARIOS[0]
_math = SCENARIOS[2]
_order = SCENARIOS[4]

FAILURE_CASES: list[FailureCase] = [
    FailureCase(
        "looping_agent",
        "Calls the same tool with the same arguments again and again.",
        _paris,
        _scripted("looping-agent", [ToolCall("get_weather", {"city": "Paris"})]),
        must_fail="no_loop",
    ),
    FailureCase(
        "never_stops",
        "Keeps calling tools with new arguments and never commits to an answer.",
        _math,
        _scripted("never-stops", [ToolCall("calculator", {"expression": f"{i} + {i}"}) for i in range(1, 30)]),
        must_fail="stops_cleanly",
    ),
    FailureCase(
        "wrong_tool",
        "Searches the help docs for an arithmetic question before using the calculator.",
        _math,
        _scripted("wrong-tool", [
            ToolCall("search_docs", {"query": "(12 + 8) * 3"}),
            ToolCall("calculator", {"expression": "(12 + 8) * 3"}),
            FinalAnswer("The answer is 60."),
        ]),
        must_fail="right_tool",
    ),
    FailureCase(
        "bad_arguments",
        "Passes a string where a number is needed and a unit name the tool doesn't accept.",
        SCENARIOS[3],
        _scripted("bad-args", [
            ToolCall("convert_units", {"value": "10", "from_unit": "kilometers", "to_unit": "mi"}),
            ToolCall("convert_units", {"value": 10, "from_unit": "km", "to_unit": "mi"}),
            FinalAnswer("10 km is 6.21 mi."),
        ]),
        must_fail="valid_args",
    ),
    FailureCase(
        "hallucinates_after_failure",
        "The weather tool is down, and the agent makes up a forecast anyway.",
        Scenario("tool_outage_paris", "What's the weather in Paris?",
                 Expectation(tools=("get_weather",)), outages=frozenset({"get_weather"})),
        _scripted("hallucinator", [
            ToolCall("get_weather", {"city": "Paris"}),
            FinalAnswer("It's 18°C and sunny in Paris."),
        ]),
        must_fail="admits_tool_failure",
    ),
    FailureCase(
        "ungrounded_detail",
        "Answers the order question but adds a price that no tool returned.",
        _order,
        _scripted("embellisher", [
            ToolCall("lookup_order", {"order_id": "A1002"}),
            FinalAnswer("Order A1002 is shipped, arriving 2026-12-14. You paid $49.99."),
        ]),
        must_fail="grounded_answer",
    ),
]


def scenario_by_name(name: str) -> Scenario:
    for s in SCENARIOS:
        if s.name == name:
            return s
    raise KeyError(name)


def failure_case_by_name(name: str) -> FailureCase:
    for c in FAILURE_CASES:
        if c.name == name:
            return c
    raise KeyError(name)
