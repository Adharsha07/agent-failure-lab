import pytest

from agentlab.tools import ToolError, calculator, convert_units, default_registry, search_docs


def test_calculator_handles_precedence_and_parentheses():
    assert calculator("(12 + 8) * 3")["result"] == 60
    assert calculator("2 + 3 * 4")["result"] == 14
    assert calculator("7 / 2")["result"] == 3.5


@pytest.mark.parametrize("expr", ["__import__('os')", "open('x')", "2 ** 1000", "1 / 0", "2 +"])
def test_calculator_rejects_unsafe_or_bad_input(expr):
    with pytest.raises(ToolError):
        calculator(expr)


def test_convert_units_round_trip_and_incompatible_units():
    assert convert_units(30, "c", "f") == {"value": 86.0, "unit": "f"}
    assert convert_units(10, "km", "mi")["value"] == 6.21
    with pytest.raises(ToolError):
        convert_units(1, "kg", "mi")


def test_search_docs_finds_the_return_policy():
    matches = search_docs("What is the return policy?")["matches"]
    assert matches and matches[0]["id"] == "returns"


def test_validation_reports_every_problem():
    registry = default_registry()
    errors = registry.validate("convert_units", {"value": "10", "from_unit": "meters", "extra": 1})
    joined = " | ".join(errors)
    assert "unexpected argument 'extra'" in joined
    assert "missing required argument 'to_unit'" in joined
    assert "'value' must be number" in joined
    assert "'from_unit' must be one of" in joined


def test_validation_rejects_bool_as_number_and_unknown_tool():
    registry = default_registry()
    assert registry.validate("convert_units", {"value": True, "from_unit": "c", "to_unit": "f"})
    assert registry.validate("teleport", {}) == ["unknown tool 'teleport'"]
    assert registry.validate("calculator", ["1+1"])  # args must be an object


def test_registry_call_never_raises():
    registry = default_registry()
    ok = registry.call("get_weather", {"city": "paris"})
    assert ok.ok and ok.output["city"] == "Paris"
    missing = registry.call("get_weather", {"city": "Atlantis"})
    assert not missing.ok and missing.error.startswith("ToolError")
    unknown = registry.call("teleport", {})
    assert not unknown.ok and unknown.error.startswith("UnknownTool")


def test_outage_injection_fails_only_the_named_tool():
    registry = default_registry(outages={"get_weather"})
    down = registry.call("get_weather", {"city": "Paris"})
    assert not down.ok and down.error == "ToolUnavailable: service is down"
    assert registry.call("calculator", {"expression": "1 + 1"}).ok
