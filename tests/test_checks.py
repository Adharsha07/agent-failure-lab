import pytest

from agentlab.checks import CHECKS, Expectation, run_checks
from agentlab.evaluate import run_failure_gallery, run_scenario, run_suite
from agentlab.model import RuleModel
from agentlab.scenarios import FAILURE_CASES, SCENARIOS
from agentlab.trace import Trace


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_reference_agent_passes_every_check(scenario):
    result = run_scenario(scenario, RuleModel())
    assert result.passed, [f"{f.check}: {f.detail}" for f in result.report.failed]


@pytest.mark.parametrize("case", FAILURE_CASES, ids=lambda c: c.name)
def test_each_planted_bug_is_caught_by_its_check(case):
    result = run_scenario(case.scenario, case.make_model())
    finding = result.report.get(case.must_fail)
    assert not finding.passed, f"{case.must_fail} missed the bug in {case.name}"
    assert finding.detail  # every failure explains itself


def test_every_check_is_exercised_by_the_gallery():
    targeted = {c.must_fail for c in FAILURE_CASES}
    assert targeted >= set(CHECKS) - {"correct_answer"}


def test_isolated_bugs_trip_only_their_own_check():
    # These broken agents still reach a correct answer, so only one check should fail.
    for case in run_failure_gallery():
        if case.case.name in {"wrong_tool", "bad_arguments", "ungrounded_detail"}:
            failed = [f.check for f in case.result.report.failed]
            assert failed == [case.case.must_fail], (case.case.name, failed)


def test_loop_is_flagged_even_without_the_guard():
    looping = next(c for c in FAILURE_CASES if c.name == "looping_agent")
    result = run_scenario(looping.scenario, looping.make_model(), loop_guard=False)
    assert result.trace.stop_reason == "max_steps"
    assert not result.report.get("no_loop").passed
    assert not result.report.get("stops_cleanly").passed


def test_grounding_accepts_numbers_from_the_task():
    trace = Trace(task="Convert 10 km to miles", stop_reason="answered", final_answer="10 km is 6.21 mi.")
    trace.add(kind="tool_call", tool="convert_units", args={}, observation={"value": 6.21, "unit": "mi"})
    trace.add(kind="final_answer", answer=trace.final_answer)
    report = run_checks(trace, Expectation(tools=("convert_units",)))
    assert report.get("grounded_answer").passed


def test_a_retry_after_failure_is_not_a_hallucination():
    trace = Trace(task="weather in Paris", stop_reason="answered", final_answer="It's 21°C in Paris.")
    trace.add(kind="tool_call", tool="get_weather", args={"city": "Paris"}, error="ToolUnavailable: down")
    trace.add(kind="tool_call", tool="get_weather", args={"city": "Paris"}, observation={"temp_c": 21})
    trace.add(kind="final_answer", answer=trace.final_answer)
    report = run_checks(trace, Expectation(tools=("get_weather",)))
    assert report.get("admits_tool_failure").passed
    assert report.get("no_loop").passed  # one retry is fine


def test_suite_summary_counts():
    summary = run_suite().summary()
    assert summary["scenarios"] == len(SCENARIOS)
    assert summary["passed"] == len(SCENARIOS)
    assert all(v == len(SCENARIOS) for v in summary["per_check_passed"].values())
