from agentlab.agent import Agent
from agentlab.model import FinalAnswer, RuleModel, ScriptedModel, ToolCall
from agentlab.tools import default_registry


def run(actions, **kwargs):
    agent = Agent(ScriptedModel(actions), default_registry(), **kwargs)
    return agent.run("test task")


def test_final_answer_stops_the_loop():
    trace = run([ToolCall("calculator", {"expression": "1 + 1"}), FinalAnswer("2")])
    assert trace.stop_reason == "answered"
    assert trace.final_answer == "2"
    assert [s.kind for s in trace.steps] == ["tool_call", "final_answer"]
    assert trace.steps[0].observation["result"] == 2


def test_step_budget_stops_an_agent_that_never_answers():
    actions = [ToolCall("calculator", {"expression": f"{i} + 1"}) for i in range(50)]
    trace = run(actions, max_steps=5)
    assert trace.stop_reason == "max_steps"
    assert len(trace.steps) == 5
    assert trace.final_answer is None


def test_loop_guard_blocks_the_third_identical_call():
    trace = run([ToolCall("get_weather", {"city": "Paris"})])
    assert trace.stop_reason == "loop_detected"
    assert [s.kind for s in trace.steps] == ["tool_call", "tool_call", "guard"]
    assert "LoopDetected" in trace.steps[-1].error


def test_without_loop_guard_a_loop_burns_the_whole_budget():
    trace = run([ToolCall("get_weather", {"city": "Paris"})], loop_guard=False, max_steps=8)
    assert trace.stop_reason == "max_steps"
    assert len(trace.steps) == 8


def test_invalid_arguments_never_reach_the_tool(monkeypatch):
    registry = default_registry()
    calls = []
    monkeypatch.setattr(registry, "call", lambda *a, **k: calls.append(a))
    agent = Agent(ScriptedModel([ToolCall("calculator", {"expr": "1"}), FinalAnswer("done")]), registry)
    trace = agent.run("t")
    assert calls == []
    assert trace.steps[0].error.startswith("InvalidArguments")


def test_unknown_tool_is_recorded_not_raised():
    trace = run([ToolCall("teleport", {"to": "Mars"}), FinalAnswer("I can't do that.")])
    assert trace.steps[0].error.startswith("InvalidArguments: unknown tool")
    assert trace.stop_reason == "answered"


def test_rule_model_uses_two_tools_for_fahrenheit():
    trace = Agent(RuleModel(), default_registry()).run("What's the weather in Dallas in fahrenheit?")
    assert trace.tools_used() == ["get_weather", "convert_units"]
    assert trace.final_answer == "It's 86.0°F and clear in Dallas."


def test_rule_model_admits_failure_when_tool_is_down():
    trace = Agent(RuleModel(), default_registry(outages={"get_weather"})).run("What's the weather in Paris?")
    assert "couldn't" in trace.final_answer
    assert "21" not in trace.final_answer


def test_runs_are_deterministic_apart_from_timing():
    def strip(trace):
        d = trace.to_dict()
        for s in d["steps"]:
            s.pop("duration_ms")
        return d

    a = Agent(RuleModel(), default_registry()).run("What is (12 + 8) * 3?")
    b = Agent(RuleModel(), default_registry()).run("What is (12 + 8) * 3?")
    assert strip(a) == strip(b)
