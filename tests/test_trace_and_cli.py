import json

import pytest

from agentlab.agent import Agent
from agentlab.cli import main
from agentlab.model import RuleModel
from agentlab.tools import default_registry
from agentlab.trace import Step, Trace


def sample_trace():
    return Agent(RuleModel(), default_registry()).run("What's the weather in Dallas in fahrenheit?")


def test_jsonl_round_trip(tmp_path):
    trace = sample_trace()
    path = trace.save(tmp_path / "t.jsonl")
    lines = path.read_text().splitlines()
    assert json.loads(lines[0])["event"] == "run"
    assert all(json.loads(line)["event"] == "step" for line in lines[1:])
    assert Trace.from_jsonl(path.read_text()).to_dict() == trace.to_dict()
    assert Trace.from_dict(trace.to_dict()).to_dict() == trace.to_dict()


def test_render_shows_calls_and_answer():
    text = sample_trace().render()
    assert "CALL get_weather" in text
    assert "CALL convert_units" in text
    assert "ANSWER It's 86.0°F" in text
    assert "Stop reason: answered" in text


def test_step_rejects_unknown_kind():
    with pytest.raises(ValueError):
        Step(index=1, kind="dance")


def test_cli_suite_writes_reports_and_traces(tmp_path, capsys):
    assert main(["suite", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "suite.md").exists()
    assert json.loads((tmp_path / "suite.json").read_text())["passed"] == 9
    assert (tmp_path / "traces" / "weather_two_step.jsonl").exists()
    assert "Passed **9 / 9**" in capsys.readouterr().out


def test_cli_gallery_exits_zero_when_all_bugs_caught(tmp_path):
    assert main(["gallery", "--out", str(tmp_path)]) == 0
    assert "| looping_agent |" in (tmp_path / "gallery.md").read_text()


def test_cli_trace_and_list(capsys):
    assert main(["trace", "hallucinates_after_failure"]) == 0
    out = capsys.readouterr().out
    assert "[FAIL] admits_tool_failure" in out
    assert main(["trace", "math"]) == 0
    assert main(["list"]) == 0
    assert main(["trace", "nope"]) == 2
