"""Step-by-step trace of one agent run.

A trace is the flight recorder for an agent. Each step says what the model
wanted to do (its thought and action), what happened (the tool's output or
error), and how long it took. When a check fails, the trace is how you
explain *why*.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STEP_KINDS = ("tool_call", "final_answer", "guard")


@dataclass
class Step:
    index: int
    kind: str  # tool_call | final_answer | guard
    thought: str = ""
    tool: str | None = None
    args: dict[str, Any] | None = None
    observation: Any = None
    error: str | None = None
    answer: str | None = None
    duration_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in STEP_KINDS:
            raise ValueError(f"unknown step kind {self.kind!r}")

    def call_key(self) -> str | None:
        """Stable identity of a tool call, used to spot repeats."""
        if self.tool is None:
            return None
        return f"{self.tool}:{json.dumps(self.args, sort_keys=True, default=str)}"


@dataclass
class Trace:
    task: str
    agent: str = "agent"
    steps: list[Step] = field(default_factory=list)
    stop_reason: str | None = None  # answered | max_steps | loop_detected
    final_answer: str | None = None

    def add(self, **kwargs: Any) -> Step:
        step = Step(index=len(self.steps) + 1, **kwargs)
        self.steps.append(step)
        return step

    @property
    def tool_steps(self) -> list[Step]:
        return [s for s in self.steps if s.kind == "tool_call"]

    def tools_used(self) -> list[str]:
        return [s.tool for s in self.tool_steps if s.tool]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "agent": self.agent,
            "stop_reason": self.stop_reason,
            "final_answer": self.final_answer,
            "steps": [asdict(s) for s in self.steps],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Trace":
        trace = cls(
            task=data["task"],
            agent=data.get("agent", "agent"),
            stop_reason=data.get("stop_reason"),
            final_answer=data.get("final_answer"),
        )
        trace.steps = [Step(**s) for s in data.get("steps", [])]
        return trace

    def to_jsonl(self) -> str:
        """One JSON object per line: a header line, then one line per step."""
        header = {
            "event": "run",
            "task": self.task,
            "agent": self.agent,
            "stop_reason": self.stop_reason,
            "final_answer": self.final_answer,
        }
        lines = [json.dumps(header, default=str)]
        lines += [json.dumps({"event": "step", **asdict(s)}, default=str) for s in self.steps]
        return "\n".join(lines) + "\n"

    @classmethod
    def from_jsonl(cls, text: str) -> "Trace":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        header, steps = rows[0], rows[1:]
        trace = cls(
            task=header["task"],
            agent=header.get("agent", "agent"),
            stop_reason=header.get("stop_reason"),
            final_answer=header.get("final_answer"),
        )
        for row in steps:
            row.pop("event", None)
            trace.steps.append(Step(**row))
        return trace

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_jsonl(), encoding="utf-8")
        return path

    def render(self) -> str:
        """Human-readable view for terminals and reports."""
        out = [f"Task: {self.task}", f"Agent: {self.agent}"]
        for s in self.steps:
            if s.kind == "tool_call":
                head = f"  {s.index}. CALL {s.tool}({json.dumps(s.args, default=str)})"
                result = f"ERROR {s.error}" if s.error else f"-> {json.dumps(s.observation, default=str)}"
                out.append(head)
                if s.thought:
                    out.append(f"       thought: {s.thought}")
                out.append(f"       {result}")
            elif s.kind == "guard":
                out.append(f"  {s.index}. GUARD blocked {s.tool}({json.dumps(s.args, default=str)}): {s.error}")
            else:
                out.append(f"  {s.index}. ANSWER {s.answer}")
        out.append(f"Stop reason: {self.stop_reason}")
        return "\n".join(out)
