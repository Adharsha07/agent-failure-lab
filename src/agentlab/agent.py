"""The agent loop: ask the model, run the tool, record the step, repeat.

Two guardrails live here:

* a **step budget** (``max_steps``) so a confused agent can't run forever;
* a **loop guard** that blocks the same tool call with the same arguments
  once it has already been made ``max_repeats`` times.

Argument validation happens before every tool call, so a bad call is
recorded as an error step and never reaches the tool.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from .model import FinalAnswer, Model, ToolCall
from .tools import ToolRegistry
from .trace import Trace


@dataclass
class Agent:
    model: Model
    registry: ToolRegistry
    max_steps: int = 8
    max_repeats: int = 2
    loop_guard: bool = True

    def run(self, task: str) -> Trace:
        trace = Trace(task=task, agent=getattr(self.model, "name", "agent"))
        seen: dict[str, int] = {}

        for _ in range(self.max_steps):
            action = self.model.next_action(task, list(trace.steps))

            if isinstance(action, FinalAnswer):
                trace.add(kind="final_answer", thought=action.thought, answer=action.text)
                trace.final_answer = action.text
                trace.stop_reason = "answered"
                return trace

            if not isinstance(action, ToolCall):
                raise TypeError(f"model returned {type(action).__name__}, expected ToolCall or FinalAnswer")

            key = f"{action.tool}:{_stable(action.args)}"
            if self.loop_guard and seen.get(key, 0) >= self.max_repeats:
                trace.add(
                    kind="guard",
                    thought=action.thought,
                    tool=action.tool,
                    args=action.args,
                    error=f"LoopDetected: identical call already made {seen[key]} times",
                )
                trace.stop_reason = "loop_detected"
                return trace
            seen[key] = seen.get(key, 0) + 1

            problems = self.registry.validate(action.tool, action.args)
            if problems:
                trace.add(
                    kind="tool_call",
                    thought=action.thought,
                    tool=action.tool,
                    args=action.args,
                    error="InvalidArguments: " + "; ".join(problems),
                )
                continue

            start = time.perf_counter()
            result = self.registry.call(action.tool, action.args)
            trace.add(
                kind="tool_call",
                thought=action.thought,
                tool=action.tool,
                args=action.args,
                observation=result.output,
                error=result.error,
                duration_ms=round((time.perf_counter() - start) * 1000, 3),
            )

        trace.stop_reason = "max_steps"
        return trace


def _stable(args: object) -> str:
    return json.dumps(args, sort_keys=True, default=str)
