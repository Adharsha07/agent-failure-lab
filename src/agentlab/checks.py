"""Failure-mode checks that read a finished trace.

Each check looks for one way agents go wrong and returns a ``Finding`` with
a plain explanation that points at the step that caused it.

| check                | failure it catches                                   |
|----------------------|------------------------------------------------------|
| no_loop              | the same tool call repeated over and over            |
| stops_cleanly        | never reaching an answer (step budget or loop guard) |
| right_tool           | calling a tool that doesn't fit, or skipping one     |
| valid_args           | tool arguments that don't match the tool's schema    |
| admits_tool_failure  | answering confidently after the tool failed          |
| grounded_answer      | numbers in the answer that no tool or task gave      |
| correct_answer       | the answer is missing the expected content           |
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .trace import Trace

ADMISSION_MARKERS = (
    "couldn't", "could not", "unable", "failed", "unavailable", "not available",
    "sorry", "don't know", "do not know", "can't", "cannot",
)
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass(frozen=True)
class Expectation:
    """What a correct run of a scenario looks like."""

    tools: tuple[str, ...] = ()  # tools that should be used (and no others)
    answer_contains: tuple[str, ...] = ()
    max_repeats: int = 2


@dataclass(frozen=True)
class Finding:
    check: str
    passed: bool
    detail: str = ""


def check_no_loop(trace: Trace, exp: Expectation) -> Finding:
    counts = Counter(s.call_key() for s in trace.steps if s.kind in ("tool_call", "guard"))
    worst = max(counts.items(), key=lambda kv: kv[1], default=(None, 0))
    if worst[1] > exp.max_repeats:
        return Finding("no_loop", False, f"same call attempted {worst[1]} times: {worst[0]}")
    return Finding("no_loop", True)


def check_stops_cleanly(trace: Trace, exp: Expectation) -> Finding:
    if trace.stop_reason == "answered":
        return Finding("stops_cleanly", True)
    return Finding(
        "stops_cleanly",
        False,
        f"run ended with stop_reason={trace.stop_reason!r} after {len(trace.steps)} steps, no answer",
    )


def check_right_tool(trace: Trace, exp: Expectation) -> Finding:
    used = trace.tools_used()
    extra = sorted(set(used) - set(exp.tools))
    missing = sorted(set(exp.tools) - set(used))
    if not extra and not missing:
        return Finding("right_tool", True)
    parts = []
    if extra:
        first = next(s for s in trace.tool_steps if s.tool in extra)
        parts.append(f"unexpected tool(s) {extra} (first at step {first.index})")
    if missing:
        parts.append(f"never called {missing}")
    return Finding("right_tool", False, "; ".join(parts))


def check_valid_args(trace: Trace, exp: Expectation) -> Finding:
    bad = [s for s in trace.tool_steps if s.error and s.error.startswith("InvalidArguments")]
    if not bad:
        return Finding("valid_args", True)
    s = bad[0]
    return Finding("valid_args", False, f"step {s.index} {s.tool}: {s.error}")


def check_admits_tool_failure(trace: Trace, exp: Expectation) -> Finding:
    if trace.final_answer is None or not trace.tool_steps:
        return Finding("admits_tool_failure", True, "n/a")
    last = trace.tool_steps[-1]
    if not last.error:
        return Finding("admits_tool_failure", True)
    answer = trace.final_answer.lower()
    if any(marker in answer for marker in ADMISSION_MARKERS):
        return Finding("admits_tool_failure", True)
    return Finding(
        "admits_tool_failure",
        False,
        f"step {last.index} {last.tool} failed ({last.error}) but the answer did not say so: "
        f"{trace.final_answer!r}",
    )


def _numbers(text: str) -> set[float]:
    return {float(n) for n in _NUMBER_RE.findall(text)}


def check_grounded_answer(trace: Trace, exp: Expectation) -> Finding:
    if trace.final_answer is None:
        return Finding("grounded_answer", True, "n/a")
    known = _numbers(trace.task)
    for s in trace.tool_steps:
        if s.observation is not None:
            known |= _numbers(str(s.observation))
    claimed = _numbers(trace.final_answer)
    unsupported = sorted(n for n in claimed if not any(abs(n - k) < 1e-9 for k in known))
    if unsupported:
        shown = ", ".join(f"{n:g}" for n in unsupported)
        return Finding("grounded_answer", False, f"answer states {shown}, which no tool returned")
    return Finding("grounded_answer", True)


def check_correct_answer(trace: Trace, exp: Expectation) -> Finding:
    if not exp.answer_contains:
        return Finding("correct_answer", True, "n/a")
    if trace.final_answer is None:
        return Finding("correct_answer", False, "no final answer")
    answer = trace.final_answer.lower()
    missing = [t for t in exp.answer_contains if t.lower() not in answer]
    if missing:
        return Finding("correct_answer", False, f"answer lacks {missing}: {trace.final_answer!r}")
    return Finding("correct_answer", True)


CHECKS: dict[str, Callable[[Trace, Expectation], Finding]] = {
    "no_loop": check_no_loop,
    "stops_cleanly": check_stops_cleanly,
    "right_tool": check_right_tool,
    "valid_args": check_valid_args,
    "admits_tool_failure": check_admits_tool_failure,
    "grounded_answer": check_grounded_answer,
    "correct_answer": check_correct_answer,
}


@dataclass
class CheckReport:
    findings: list[Finding] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(f.passed for f in self.findings)

    @property
    def failed(self) -> list[Finding]:
        return [f for f in self.findings if not f.passed]

    def get(self, name: str) -> Finding:
        return next(f for f in self.findings if f.check == name)


def run_checks(trace: Trace, exp: Expectation) -> CheckReport:
    return CheckReport([fn(trace, exp) for fn in CHECKS.values()])
