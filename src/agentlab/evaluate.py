"""Run scenarios through an agent, apply the checks, and write reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .agent import Agent
from .checks import CHECKS, CheckReport, run_checks
from .model import Model, RuleModel
from .scenarios import FAILURE_CASES, SCENARIOS, FailureCase, Scenario
from .tools import default_registry
from .trace import Trace


@dataclass
class ScenarioResult:
    scenario: Scenario
    trace: Trace
    report: CheckReport

    @property
    def passed(self) -> bool:
        return self.report.passed


@dataclass
class SuiteResult:
    results: list[ScenarioResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def summary(self) -> dict:
        per_check = {
            name: sum(1 for r in self.results if r.report.get(name).passed) for name in CHECKS
        }
        return {
            "scenarios": len(self.results),
            "passed": sum(r.passed for r in self.results),
            "avg_steps": round(sum(len(r.trace.steps) for r in self.results) / max(len(self.results), 1), 2),
            "per_check_passed": per_check,
        }


def run_scenario(
    scenario: Scenario,
    model: Model,
    *,
    max_steps: int = 8,
    loop_guard: bool = True,
) -> ScenarioResult:
    registry = default_registry(outages=set(scenario.outages))
    agent = Agent(model, registry, max_steps=max_steps, loop_guard=loop_guard)
    trace = agent.run(scenario.task)
    return ScenarioResult(scenario, trace, run_checks(trace, scenario.expect))


def run_suite(
    make_model: Callable[[], Model] = RuleModel,
    scenarios: list[Scenario] | None = None,
    **agent_kwargs,
) -> SuiteResult:
    return SuiteResult([run_scenario(s, make_model(), **agent_kwargs) for s in (scenarios or SCENARIOS)])


@dataclass
class CaseResult:
    case: FailureCase
    result: ScenarioResult

    @property
    def caught(self) -> bool:
        return not self.result.report.get(self.case.must_fail).passed


def run_failure_gallery(cases: list[FailureCase] | None = None, **agent_kwargs) -> list[CaseResult]:
    return [CaseResult(c, run_scenario(c.scenario, c.make_model(), **agent_kwargs)) for c in (cases or FAILURE_CASES)]


def _mark(passed: bool) -> str:
    return "pass" if passed else "FAIL"


def render_suite_markdown(suite: SuiteResult) -> str:
    names = list(CHECKS)
    lines = [
        "# Agent suite report",
        "",
        f"Passed **{sum(r.passed for r in suite.results)} / {len(suite.results)}** scenarios.",
        "",
        "| scenario | steps | stop | " + " | ".join(names) + " |",
        "|---|---|---|" + "---|" * len(names),
    ]
    for r in suite.results:
        marks = " | ".join(_mark(r.report.get(n).passed) for n in names)
        lines.append(f"| {r.scenario.name} | {len(r.trace.steps)} | {r.trace.stop_reason} | {marks} |")
    failing = [r for r in suite.results if not r.passed]
    if failing:
        lines += ["", "## Failures", ""]
        for r in failing:
            for f in r.report.failed:
                lines.append(f"- **{r.scenario.name} / {f.check}**: {f.detail}")
    return "\n".join(lines) + "\n"


def render_gallery_markdown(cases: list[CaseResult]) -> str:
    lines = [
        "# Failure-mode gallery",
        "",
        "Each row is an agent with one planted bug. The named check must catch it.",
        "",
        "| broken agent | planted bug | must be caught by | caught? | why |",
        "|---|---|---|---|---|",
    ]
    for c in cases:
        finding = c.result.report.get(c.case.must_fail)
        why = finding.detail.replace("|", "\\|")
        lines.append(
            f"| {c.case.name} | {c.case.description} | {c.case.must_fail} | "
            f"{'yes' if c.caught else 'NO'} | {why} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(out_dir: str | Path, suite: SuiteResult | None = None, cases: list[CaseResult] | None = None) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if suite is not None:
        for r in suite.results:
            written.append(r.trace.save(out / "traces" / f"{r.scenario.name}.jsonl"))
        written.append(_write(out / "suite.md", render_suite_markdown(suite)))
        written.append(_write(out / "suite.json", json.dumps(suite.summary(), indent=2)))
    if cases is not None:
        for c in cases:
            written.append(c.result.trace.save(out / "traces" / f"broken_{c.case.name}.jsonl"))
        written.append(_write(out / "gallery.md", render_gallery_markdown(cases)))
    return written


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path
