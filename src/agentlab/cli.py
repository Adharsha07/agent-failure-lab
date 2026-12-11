"""Command line: ``agentlab suite``, ``agentlab gallery``, ``agentlab trace NAME``."""

from __future__ import annotations

import argparse
import sys

from .evaluate import (
    render_gallery_markdown,
    render_suite_markdown,
    run_failure_gallery,
    run_scenario,
    run_suite,
    write_outputs,
)
from .model import RuleModel
from .scenarios import FAILURE_CASES, SCENARIOS, failure_case_by_name, scenario_by_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentlab", description="Offline agent failure-mode lab")
    sub = parser.add_subparsers(dest="command", required=True)

    p_suite = sub.add_parser("suite", help="run the reference agent on every scenario")
    p_suite.add_argument("--out", default=None, help="folder for reports and JSONL traces")
    p_suite.add_argument("--no-loop-guard", action="store_true", help="turn off the loop guard")

    p_gal = sub.add_parser("gallery", help="run the broken agents and confirm each bug is caught")
    p_gal.add_argument("--out", default=None)

    p_trace = sub.add_parser("trace", help="print the step-by-step trace for one scenario or broken agent")
    p_trace.add_argument("name", help="a scenario name or a broken-agent name")

    sub.add_parser("list", help="list scenarios and broken agents")

    args = parser.parse_args(argv)

    if args.command == "suite":
        suite = run_suite(loop_guard=not args.no_loop_guard)
        print(render_suite_markdown(suite))
        if args.out:
            write_outputs(args.out, suite=suite)
        return 0 if suite.passed else 1

    if args.command == "gallery":
        cases = run_failure_gallery()
        print(render_gallery_markdown(cases))
        if args.out:
            write_outputs(args.out, cases=cases)
        return 0 if all(c.caught for c in cases) else 1

    if args.command == "trace":
        try:
            result = run_scenario(scenario_by_name(args.name), RuleModel())
        except KeyError:
            try:
                case = failure_case_by_name(args.name)
            except KeyError:
                print(f"unknown name {args.name!r}; try `agentlab list`", file=sys.stderr)
                return 2
            result = run_scenario(case.scenario, case.make_model())
        print(result.trace.render())
        print()
        for f in result.report.findings:
            mark = "pass" if f.passed else "FAIL"
            print(f"  [{mark}] {f.check}" + (f": {f.detail}" if f.detail and not f.passed else ""))
        return 0

    if args.command == "list":
        print("Scenarios:")
        for s in SCENARIOS:
            print(f"  {s.name:28} {s.task}")
        print("Broken agents:")
        for c in FAILURE_CASES:
            print(f"  {c.name:28} {c.description}")
        return 0

    return 2  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
