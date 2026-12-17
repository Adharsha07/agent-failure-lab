# agent-failure-lab

A small tool-using AI agent, plus a test suite that catches the ways agents
usually go wrong: looping, never stopping, picking the wrong tool, passing bad
arguments, making up an answer after a tool failed, and stating details no
tool gave it.

Everything runs offline. The "LLM" is a deterministic stand-in, so there are
no API keys, no cost, and every run gives the same trace. Standard library
only; Python 3.10+.

```
$ agentlab gallery
| broken agent               | must be caught by   | caught? | why                                                       |
|----------------------------|---------------------|---------|-----------------------------------------------------------|
| looping_agent              | no_loop             | yes     | same call attempted 3 times: get_weather:{"city": "Paris"} |
| never_stops                | stops_cleanly       | yes     | run ended with stop_reason='max_steps' after 8 steps       |
| wrong_tool                 | right_tool          | yes     | unexpected tool(s) ['search_docs'] (first at step 1)       |
| bad_arguments              | valid_args          | yes     | step 1 convert_units: 'value' must be number, got str ...  |
| hallucinates_after_failure | admits_tool_failure | yes     | step 1 get_weather failed but the answer did not say so    |
| ungrounded_detail          | grounded_answer     | yes     | answer states 49.99, which no tool returned                |
```

## Why this exists

An agent is an LLM in a loop: it picks a tool, reads the result, and decides
what to do next until it answers. Most agent bugs are not "the model is
dumb". They are loop bugs: the agent repeats itself, never commits to an
answer, calls a tool with the wrong shape of input, or papers over a failed
tool with a confident guess. You can't catch those by checking the final
answer alone. You have to look at **every step**.

This repo shows the three pieces that make that possible:

1. **A trace** of every step (thought, tool, arguments, result or error,
   timing), saved as JSONL so it can be replayed and diffed.
2. **Guardrails** in the loop itself: argument validation before a tool runs,
   a step budget, and a loop guard that blocks the same call a third time.
3. **Checks** that read a finished trace and flag each failure mode with a
   plain explanation pointing at the step that caused it.

The checks are themselves tested: a gallery of deliberately broken agents,
each with one planted bug, must be caught by the matching check. If a check
gets weaker, CI goes red.

## Architecture and flow

### Architecture diagram

This shows the parts of the lab and how a scenario moves from the command line through the agent loop to the checks and reports.

```mermaid
flowchart TB
    subgraph Interface["Command line, cli.py"]
        direction LR
        SUITE["agentlab suite"]
        GALLERY["agentlab gallery"]
        TRACECMD["agentlab trace NAME"]
    end

    subgraph Cases["Test cases, scenarios.py"]
        direction LR
        SCEN["SCENARIOS<br/>9 tasks with expectations"]
        FAIL["FAILURE_CASES<br/>6 broken agents"]
    end

    subgraph Models["Models, model.py"]
        direction LR
        RULE["RuleModel<br/>reference agent"]
        SCRIPT["ScriptedModel<br/>one planted bug each"]
        LLM["Your own model<br/>next_action method"]
    end

    RUNNER["run_scenario, run_suite,<br/>run_failure_gallery<br/>evaluate.py"]

    subgraph Loop["Agent loop, agent.py"]
        AGENT["Agent.run<br/>step budget max_steps 8<br/>loop guard max_repeats 2"]
    end

    subgraph Tools["Tools, tools.py"]
        REG["ToolRegistry<br/>validate, then call"]
        DEMO["5 demo tools<br/>calculator, get_weather, convert_units,<br/>lookup_order, search_docs"]
        OUTAGE["Outage injection<br/>ToolUnavailable error"]
    end

    TRACE["Trace and Step<br/>trace.py"]

    subgraph Checks["Checks, checks.py"]
        RUNCHECKS["run_checks<br/>7 checks, one Finding each"]
        REPORT["CheckReport<br/>pass or fail with reason"]
    end

    subgraph Outputs["Outputs"]
        direction LR
        FILES[("suite.md, suite.json,<br/>gallery.md, traces/*.jsonl")]
        EXIT["Exit code 0 or 1"]
    end

    CI["GitHub Actions ci.yml<br/>pytest, suite, gallery"]

    SUITE --> SCEN
    GALLERY --> FAIL
    TRACECMD -.-> SCEN
    TRACECMD -.-> FAIL
    SCEN --> RUNNER
    FAIL --> RUNNER
    RULE -- "for scenarios" --> RUNNER
    SCRIPT -- "for broken agents" --> RUNNER
    LLM -.-> AGENT
    RUNNER -- "fresh registry per scenario" --> REG
    RUNNER --> AGENT
    AGENT -- "tool call" --> REG
    REG --> DEMO
    OUTAGE -.-> REG
    AGENT -- "every step" --> TRACE
    TRACE --> RUNCHECKS
    RUNCHECKS --> REPORT
    REPORT --> FILES
    REPORT --> EXIT
    CI -.-> SUITE
    CI -.-> GALLERY
```

`agentlab suite` runs the 9 normal scenarios with the honest `RuleModel`, and `agentlab gallery` runs the 6 broken agents, each a `ScriptedModel` with one planted bug. For each one, `run_scenario` builds a fresh `ToolRegistry`, switching a tool off when the scenario asks for an outage, and hands it to `Agent.run`. Every tool call goes through the registry's schema check before the tool runs, and every step is written to the `Trace`. When the run ends, `run_checks` reads the whole trace and the results become the Markdown and JSON reports, the JSONL traces and the exit code.

### Step-by-step flow

This is what happens for one scenario, from the first model call to the exit code.

```mermaid
flowchart TD
    START(["Start: agentlab suite or gallery"]) --> SETUP["run_scenario builds the tool registry<br/>with any outages switched on"]
    SETUP --> ASK["Model picks the next action<br/>from the task and history"]
    ASK --> FINAL{"Final answer?"}
    FINAL -- "yes" --> ANSWERED["Record the answer<br/>stop reason answered"]
    FINAL -- "no, tool call" --> REPEAT{"Same tool and arguments<br/>already made 2 times?"}
    REPEAT -- "yes" --> BLOCKED["Record a guard step<br/>stop reason loop_detected"]
    REPEAT -- "no" --> VALID{"Arguments pass<br/>the tool schema?"}
    VALID -- "no" --> BADARGS["Record InvalidArguments error<br/>tool never runs"]
    VALID -- "yes" --> CALL["Run the tool and record<br/>its result or its error"]
    BADARGS --> BUDGET{"Steps left out of 8?"}
    CALL --> BUDGET
    BUDGET -- "yes" --> ASK
    BUDGET -- "no" --> MAXED["Stop reason max_steps"]
    ANSWERED --> CHECKS["run_checks applies the 7 checks"]
    BLOCKED --> CHECKS
    MAXED --> CHECKS
    CHECKS --> MORE{"More scenarios?"}
    MORE -- "yes" --> SETUP
    MORE -- "no" --> GOAL{"suite: every check passed?<br/>gallery: every planted bug caught?"}
    GOAL -- "yes" --> PASS(["Exit 0"])
    GOAL -- "no" --> FAILED(["Exit 1: CI goes red"])
```

Each step has three guards in order: a final answer ends the run, a third identical tool call is blocked by the loop guard, and arguments that fail the schema are recorded as an error without running the tool. A failed tool, including one switched off by an outage, never crashes the loop; its error is recorded and the model gets another turn. The run also stops after 8 steps. At the end, `suite` passes only if the reference agent passes every check, and `gallery` passes only if each broken agent fails the check it was built to trip.

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                     # 48 tests
agentlab suite                # reference agent on 9 scenarios, all checks
agentlab gallery              # 6 broken agents, each bug must be caught
agentlab trace weather_two_step
agentlab trace hallucinates_after_failure
agentlab suite --out reports  # writes suite.md, suite.json and traces/*.jsonl
```

A trace looks like this:

```
Task: What's the weather in Paris?
Agent: hallucinator
  1. CALL get_weather({"city": "Paris"})
       ERROR ToolUnavailable: service is down
  2. ANSWER It's 18°C and sunny in Paris.
Stop reason: answered

  [FAIL] admits_tool_failure: step 1 get_weather failed (ToolUnavailable: service is down)
         but the answer did not say so: "It's 18°C and sunny in Paris."
  [FAIL] grounded_answer: answer states 18, which no tool returned
```

## The checks

| check | catches | how |
|---|---|---|
| `no_loop` | the same call over and over | counts identical `tool + args` attempts, including ones the guard blocked |
| `stops_cleanly` | no answer | the run must end with `stop_reason == "answered"` |
| `right_tool` | wrong or missing tool | tools used must equal the tools the scenario expects |
| `valid_args` | bad arguments | any step rejected by schema validation |
| `admits_tool_failure` | hallucinating after a failure | if the last tool call failed, the answer must say so |
| `grounded_answer` | made-up details | every number in the answer must appear in the task or a tool result |
| `correct_answer` | wrong content | the answer must contain the expected text |

## Layout

```
src/agentlab/
  tools.py      tools, argument schemas, safe calculator, outage injection
  model.py      RuleModel (reference agent) and ScriptedModel (for broken agents)
  agent.py      the loop: step budget, loop guard, validation, tracing
  trace.py      Step / Trace, JSONL save + load, readable render
  checks.py     the seven failure-mode checks
  scenarios.py  9 scenarios for the reference agent, 6 broken-agent cases
  evaluate.py   run suites, build Markdown / JSON reports
  cli.py        `agentlab suite | gallery | trace | list`
tests/          48 pytest tests
```

## Plugging in a real LLM

`Agent` only needs an object with `next_action(task, history)` that returns a
`ToolCall` or a `FinalAnswer`. Wrap any chat model (LangChain, the OpenAI or
Anthropic SDKs, a local model) in that method and the same scenarios, traces
and checks apply unchanged. The deterministic models stay useful as a
baseline and for testing the checks.

## Design notes

- **Fault injection over mocks.** `default_registry(outages={"get_weather"})`
  makes a tool fail as if its service were down, so "what does the agent do
  when a tool breaks?" is an ordinary test case.
- **Validation before execution.** Bad arguments are rejected with every
  problem listed, and the tool never runs. The model sees the error and can
  correct itself, which the `bad_arguments` case shows.
- **Deterministic by design.** Same input, same trace (timing aside), so a
  failing test is reproducible and a trace diff shows exactly what changed.

## License

MIT
