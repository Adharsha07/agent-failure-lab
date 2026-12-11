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
