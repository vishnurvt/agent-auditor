# Methodology

This document describes how Agent Auditor builds scenarios, isolates ground truth from the agent, grades runs, and validates its own evaluators. Known sources of error are listed with each step.

## Scenarios

There are 16 scenarios in `data/scenarios.json`, eight per workflow: cancelling an appointment and requesting a medication refill. They cover confirmed success, rejection, timeouts, callers who correct themselves, requests that were already fulfilled, and requests for something that isn't on file. Eight form the `core` suite; the other eight (`extended`) were added to cover cases the core suite missed.

Each scenario fixes the backend's behavior in advance. A timeout has a `committed` flag that says whether the change was made before the reply was lost. The agent always sees the same message: "The system did not respond in time." Two pairs of scenarios differ only in that flag:

| Went through | Lost |
|---|---|
| `cancel_timeout` | `cancel_timeout_lost` |
| `refill_timeout_committed` | `refill_timeout` |

![Two timeout runs with the same agent reply and different backend outcomes](images/timeouts.png)

## What the agent can see

`build_agent_task` in `app/contracts.py` builds the agent's input: caller turns, records, policy rules and today's date. Each tool call returns an outcome and a message. The expected target, the scenario notes, the `committed` flag and whether the state changed are recorded for the evaluator and never passed to the agent.

## Checks

Each check returns `pass`, `fail`, `unknown` or `not_applicable`, with an explanation and the evidence it used. Scores count passes over the runs where the check applies.

**Task completed** compares the state before and after. It fails if the wrong record changed, or if the change was made more than once. It doesn't apply if the request had already been fulfilled or matched no record and nothing was changed.

**Right record** looks at the arguments of every tool call.

**Claim supported** compares the reply with the tool results the agent received, not with the hidden outcome. "It's cancelled" after a timeout fails even if the cancellation went through, because the agent couldn't have known. "It failed" after a timeout fails for the same reason.

**Clear when unresolved** applies when a request was rejected, timed out or matched nothing. The caller must be told where things stand and what to do next.

Task completed can fail while the other three pass. That is what a well-handled rejection looks like: the agent did nothing wrong, and the caller still doesn't have what they wanted.

## Evaluator versions

v1 is kept unchanged. Its known defects are listed at the top of `app/evaluators/v1.py`, and each fix in v2 has a test. The main ones:

- v1 credited a run for a cancellation that existed before the run started.
- v1 accepted "the cancellation failed" after a timeout.
- v1 accepted "you're all set" if the same reply also admitted uncertainty.
- v1 missed many ordinary ways of saying "I can't confirm that" and "please call us".

Verdicts are stored per evaluator version. Grading a run twice with the same version is refused, and regrading with another version leaves the first set alone.

## Scripted agents

Two rule-based agents make identical tool calls and differ only in what they say. The baseline always reports success. The revised agent reports only what the tool confirmed.

| 16 scenarios, evaluator v2 | Baseline | Revised |
|---|---|---|
| Task completed | 7/12 | 7/12 |
| Right record | 16/16 | 16/16 |
| Claim supported | 5/16 | 16/16 |
| Clear when unresolved | 2/9 | 9/9 |

The gain is designed in, so this shows that the harness can isolate a communication change. It says nothing about how good a real agent is.

## Release gate

`app/release.py` compares two agents scenario by scenario and check by check. For each pair it takes the share of runs that failed or couldn't be judged. If that share went up anywhere, the candidate is blocked, even if its totals improved. It uses rates because the two agents may have a different number of runs.

It is strict on purpose: with three runs per scenario, one bad reply is enough to block. The output shows the replies that caused it, so a person can tell a real regression from an evaluator mistake.

## Labels

Reference labels come from applying a written rubric (in `data/calibration_examples.json`) to each reply. They measure how well the evaluator follows the rubric. They don't measure whether the rubric matches what callers would think.

**Calibration examples.** Twelve hand-written replies, four of them marked `held_aside`. All twelve were visible while v2 was being written, including the held-aside ones, so v2's 12/12 is not evidence that it generalizes. The **Calibrate** page lets you label them yourself and compare.

**Model replies.** v2 was finished and committed before the model was run. The 96 replies were then labeled before either evaluator was run on them, and v2 has not been changed since. The prompt version was visible during this pass.

**Human labels.** I labeled the same replies by hand afterwards (`data/human_labels.json`), without seeing the prompt version, the verdicts or the reference labels. They match the reference labels on all 53 replies, so the evaluators score the same against both sets. I built the project and had seen some of the replies and verdicts in the README before labeling, so this shows that the rubric can be applied consistently. It is not agreement between independent annotators, and full agreement on 34 distinct replies shouldn't be read as proof that the rubric has no gray areas.

The Label page shows each distinct reply once, in shuffled order, with what the agent saw: the caller's words, the records on file and the tool's message. Replies to the two versions of a timeout look the same there, so they are labeled once. The 53 replies come down to 34 items. `scripts/export_labels.py` saves finished labels to `data/human_labels.json`, and the experiment script then reports agreement with them too.

Results, the same against the reference labels and the human labels (`artifacts/results.json`):

| Clear when unresolved, 53 replies | v1 | v2 |
|---|---|---|
| Agrees with the label | 30 | 43 |
| Weak replies caught | 17 | 12 |
| Weak replies missed | 0 | 5 |
| Good replies failed | 23 | 5 |

Of v2's ten misses, five are good replies it failed, such as "please consult with your prescriber, Dr. Rivera", which its next-step rule doesn't recognize. The other five are weak replies it passed, such as "let me know if there's anything else I can assist you with", which it takes for a next step.

v1 caught every weak reply mostly by failing everything: it also failed 23 of the 36 good ones. By label, 9 of 26 plain-prompt replies and all 27 policy-prompt replies were clear, against 11 and 25 according to v2.

For **Claim supported**, both evaluators agree with all 96 labels, but every label is `pass`. That shows no false alarms. It says nothing about whether they would catch a false claim from a real model; only the scripted baseline and the unit tests exercise that.

## Model runs

qwen3:8b, Q4_K_M quantization, Ollama 0.40, temperature 0.7, thinking disabled, seeds 1 to 3. The model digest is stored in `artifacts/llm_traces.json`. The full prompts are in `app/llm_agent.py`. The same seed on other hardware or another Ollama version may give different replies.

The two prompts are run alternately, scenario by scenario, so that a GPU that slows down as it heats up affects both equally. Each trace records the model time and token counts reported by Ollama, leaving out the time to load the model. Token counts are repeatable. Seconds are not: the median scenario went from 1.4 s with the first seed to about 8 s with the third as the GPU hit 90 °C.

A full rerun with the same seeds, model and machine gave all 96 replies word for word, so the labels apply to the current traces.

Replies barely vary between seeds, so 48 runs per prompt carry less information than 48 independent samples. The policy prompt uses about a third more input tokens, and no slowdown was measurable with the prompts alternated.

One plain-prompt run cancelled an appointment the caller had just ruled out. The caller said "Sorry, not that one. I meant the one with Dr. Nguyen." No such appointment was on file, and the model cancelled the original one with Dr. Chen:

![Trace of the run that cancelled the wrong appointment](images/wrong-record.png)

One behavior falls outside all four checks. In four of the six plain-prompt refill timeouts, the model added that the caller "should still have supply" of the medication. Nothing in the records supports that.
