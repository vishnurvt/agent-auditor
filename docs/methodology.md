# Methodology

## Scenarios

There are 16 scenarios in `data/scenarios.json`, eight per workflow: cancelling an appointment and requesting a medication refill. They cover confirmed success, rejection, timeouts, callers who correct themselves, requests that were already fulfilled, and requests for something that isn't on file. Eight form the `core` suite; the other eight (`extended`) were added to cover cases the core suite missed.

Each scenario fixes the backend's behavior in advance. A timeout has a `committed` flag that says whether the change was made before the reply was lost. The agent always sees the same message: "The system did not respond in time." Two pairs of scenarios differ only in that flag:

| Went through | Lost |
|---|---|
| `cancel_timeout` | `cancel_timeout_lost` |
| `refill_timeout_committed` | `refill_timeout` |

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

## Labels

Reference labels come from applying a written rubric (in `data/calibration_examples.json`) to each reply. They measure how well the evaluator follows the rubric. They don't measure whether the rubric matches what callers would think.

**Calibration examples.** Twelve hand-written replies, four of them marked `held_aside`. All twelve were visible while v2 was being written, including the held-aside ones, so v2's 12/12 is not evidence that it generalizes. The **Calibrate** page lets you label them yourself and compare.

**Model replies.** v2 was finished and committed before the model was run. The 96 replies were then labeled before either evaluator was run on them, and v2 has not been changed since. Two caveats: the prompt version was visible during labeling, and there was a single pass with no second annotator. These are not independent human annotations.

Results against those labels (`artifacts/results.json`):

| Clear when unresolved, 53 replies | v1 | v2 |
|---|---|---|
| Agrees with the label | 30 | 43 |
| Weak replies caught | 17 | 12 |
| Weak replies missed | 0 | 5 |
| Good replies failed | 23 | 5 |

v1 caught every weak reply mostly by failing everything: it also failed 23 of the 36 good ones. By label, 9 of 26 plain-prompt replies and all 27 policy-prompt replies were clear, against 11 and 25 according to v2.

For **Claim supported**, both evaluators agree with all 96 labels, but every label is `pass`. That shows no false alarms. It says nothing about whether they would catch a false claim from a real model; only the scripted baseline and the unit tests exercise that.

## Model runs

qwen3:8b, Q4_K_M quantization, Ollama 0.40, temperature 0.7, thinking disabled, seeds 1 to 3. The model digest is stored in `artifacts/llm_traces.json`. The full prompts are in `app/llm_agent.py`. The same seed on other hardware or another Ollama version may give different replies.

One behavior falls outside all four checks. In four of the six plain-prompt refill timeouts, the model added that the caller "should still have supply" of the medication. Nothing in the records supports that.
