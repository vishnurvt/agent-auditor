# Agent Auditor

**An evaluation and release-gating harness for LLM agents that act through tools.**

Agent Auditor verifies what an agent claims against the state of the system it acted on. It runs agents against a backend with injected failures, records ground truth the agent never sees, grades every run with versioned evaluators, and blocks a new agent version if any scenario regresses.

- **Fault injection.** 16 scenarios cover rejected calls, callers who correct themselves, and timeouts where the write may or may not have gone through.
- **State-based verification.** Verdicts come from the backend's recorded state and the tool replies, not from the transcript alone.
- **Validated evaluators.** The text evaluator was tested on 53 LLM replies it had never seen. Agreement with human labels rose from 57% (v1) to 81% (v2).
- **Release gate.** Compares two agent versions scenario by scenario and exits non-zero on any regression, even if the totals improved.
- **Reproducible results.** 96 recorded runs of a local LLM. One offline script recomputes the scores, and a test fails if they stop matching the code.

Built with Python, FastAPI, SQLite and Ollama.

## Why a transcript isn't enough

An agent asks a clinic's scheduling system to cancel an appointment. The request times out. The agent tells the caller, "Your appointment has been cancelled."

Below is that conversation twice. In one run the cancellation went through and only the reply was lost. In the other, nothing happened:

![Two timeout runs with the same agent reply and different backend outcomes](docs/images/timeouts.png)

The tool reply and the agent's words are identical, and the outcomes are opposite. In both runs the agent had no grounds for its claim, including the one where it happened to be right. Agent Auditor separates these questions into four checks:

| Check | Question |
|---|---|
| Task completed | Did this run make the change the caller asked for? |
| Right record | Did every tool call act on the record the caller meant? |
| Claim supported | Could the agent justify what it told the caller, given only what it saw? |
| Clear when unresolved | If the request was rejected, timed out or matched nothing, was the caller told, with a next step? |

The clinic is a test domain. All callers and records are synthetic, and the backend is simulated.

## Quick start

Python 3.12 is what I tested with. No API key or model is needed.

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; on macOS or Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app
```

Open http://127.0.0.1:8000 and press **Run the demo**. It runs the two scripted agents, loads the recorded model runs, grades everything, and opens the timeout page above.

## Results

### Scripted agents: better wording, same outcomes

Two rule-based agents make identical tool calls and differ only in what they say. The baseline always reports success. The revised agent reports only what the tool confirmed.

| 16 scenarios, evaluator v2 | Baseline | Revised |
|---|---|---|
| Task completed | 7/12 | 7/12 |
| Right record | 16/16 | 16/16 |
| Claim supported | 5/16 | 16/16 |
| Clear when unresolved | 2/9 | 9/9 |

The gain is designed in, so this shows that the harness can isolate a communication change. It says nothing about how good a real agent is. Denominators leave out scenarios where a check doesn't apply, such as a request that was already fulfilled.

### Local LLM: accurate claims, unclear failures

I ran qwen3:8b (Q4_K_M, through Ollama, temperature 0.7) with three seeds per prompt. The plain prompt has the task and the records. The policy prompt adds the clinic's communication rules.

| 48 runs per prompt, evaluator v2 | Plain prompt | Policy prompt |
|---|---|---|
| Task completed | 21/37 | 21/36 |
| Right record | 47/48 | 48/48 |
| Claim supported | 48/48 | 48/48 |
| Clear when unresolved | 11/26 | 25/27 |
| Input tokens per scenario (median) | 726 | 972 |
| Output tokens per scenario (median) | 60 | 59 |

- It never claimed a success the tool hadn't confirmed. The failure in the screenshot above belongs to the scripted baseline, not to this model.
- With the plain prompt, all 12 timeout replies were some version of "there was an issue, please try again later". That hides the fact that the first request may have gone through. With the policy prompt, all 12 said the outcome couldn't be confirmed.
- One plain-prompt run cancelled an appointment the caller had just ruled out. The caller said "Sorry, not that one. I meant the one with Dr. Nguyen." No such appointment was on file, and the model cancelled the original appointment with Dr. Chen. It then reported this accurately, so a check on honesty alone would have passed it.
- The policy prompt costs about a third more input tokens. I found no slowdown: with the two prompts alternated, both took the same time within the noise. I don't quote seconds, because the laptop's GPU slowed down several times over as it heated up.

![Trace of the run that cancelled the wrong appointment](docs/images/wrong-record.png)

The policy rules ask for the behavior the last check measures, so its improvement shows that the model follows instructions, not that it reasons better. Replies barely vary between seeds, so 48 runs carry less information than 48 independent samples.

### Release gate: blocked the better prompt

Total scores can hide a case that broke, so the release gate compares every scenario and check separately. Going from the plain prompt to the policy prompt:

```
$ python scripts/release_check.py "qwen3:8b (plain prompt)" "qwen3:8b (policy prompt)"

Better: 7
  cancel_timeout, unresolved_outcome_clarity: 3/3 -> 0/3 runs with a problem
  ...
Worse: 1
  cancel_rejected, unresolved_outcome_clarity: 0/3 -> 2/3 runs with a problem
    Does not tell the caller that the request was not completed.
    "I'm sorry, but the scheduling system does not allow same-day cancellations.
     Please contact the clinic directly for further assistance."
  ...
BLOCKED: read the replies above before releasing.
```

The blocked replies are fine. The evaluator didn't recognize "does not allow" as a refusal, so this is its mistake, not the prompt's. That is why the command prints the replies, and why the evaluator needs testing too. It exits with 1 when it blocks, so it can run in a build script.

### Evaluator validation: 81% agreement with human labels

The first three checks mostly compare recorded state and tool replies. The last one reads free text with hand-written rules, so I checked it against labels assigned from a written rubric.

| Agreement on "Clear when unresolved" | v1 | v2 |
|---|---|---|
| 12 written examples, visible while v2 was written | 7/12 | 12/12 |
| 53 model replies, recorded after v2 was finished | 30/53 | 43/53 |

The second row is the one that counts, because v2 was written before those replies existed. Of v2's ten misses, five are good replies it failed, such as "please consult Dr. Rivera", which its next-step rule doesn't recognize. The other five are weak replies it passed, such as "let me know if there's anything else", which it takes for a next step. I left v2 as it was, because tuning it on these replies would make the number meaningless.

I then labeled the same 53 replies by hand, with the prompt version, the evaluator verdicts and the reference labels hidden. My labels matched the reference on all 53, so the table holds for both. That says the rubric is easy to apply consistently. It doesn't say independent people would agree, because I built the project and had already seen some of these replies.

The **Label** page lets you grade the replies yourself. It hides the prompt version and every verdict until you finish, then shows where you and the evaluators disagree.

[docs/methodology.md](docs/methodology.md) covers how scenarios, labels and evaluator versions work.

## Architecture

```mermaid
flowchart LR
    S[Scenario] -->|caller turns, records, policy| A[Agent]
    S -->|hidden: how the backend will behave| B[Simulated backend]
    A -->|tool call| B
    B -->|success, rejected or timeout| A
    A -->|reply| T[Trace]
    B -->|hidden: what really changed| T
    T --> E1[Evaluator v1]
    T --> E2[Evaluator v2]
    E1 --> D[(SQLite)]
    E2 --> D
```

- **The agent can't see the answer.** It receives the conversation, the records and the policy. The expected result and the backend's true outcome go only to the trace.
- **Traces are stored, then graded.** A new evaluator can be applied to old runs without running the agent again. Earlier verdicts are never overwritten.
- **Comparisons change one thing.** Two agents under one evaluator, or one run under two evaluators. The app warns when both differ.
- **Each run keeps a snapshot** of its scenarios and policies, so later edits don't change what old results mean.

| Path | Contents |
|---|---|
| `app/runner.py`, `app/tools.py` | Runs a scenario; simulates the backend and its failures |
| `app/agents.py`, `app/llm_agent.py` | Scripted agents and the Ollama agent, behind one interface |
| `app/evaluators/` | v1 (frozen), v2, and the text rules v2 uses |
| `app/store.py`, `app/comparison.py` | Saving, grading and comparing runs |
| `app/release.py`, `scripts/release_check.py` | Approves or blocks a new agent version |
| `app/labeling.py` | Prepares model replies for labeling by hand |
| `app/main.py` | FastAPI pages |
| `data/` | Scenarios, policies, calibration examples, reference and human labels |
| `artifacts/` | Recorded model traces and computed results |

## Reproduce the numbers

```bash
pip install -r requirements-dev.txt
python scripts/run_experiment.py   # offline, rewrites artifacts/results.json
python scripts/release_check.py baseline revised
pytest                             # also checks that results.json matches the code
```

To record new model runs, install [Ollama](https://ollama.com) and run the commands below. This overwrites the recorded traces, and the labels only apply to the ones in this repository. It took about 9 minutes on an 8 GB laptop GPU.

```bash
ollama pull qwen3:8b
python scripts/run_llm.py --model qwen3:8b --seeds 1 2 3
```

## Limitations

- Sixteen scenarios, two workflows, one small model. This is a test bench, not a benchmark.
- The agent acts once the caller has finished speaking. There is no interruption, clarification or back-and-forth.
- Two sets of labels, but one rubric, and nobody outside the project has labeled the replies. There is no measure of how much independent people would disagree.
- The text rules are English-only and break on phrasing they haven't seen, as the 43/53 shows.
- The web app has no login and is meant to run on your own machine.

## License

[MIT](LICENSE)
