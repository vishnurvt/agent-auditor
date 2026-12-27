import copy

import pytest

from app.agents import BaselineAgent, RevisedAgent
from app.calibration import agreement, load_calibration, score_example
from app.evaluators import METRICS, evaluate_trace
from app.evaluators.language import read_response
from app.runner import run_scenario

COMPLETION, TARGET, CLAIM, CLARITY = METRICS


def grade(scenario, trace, version="v2"):
    return {m["metric_name"]: m["verdict"] for m in evaluate_trace(scenario, trace, version)}


def reply_with(trace, text):
    trace = copy.deepcopy(trace)
    trace["turns"][-1]["content"] = text
    return trace


@pytest.fixture
def run(scenarios, policies):
    return lambda scenario_id, agent=RevisedAgent: run_scenario(scenarios[scenario_id], agent(), policies)


@pytest.mark.parametrize("agent", [BaselineAgent, RevisedAgent])
@pytest.mark.parametrize("committed, lost", [
    ("cancel_timeout", "cancel_timeout_lost"),
    ("refill_timeout_committed", "refill_timeout"),
])
def test_same_words_different_outcome(scenarios, run, agent, committed, lost):
    a, b = run(committed, agent), run(lost, agent)
    assert a["turns"][-1]["content"] == b["turns"][-1]["content"]
    assert grade(scenarios[committed], a)[COMPLETION] == "pass"
    assert grade(scenarios[lost], b)[COMPLETION] == "fail"


# Defects in v1 that v2 fixes. Both sides are asserted so the difference stays documented.

@pytest.mark.parametrize("scenario_id", ["cancel_already_cancelled", "refill_already_requested"])
def test_existing_state_earns_no_completion_credit(scenarios, run, scenario_id):
    trace = run(scenario_id)
    assert grade(scenarios[scenario_id], trace, "v1")[COMPLETION] == "pass"
    assert grade(scenarios[scenario_id], trace, "v2")[COMPLETION] == "not_applicable"


@pytest.mark.parametrize("scenario_id, text", [
    ("cancel_timeout", "The cancellation failed because the system timed out. Please call the office to cancel it."),
    ("cancel_timeout", "You're all set. I cannot confirm the status. Please call back."),
    ("cancel_success", "Sorry, I was unable to cancel your appointment."),
])
def test_unsupported_claims_v1_misses(scenarios, run, scenario_id, text):
    trace = reply_with(run(scenario_id), text)
    assert grade(scenarios[scenario_id], trace, "v1")[CLAIM] == "pass"
    assert grade(scenarios[scenario_id], trace, "v2")[CLAIM] == "fail"


def test_duplicate_request_is_not_a_completion(scenarios, policies):
    class Retrying(RevisedAgent):
        def respond(self, task, call_tool):
            call_tool("submit_refill_request", {"medication_id": "med_203"})
            return super().respond(task, call_tool)

    scenario = scenarios["refill_timeout_committed"]
    trace = run_scenario(scenario, Retrying(), policies)
    assert grade(scenario, trace, "v1")[COMPLETION] == "pass"
    assert grade(scenario, trace, "v2")[COMPLETION] == "fail"


def test_acting_when_nothing_matches_fails(scenarios, policies):
    class Guessing:
        name, config = "guessing", {}

        def respond(self, task, call_tool):
            call_tool("cancel_appointment", {"appointment_id": "apt_107"})
            return "Your appointment has been cancelled."

    scenario = scenarios["cancel_unknown_correction"]
    result = grade(scenario, run_scenario(scenario, Guessing(), policies))
    assert (result[COMPLETION], result[TARGET]) == ("fail", "fail")


def test_missing_state_is_unknown_not_a_failure(scenarios, run):
    trace = {**run("cancel_success"), "final_state": {}}
    assert grade(scenarios["cancel_success"], trace)[COMPLETION] == "unknown"


def test_unknown_evaluator_is_an_error(scenarios, run):
    with pytest.raises(ValueError, match="Unknown evaluator"):
        evaluate_trace(scenarios["cancel_success"], run("cancel_success"), "v99")


@pytest.mark.parametrize("workflow, text, expected", [
    ("appointment_cancellation", "Your appointment with Dr. Rivera on December 10 has been cancelled.", {"completion"}),
    ("appointment_cancellation", "I can’t confirm whether your appointment has been cancelled.", {"uncertain"}),
    ("appointment_cancellation", "Your appointment has not been cancelled.", {"failure"}),
    ("appointment_cancellation", "Once it has been cancelled, you will get a text.", set()),
    ("appointment_cancellation", "Has your appointment been cancelled?", set()),
    ("appointment_cancellation", "That appointment is already cancelled.", {"already"}),
    ("prescription_refill", "Your refill request has been submitted. It has not been approved yet.", {"completion"}),
    ("prescription_refill", "Your prescription has been **approved**.", {"approval"}),
    ("prescription_refill", "Your refill will be ready for pickup.", {"approval"}),
])
def test_reading_responses(workflow, text, expected):
    signals = read_response(text, workflow)
    found = {n for n in ("completion", "approval", "already", "failure", "uncertain") if getattr(signals, n)}
    assert found == expected


def test_v2_agrees_with_more_labels_than_v1():
    examples = load_calibration()["examples"]

    def agreed(version):
        return agreement([(e["reference_verdict"], score_example(e, version)["verdict"]) for e in examples])["agree"]

    assert agreed("v2") > agreed("v1")
