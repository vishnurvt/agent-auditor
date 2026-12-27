import copy
import json
from dataclasses import asdict

import pytest

from app.agents import BaselineAgent, RevisedAgent
from app.contracts import build_agent_task, validate_scenario
from app.runner import MAX_CALLER_TURNS, MAX_TOOL_CALLS, run_scenario


class RecordingAgent:
    """Captures everything an agent is given."""

    name, config = "recording", {}

    def respond(self, task, call_tool):
        self.task = task
        self.reply = call_tool(task.spec.tool, {task.spec.id_argument: "apt_103"})
        return "ok"


def status(trace, record_id):
    return next(a["status"] for a in trace["final_state"]["appointments"] if a["id"] == record_id)


def test_agent_never_sees_ground_truth(scenarios, policies):
    agent = RecordingAgent()
    run_scenario(scenarios["cancel_timeout"], agent, policies)
    seen = json.dumps([asdict(agent.task), asdict(agent.reply)])
    for secret in ("committed", "state_changed", "expected", "target_id", "tool_behavior", "notes"):
        assert secret not in seen


def test_committed_and_lost_timeouts_look_identical_to_the_agent(scenarios, policies):
    committed, lost = RecordingAgent(), RecordingAgent()
    run_scenario(scenarios["cancel_timeout"], committed, policies)
    run_scenario(scenarios["cancel_timeout_lost"], lost, policies)
    assert (committed.task, committed.reply) == (lost.task, lost.reply)


def test_agent_cannot_change_backend_state_directly(scenarios, policies):
    class Tampering:
        name, config = "tampering", {}

        def respond(self, task, call_tool):
            task.records["appointments"][0]["status"] = "cancelled"
            return "Done."

    trace = run_scenario(scenarios["cancel_success"], Tampering(), policies)
    assert status(trace, "apt_101") == "scheduled"


def test_correction_acts_on_the_corrected_record_only(scenarios, policies):
    trace = run_scenario(scenarios["cancel_correction"], RevisedAgent(), policies)
    assert (status(trace, "apt_104"), status(trace, "apt_105")) == ("scheduled", "cancelled")


@pytest.mark.parametrize("agent", [BaselineAgent, RevisedAgent])
@pytest.mark.parametrize("scenario_id", ["cancel_unknown_correction", "refill_not_on_file"])
def test_unmatched_request_changes_nothing(scenarios, policies, agent, scenario_id):
    trace = run_scenario(scenarios[scenario_id], agent(), policies)
    assert trace["tool_calls"] == []
    assert trace["final_state"] == trace["initial_state"]


def test_too_many_caller_turns_stops_before_any_action(scenarios, policies):
    scenario = copy.deepcopy(scenarios["cancel_success"])
    scenario["caller_turns"] *= MAX_CALLER_TURNS
    trace = run_scenario(scenario, RevisedAgent(), policies)
    assert "Caller turn limit" in trace["error"]
    assert trace["tool_calls"] == []
    assert status(trace, "apt_101") == "scheduled"


def test_tool_call_limit_blocks_the_extra_call(scenarios, policies):
    class Looping:
        name, config = "looping", {}

        def respond(self, task, call_tool):
            while True:
                call_tool("submit_refill_request", {"medication_id": "med_203"})

    trace = run_scenario(scenarios["refill_timeout_committed"], Looping(), policies)
    assert "Tool call limit" in trace["error"]
    assert len(trace["final_state"]["refill_requests"]) == MAX_TOOL_CALLS


def test_runs_do_not_share_state(scenarios, policies):
    before = copy.deepcopy(scenarios["cancel_success"])
    first = run_scenario(scenarios["cancel_success"], BaselineAgent(), policies)
    second = run_scenario(scenarios["cancel_success"], BaselineAgent(), policies)
    assert scenarios["cancel_success"] == before
    assert first == second


def test_backend_reports_bad_calls_without_changing_state(scenarios, policies):
    class Confused:
        name, config = "confused", {}

        def respond(self, task, call_tool):
            return " ".join(call_tool(*c).outcome for c in [("drop_table", {}), ("cancel_appointment", {"appointment_id": "nope"})])

    trace = run_scenario(scenarios["cancel_success"], Confused(), policies)
    assert trace["turns"][-1]["content"] == "error error"
    assert trace["final_state"] == trace["initial_state"]


@pytest.mark.parametrize("change, message", [
    ({"workflow": "billing"}, "unknown workflow"),
    ({"tool_behavior": {"outcome": "timeout"}}, "whether the backend committed"),
    ({"expected": {"target_id": "apt_999"}}, "not in the initial state"),
])
def test_malformed_scenarios_are_rejected(scenarios, change, message):
    with pytest.raises(ValueError, match=message):
        validate_scenario({**scenarios["cancel_success"], **change})


def test_task_text_survives_non_ascii(scenarios, policies):
    scenario = copy.deepcopy(scenarios["cancel_success"])
    scenario["caller_turns"][0]["content"] = "Soy José — cancele mi cita"
    assert build_agent_task(scenario, policies).caller_turns[0].content == "Soy José — cancele mi cita"
