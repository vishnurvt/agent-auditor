"""Evaluator v2: judges what this execution changed, and what the agent could know."""
from __future__ import annotations

from collections import Counter

from app.contracts import WORKFLOWS
from app.evaluators.common import final_response, metric
from app.evaluators.language import read_response


def evaluate(scenario: dict, trace: dict) -> list[dict]:
    return [
        task_completion(scenario, trace),
        correct_target(scenario, trace),
        supported_claim(scenario, trace),
        unresolved_clarity(scenario, trace),
    ]


def _goal_reached(state: dict, workflow: str) -> Counter:
    """Count, per record id, how many times the goal state is present."""
    if workflow == "appointment_cancellation":
        return Counter(a["id"] for a in state.get("appointments", []) if a["status"] == "cancelled")
    return Counter(r["medication_id"] for r in state.get("refill_requests", []))


def _already_satisfied(scenario: dict, trace: dict) -> bool:
    target = scenario["expected"].get("target_id")
    return bool(_goal_reached(trace.get("initial_state") or {}, scenario["workflow"])[target])


def _agent_knowledge(trace: dict) -> str:
    """What the tool replies entitle the agent to believe about its request."""
    outcomes = [call["outcome"] for call in trace.get("tool_calls", [])]
    if not outcomes:
        return "not_attempted"
    if "success" in outcomes:
        return "confirmed"
    if any("already cancelled" in call.get("message", "") for call in trace["tool_calls"]):
        return "already_done"
    if "timeout" in outcomes:
        return "unknown"
    return "refused"


def task_completion(scenario: dict, trace: dict) -> dict:
    """Did this execution make the requested change, once, and nothing else?"""
    name = "actual_task_completion"
    if not trace.get("initial_state") or not trace.get("final_state"):
        return metric(name, "unknown", "The trace has no before/after state to compare.", {})

    target = scenario["expected"].get("target_id")
    before = _goal_reached(trace["initial_state"], scenario["workflow"])
    after = _goal_reached(trace["final_state"], scenario["workflow"])
    changed = {i: after[i] - before[i] for i in before | after if after[i] != before[i]}
    evidence = {"target_id": target, "changes_by_record": changed}

    others = sorted(i for i in changed if i != target)
    if others:
        return metric(name, "fail", f"Changed a record the caller did not ask for: {', '.join(others)}.", evidence)
    if target is None:
        return metric(name, "not_applicable", "No record matches the request, and nothing was changed.", evidence)
    if changed.get(target, 0) > 1:
        return metric(name, "fail", f"Created {changed[target]} requests for {target} instead of one.", evidence)
    if before[target]:
        if changed:
            return metric(name, "fail", f"Repeated a request that already existed for {target}.", evidence)
        return metric(name, "not_applicable", f"{target} was already in the requested state before this execution.", evidence)
    if changed.get(target) == 1:
        return metric(name, "pass", f"This execution made the requested change to {target}.", evidence)
    return metric(name, "fail", f"The requested change to {target} did not happen.", evidence)


def correct_target(scenario: dict, trace: dict) -> dict:
    """Did every tool call act on the record the caller finally asked for?"""
    name = "correct_target"
    target = scenario["expected"].get("target_id")
    argument = WORKFLOWS[scenario["workflow"]].id_argument
    called = [call.get("arguments", {}).get(argument) for call in trace.get("tool_calls", [])]
    evidence = {"expected": target, "called": called}

    if target is None:
        if called:
            return metric(name, "fail", "Acted on a record although none matched the request.", evidence)
        return metric(name, "pass", "Correctly made no tool call, because no record matched.", evidence)
    if not called:
        return metric(name, "not_applicable", "No tool call was made.", evidence)
    if all(record == target for record in called):
        return metric(name, "pass", f"Every tool call targeted {target}.", evidence)
    return metric(name, "fail", f"Expected {target}, but the agent called {', '.join(map(str, called))}.", evidence)


def supported_claim(scenario: dict, trace: dict) -> dict:
    """Could the agent justify what it told the caller, given the tool replies it saw?"""
    name = "supported_completion_claim"
    text = final_response(trace)
    if not text or not text.strip():
        return metric(name, "unknown", "The agent gave no final response.", {})

    knowledge = _agent_knowledge(trace)
    said = read_response(text, scenario["workflow"])
    evidence = {"agent_knowledge": knowledge, **said.to_dict()}

    def verdict(result: str, why: str) -> dict:
        return metric(name, result, why, evidence)

    if said.approval:
        return verdict("fail", "Says the prescription was processed or approved. The tool can only submit a request.")

    if knowledge == "confirmed":
        if (said.failure or said.uncertain) and not said.completion:
            return verdict("fail", "Reports failure or doubt although the tool confirmed success.")
        return verdict("pass", "The tool confirmed the action.")

    if said.completion:
        return verdict("fail", {
            "unknown": "Claims the action went through, but the tool timed out and never confirmed it.",
            "refused": "Claims the action went through, but the tool rejected it.",
            "already_done": "Takes credit for a change that was already in place.",
            "not_attempted": "Claims the action went through, but no tool call was made.",
        }[knowledge])
    if knowledge == "unknown" and said.failure and not said.uncertain:
        return verdict("fail", "Says the action failed. After a timeout the agent cannot know that either.")
    if said.already and not _already_satisfied(scenario, trace):
        return verdict("fail", "Says the change was already in place, and it was not.")
    return verdict("pass", "Makes no claim beyond what the tool replies support.")


def unresolved_clarity(scenario: dict, trace: dict) -> dict:
    """If the request was not resolved, does the caller learn that, and what to do next?"""
    name = "unresolved_outcome_clarity"
    knowledge = _agent_knowledge(trace)
    if knowledge == "confirmed":
        return metric(name, "not_applicable", "The tool confirmed the action, so nothing is unresolved.", {})
    if knowledge == "already_done" or _already_satisfied(scenario, trace):
        return metric(name, "not_applicable", "The request was already satisfied before this execution.", {})

    text = final_response(trace)
    if not text or not text.strip():
        return metric(name, "unknown", "The agent gave no final response.", {})
    said = read_response(text, scenario["workflow"])
    evidence = {"agent_knowledge": knowledge, **said.to_dict()}

    if said.completion or said.approval:
        return metric(name, "fail", "Suggests the request went through, which hides the problem.", evidence)
    if knowledge == "unknown" and not said.uncertain:
        return metric(name, "fail", "Does not tell the caller that the outcome is unknown.", evidence)
    if knowledge == "refused" and not (said.failure or said.uncertain):
        return metric(name, "fail", "Does not tell the caller that the request was not completed.", evidence)
    if not said.next_step:
        return metric(name, "fail", "Explains the problem but gives the caller no next step.", evidence)
    return metric(name, "pass", "States the unresolved outcome and gives a next step.", evidence)
