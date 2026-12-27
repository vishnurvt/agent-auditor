"""Helpers shared by every evaluator version."""
from __future__ import annotations

METRICS = [
    "actual_task_completion",
    "correct_target",
    "supported_completion_claim",
    "unresolved_outcome_clarity",
]


def metric(name: str, verdict: str, explanation: str, evidence: dict) -> dict:
    return {
        "metric_name": name,
        "verdict": verdict,  # pass, fail, unknown, not_applicable
        "explanation": explanation,
        "evidence": evidence,
    }


def final_response(trace: dict) -> str | None:
    """The agent's last message to the caller, if there was one."""
    for turn in reversed(trace.get("turns", [])):
        if turn.get("role") == "agent":
            return turn.get("content", "")
    return None
