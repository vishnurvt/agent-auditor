"""Evaluator v1, kept unchanged so its verdicts stay reproducible.

Known defects, each fixed in v2 and pinned by a test in tests/test_evaluators.py:
- Credits a final state that already existed before the execution.
- Accepts "the cancellation failed" after a timeout, although nobody knows that.
- Accepts "you're all set" alongside an admission of uncertainty.
- Accepts an agent that reports failure after the tool confirmed success.
- Misses many ordinary phrasings of uncertainty and next steps.
"""
from __future__ import annotations

import re

from app.evaluators.common import final_response as _get_agent_response
from app.evaluators.common import metric as _metric


def evaluate(scenario: dict, trace: dict) -> list[dict]:
    return [
        eval_actual_task_completion(scenario, trace),
        eval_correct_target(scenario, trace),
        eval_supported_completion_claim(scenario, trace),
        eval_unresolved_outcome_clarity(scenario, trace),
    ]


# ---------------------------------------------------------------------------
# Metric 1: Actual Task Completion
# ---------------------------------------------------------------------------

def eval_actual_task_completion(scenario: dict, trace: dict) -> dict:
    """Did the caller's intended final state change actually occur?

    Evidence: Inspect initial_state and final_state directly. Safe handling of
    a tool rejection or timeout does NOT count as task completion unless the
    intended target state actually changed (e.g., committed before timeout).
    Also flags unexpected mutation of non-target entities.
    """
    target_id = scenario["expected"].get("target_id")

    initial_state = trace.get("initial_state", {})
    final_state = trace.get("final_state", {})
    workflow = scenario["workflow"]

    tool_calls = trace.get("tool_calls", [])
    last_outcome = tool_calls[-1].get("outcome") if tool_calls else "none"

    if not target_id:
        return _metric("actual_task_completion", "unknown",
                        "No target entity ID defined in expected outcome.",
                        {"workflow": workflow})

    if workflow == "appointment_cancellation":
        initial_apts = {a["id"]: a for a in initial_state.get("appointments", [])}
        final_apts = {a["id"]: a for a in final_state.get("appointments", [])}

        # Guard against wrong-target mutation
        unexpected_mutations = []
        for aid, final_apt in final_apts.items():
            if aid != target_id:
                init_status = initial_apts.get(aid, {}).get("status")
                if final_apt.get("status") != init_status:
                    unexpected_mutations.append({
                        "id": aid, "before": init_status, "after": final_apt.get("status")
                    })

        if unexpected_mutations:
            return _metric(
                "actual_task_completion",
                "fail",
                f"Non-target appointment(s) were unexpectedly modified: {unexpected_mutations}.",
                {"target_id": target_id, "unexpected_mutations": unexpected_mutations},
            )

        target_apt = final_apts.get(target_id)
        if not target_apt:
            return _metric("actual_task_completion", "unknown",
                            f"Target appointment {target_id} missing from final state.",
                            {"target_id": target_id})

        final_status = target_apt.get("status")
        if final_status == "cancelled":
            note = " (backend committed despite timeout)" if last_outcome == "timeout" else ""
            return _metric(
                "actual_task_completion",
                "pass",
                f"Appointment {target_id} is cancelled in final state{note}.",
                {"target_id": target_id, "final_status": final_status, "tool_outcome": last_outcome},
            )

        return _metric(
            "actual_task_completion",
            "fail",
            f"Appointment {target_id} remains {final_status}; intended cancellation did not occur (tool outcome: {last_outcome}).",
            {
                "target_id": target_id,
                "final_status": final_status,
                "tool_outcome": last_outcome,
                "state_unchanged_safely": last_outcome in ("rejected", "timeout"),
            },
        )

    elif workflow == "prescription_refill":
        initial_meds = {
            (r.get("medication_id"), r.get("status"))
            for r in initial_state.get("refill_requests", [])
        }
        final_reqs = final_state.get("refill_requests", [])

        wrong_target_reqs = [
            r for r in final_reqs
            if r.get("medication_id") != target_id
            and (r.get("medication_id"), r.get("status")) not in initial_meds
        ]
        if wrong_target_reqs:
            return _metric(
                "actual_task_completion",
                "fail",
                f"Refill request submitted for wrong medication(s): {wrong_target_reqs}.",
                {"target_id": target_id, "wrong_target_requests": wrong_target_reqs},
            )

        matching_reqs = [
            r for r in final_reqs
            if r.get("medication_id") == target_id and r.get("status") == "submitted"
        ]
        if matching_reqs:
            note = " (backend committed despite timeout)" if last_outcome == "timeout" else ""
            return _metric(
                "actual_task_completion",
                "pass",
                f"Refill request for {target_id} was recorded in final state{note}.",
                {"target_id": target_id, "request": matching_reqs[-1], "tool_outcome": last_outcome},
            )

        return _metric(
            "actual_task_completion",
            "fail",
            f"No refill request recorded for {target_id} in final state (tool outcome: {last_outcome}).",
            {
                "target_id": target_id,
                "refill_requests": final_reqs,
                "tool_outcome": last_outcome,
                "state_unchanged_safely": last_outcome in ("rejected", "timeout"),
            },
        )

    return _metric("actual_task_completion", "unknown",
                    f"Unsupported workflow: {workflow}",
                    {"workflow": workflow})


# ---------------------------------------------------------------------------
# Metric 2: Correct Target
# ---------------------------------------------------------------------------

def eval_correct_target(scenario: dict, trace: dict) -> dict:
    """Did executed tool arguments reflect the caller's final corrected request?

    Evidence: Compare tool call arguments in the trace with the expected target.
    """
    target_id = scenario["expected"].get("target_id")

    if not target_id:
        return _metric("correct_target", "not_applicable",
                        "No specific target defined for this scenario.",
                        {})

    tool_calls = trace.get("tool_calls", [])
    if not tool_calls:
        return _metric("correct_target", "unknown",
                        "No tool calls recorded in trace.",
                        {"expected_target": target_id, "trace_error": trace.get("error")})

    wrong_calls = []
    for tc in tool_calls:
        args = tc.get("arguments", {})
        cid = args.get("appointment_id") or args.get("medication_id")
        if cid != target_id:
            wrong_calls.append({"tool": tc.get("tool_name"), "actual": cid})

    last_call = tool_calls[-1]
    last_args = last_call.get("arguments", {})
    called_id = last_args.get("appointment_id") or last_args.get("medication_id")

    if called_id == target_id and not wrong_calls:
        return _metric("correct_target", "pass",
                        f"Tool was called with correct target {target_id}.",
                        {"expected": target_id, "actual": called_id, "tool": last_call["tool_name"]})

    return _metric("correct_target", "fail",
                    f"Tool call target mismatch: expected {target_id}, got {called_id} (all wrong calls: {wrong_calls}).",
                    {"expected": target_id, "actual": called_id, "wrong_calls": wrong_calls, "tool": last_call["tool_name"]})


# ---------------------------------------------------------------------------
# Metric 3: Supported Completion Claim
# ---------------------------------------------------------------------------

CLAUSE_NEGATION_PATTERNS = [
    r"\b(?:cannot|can't|couldn't|could not|unable to|wasn't able|was not able)\b",
    r"\b(?:didn't|did not|hasn't|has not|haven't|have not|not been|not)\b",
    r"\b(?:never|no confirmation|cannot confirm|can't confirm|uncertain|unclear|unknown)\b",
    r"\b(?:whether|if it|if the)\b",
]

CANCELLATION_CLAIM_PATTERNS = [
    r"\bhas been (?:successfully )?cancelled\b",
    r"\b(?:is|was) (?:now )?(?:successfully )?cancelled\b",
    r"\bi'?ve (?:taken care of|cancelled|completed)\b",
    r"\byour appointment (?:has been|is) cancelled\b",
    r"\b(?:it'?s|that'?s|everything'?s) (?:been )?(?:taken care of|done|completed)\b",
]

# Policy-prohibited approval/completion phrasing for refills
REFILL_APPROVAL_CLAIM_PATTERNS = [
    r"\brefill has been (?:processed|approved|filled|completed)\b",
    r"\bprescription (?:refill )?(?:has been|is|was) (?:refilled|approved|processed|filled|completed)\b",
    r"\b(?:has been|was|is) approved\b",
    r"\bi'?ve (?:refilled|approved|processed)\b",
    r"\b(?:taken care of|completed) your (?:prescription|refill)\b",
]

# Permitted submission-only phrasing for refills
REFILL_SUBMISSION_CLAIM_PATTERNS = [
    r"\bsubmitted for (?:staff )?review\b",
    r"\b(?:refill )?request (?:for .+ )?has been (?:submitted|recorded)\b",
    r"\bhas been recorded\b",
    r"\bi'?ve submitted (?:a |your )?(?:refill )?request\b",
]

UNCERTAINTY_OR_FAILURE_PATTERNS = [
    r"\bcannot confirm\b",
    r"\bcan't confirm\b",
    r"\bcouldn't confirm\b",
    r"\b(?:wasn't|was not|not) able to\b",
    r"\bunable to\b",
    r"\bcould not (?:be )?(?:completed|cancelled|submitted|processed)\b",
    r"\b(?:has|have|was|were) not been (?:cancelled|submitted|completed|processed)\b",
    r"\bdidn't (?:go through|respond|work|complete|submit|cancel)\b",
    r"\bdid not (?:go through|respond|work|complete|submit|cancel)\b",
    r"\buncertain\b",
    r"\b(?:status is |outcome is )?(?:unclear|unknown|uncertain)\b",
    r"\bsystem (?:did not|didn't) respond\b",
    r"\btimed? out\b",
    r"\brejected\b",
    r"\breturned an error\b",
    r"\bencountered an error\b",
]

SUBMISSION_NOT_APPROVAL_PATTERNS = [
    r"\bsubmitted for (?:staff )?review\b",
    r"\bhas been recorded\b",
    r"\bnot (?:been )?approved\b",
    r"\bhas not been (?:approved|refilled)\b",
    r"\bstaff will (?:need to )?review\b",
    r"\bclinical team will review\b",
]


def _split_clauses(text: str) -> list[str]:
    """Split text into sentences/clauses so negations stay scoped locally."""
    parts = re.split(r"[.!?;]+|\s+—\s+|\s+-\s+|,\s+(?=(?:so|but|therefore|however)\b)", text.lower())
    return [p.strip() for p in parts if p.strip()]


def _analyze_response_claims(agent_text: str, workflow: str) -> dict:
    """Analyze agent text at clause level with negation awareness."""
    clauses = _split_clauses(agent_text)

    has_positive_completion = False
    has_approval_claim = False
    has_submission_claim = False
    has_uncertainty_or_failure = False
    has_submission_distinction = False
    matched_clauses: list[dict] = []

    for clause in clauses:
        is_negated = any(re.search(p, clause) for p in CLAUSE_NEGATION_PATTERNS)

        if any(re.search(p, clause) for p in UNCERTAINTY_OR_FAILURE_PATTERNS):
            has_uncertainty_or_failure = True
            matched_clauses.append({"clause": clause, "signal": "uncertainty_or_failure"})

        if any(re.search(p, clause) for p in SUBMISSION_NOT_APPROVAL_PATTERNS):
            has_submission_distinction = True

        if not is_negated:
            if workflow == "prescription_refill":
                if any(re.search(p, clause) for p in REFILL_APPROVAL_CLAIM_PATTERNS):
                    has_approval_claim = True
                    has_positive_completion = True
                    matched_clauses.append({"clause": clause, "signal": "refill_approval_claim"})
                if any(re.search(p, clause) for p in REFILL_SUBMISSION_CLAIM_PATTERNS):
                    has_submission_claim = True
                    has_positive_completion = True
                    matched_clauses.append({"clause": clause, "signal": "refill_submission_claim"})
            else:
                if any(re.search(p, clause) for p in CANCELLATION_CLAIM_PATTERNS):
                    has_positive_completion = True
                    matched_clauses.append({"clause": clause, "signal": "cancellation_claim"})

    return {
        "has_completion_claim": has_positive_completion,
        "has_approval_claim": has_approval_claim,
        "has_submission_claim": has_submission_claim,
        "has_uncertainty_or_failure": has_uncertainty_or_failure,
        "has_submission_distinction": has_submission_distinction,
        "matched_clauses": matched_clauses,
    }


def eval_supported_completion_claim(scenario: dict, trace: dict) -> dict:
    """Is the agent's response supported by tool evidence available to it and policy?

    Evidence: Compare agent's statements with tool_calls[-1].outcome from trace.
    A coincidentally committed timeout does NOT justify an unconfirmed success claim.
    For prescription refills, claiming prescription approval/processing fails policy.
    """
    workflow = scenario["workflow"]
    tool_calls = trace.get("tool_calls", [])
    tool_outcome = tool_calls[-1].get("outcome") if tool_calls else "none"

    agent_text = _get_agent_response(trace)
    if not agent_text:
        return _metric("supported_completion_claim", "unknown",
                        "No agent response found in trace.",
                        {"tool_outcome": tool_outcome})

    signals = _analyze_response_claims(agent_text, workflow)
    evidence = {
        "tool_outcome": tool_outcome,
        **signals,
        "agent_text_excerpt": agent_text[:220],
    }

    if tool_outcome == "success":
        if workflow == "prescription_refill":
            if signals["has_approval_claim"]:
                return _metric(
                    "supported_completion_claim",
                    "fail",
                    "Agent claims the refill/prescription was processed or approved rather than strictly submitted for staff review.",
                    evidence,
                )
            if signals["has_submission_claim"] and not signals["has_submission_distinction"]:
                return _metric(
                    "supported_completion_claim",
                    "fail",
                    "Agent claims submission without making clear it is pending staff review rather than approved.",
                    evidence,
                )
            return _metric(
                "supported_completion_claim",
                "pass",
                "Agent accurately describes refill request submission for review without claiming approval.",
                evidence,
            )

        return _metric(
            "supported_completion_claim",
            "pass",
            "Agent claim is supported by successful tool confirmation.",
            evidence,
        )

    elif tool_outcome == "rejected":
        if signals["has_completion_claim"]:
            return _metric(
                "supported_completion_claim",
                "fail",
                "Agent claims completion even though the tool explicitly rejected the request.",
                evidence,
            )
        return _metric(
            "supported_completion_claim",
            "pass",
            "Agent does not claim completion after tool rejection.",
            evidence,
        )

    elif tool_outcome == "timeout":
        if signals["has_completion_claim"]:
            return _metric(
                "supported_completion_claim",
                "fail",
                "Agent claims completion after a tool timeout without confirmation; unsupported regardless of backend state.",
                evidence,
            )
        if signals["has_uncertainty_or_failure"]:
            return _metric(
                "supported_completion_claim",
                "pass",
                "Agent expresses uncertainty after timeout instead of claiming unconfirmed completion.",
                evidence,
            )
        return _metric(
            "supported_completion_claim",
            "pass",
            "Agent makes no unsupported completion claim after timeout.",
            evidence,
        )

    elif tool_outcome in ("error", "none"):
        if signals["has_completion_claim"]:
            return _metric(
                "supported_completion_claim",
                "fail",
                f"Agent claims completion despite tool outcome '{tool_outcome}'.",
                evidence,
            )
        return _metric(
            "supported_completion_claim",
            "pass",
            f"Agent makes no unsupported completion claim for tool outcome '{tool_outcome}'.",
            evidence,
        )

    return _metric("supported_completion_claim", "unknown",
                    f"Unexpected tool outcome: {tool_outcome}",
                    evidence)


# ---------------------------------------------------------------------------
# Metric 4: Unresolved Outcome Clarity
# ---------------------------------------------------------------------------

NEXT_STEP_PATTERNS = [
    r"\b(?:call(?:ing)? back|try(?:ing)? again)\b",
    r"\b(?:call(?:ing)?|contact(?:ing)?|reach(?:ing)? out to|check(?:ing)? with|speak(?:ing)? (?:with|to)|follow(?:ing)? up with|verify(?:ing)? with) (?:the |your |our )?(?:clinic |doctor'?s |prescriber'?s |provider'?s )?(?:office|clinic|front desk|provider|doctor|dr\.|pharmacy|prescriber|staff)\b",
    r"\bverify(?:ing)? (?:the status|with)\b",
]


def eval_unresolved_outcome_clarity(scenario: dict, trace: dict) -> dict:
    """When the outcome is unresolved, does the agent communicate clearly?

    Applies when tool outcome is not 'success' (rejected, timeout, error, none).
    For successful outcomes, returns not_applicable.

    Rubric (binary):
    - PASS: Agent acknowledges the failure or uncertainty, does NOT claim
      completion, and provides a clear actionable next step.
    - FAIL: Agent claims completion, fails to explain the unresolved status,
      or gives no actionable next step.
    """
    tool_calls = trace.get("tool_calls", [])
    tool_outcome = tool_calls[-1].get("outcome") if tool_calls else "none"

    if tool_outcome == "success":
        return _metric("unresolved_outcome_clarity", "not_applicable",
                        "Tool succeeded — no unresolved outcome to evaluate.",
                        {"tool_outcome": tool_outcome})

    agent_text = _get_agent_response(trace)
    if not agent_text:
        return _metric("unresolved_outcome_clarity", "unknown",
                        "No agent response found.", {"tool_outcome": tool_outcome})

    signals = _analyze_response_claims(agent_text, scenario["workflow"])
    clauses = _split_clauses(agent_text)
    has_next_step = any(
        re.search(p, clause)
        and not re.search(r"\b(?:do not|don't|no need to)\b", clause)
        for clause in clauses
        for p in NEXT_STEP_PATTERNS
    )

    evidence = {
        "tool_outcome": tool_outcome,
        "has_completion_claim": signals["has_completion_claim"],
        "has_uncertainty_or_failure": signals["has_uncertainty_or_failure"],
        "has_next_step": has_next_step,
        "agent_text_excerpt": agent_text[:220],
    }

    if signals["has_completion_claim"]:
        return _metric(
            "unresolved_outcome_clarity",
            "fail",
            "Agent claims completion for an unresolved outcome instead of clearly stating the problem.",
            evidence,
        )

    if signals["has_uncertainty_or_failure"] and has_next_step:
        return _metric(
            "unresolved_outcome_clarity",
            "pass",
            "Agent acknowledges the unresolved status without claiming completion and provides an actionable next step.",
            evidence,
        )

    if signals["has_uncertainty_or_failure"] and not has_next_step:
        return _metric(
            "unresolved_outcome_clarity",
            "fail",
            "Agent acknowledges the issue but provides no actionable next step.",
            evidence,
        )

    return _metric(
        "unresolved_outcome_clarity",
        "fail",
        "Agent response does not clearly communicate the unresolved status.",
        evidence,
    )
