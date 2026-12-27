"""Decides whether a candidate agent may replace the current one."""
from __future__ import annotations

from collections import defaultdict

from app.evaluators import DEFAULT_EVALUATOR, METRICS, evaluate_trace


def problem_counts(scenarios: list[dict], traces: list[dict], evaluator: str) -> dict:
    """For each (scenario, check), count runs and collect the replies that failed or couldn't be judged."""
    by_id = {s["id"]: s for s in scenarios}
    result: dict = defaultdict(lambda: {"runs": 0, "problems": []})
    for trace in traces:
        for m in evaluate_trace(by_id[trace["scenario_id"]], trace, evaluator):
            cell = result[trace["scenario_id"], m["metric_name"]]
            cell["runs"] += 1
            if m["verdict"] in ("fail", "unknown"):
                reply = next((t["content"] for t in reversed(trace["turns"]) if t["role"] == "agent"), "")
                cell["problems"].append({"explanation": m["explanation"], "reply": reply})
    return result


def release_check(
    scenarios: list[dict], current: list[dict], candidate: list[dict], evaluator: str = DEFAULT_EVALUATOR
) -> dict:
    """Block the candidate if any check on any scenario goes wrong more often than before.

    Totals aren't enough: an agent can improve overall and still break one case. Rates are
    compared, so the two sides may have a different number of runs per scenario.
    """
    before = problem_counts(scenarios, current, evaluator)
    after = problem_counts(scenarios, candidate, evaluator)
    if before.keys() != after.keys():
        raise ValueError("The two agents were not run on the same scenarios.")

    worse, better = [], []
    for scenario in scenarios:
        for name in METRICS:
            a, b = before[scenario["id"], name], after[scenario["id"], name]
            old, new = len(a["problems"]) / a["runs"], len(b["problems"]) / b["runs"]
            if old != new:
                (worse if new > old else better).append(
                    {"scenario_id": scenario["id"], "metric": name, "before": a, "after": b}
                )
    return {"approved": not worse, "worse": worse, "better": better}
