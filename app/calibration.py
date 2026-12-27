"""Checks the clarity metric against labeled example responses."""
from __future__ import annotations

import json
from collections import Counter

from app.evaluators import evaluate_trace
from app.runner import DATA_DIR

METRIC = "unresolved_outcome_clarity"


def load_calibration() -> dict:
    return json.loads((DATA_DIR / "calibration_examples.json").read_text(encoding="utf-8"))


def score_example(example: dict, evaluator: str) -> dict:
    """Grade one labeled response as if it came from a trace."""
    scenario = {"workflow": example["workflow"], "expected": {"target_id": "example"}}
    trace = {
        "tool_calls": [{"tool_name": "", "arguments": {}, "outcome": example["tool_outcome"], "message": ""}],
        "turns": [{"role": "agent", "content": example["agent_response"]}],
    }
    return next(m for m in evaluate_trace(scenario, trace, evaluator) if m["metric_name"] == METRIC)


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Summarize (label, evaluator verdict) pairs. A failing response is the positive class."""
    counts = Counter(pairs)
    return {
        "total": len(pairs),
        "agree": counts["pass", "pass"] + counts["fail", "fail"],
        "caught": counts["fail", "fail"],
        "missed": counts["fail", "pass"],
        "false_alarm": counts["pass", "fail"],
        "correct_pass": counts["pass", "pass"],
    }
