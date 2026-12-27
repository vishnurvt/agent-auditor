"""Evaluator versions. Each name maps to its own implementation."""
from __future__ import annotations

from app.evaluators import v1, v2
from app.evaluators.common import METRICS

EVALUATORS = {"v1": v1.evaluate, "v2": v2.evaluate}
DEFAULT_EVALUATOR = "v2"


def evaluate_trace(scenario: dict, trace: dict, version: str = DEFAULT_EVALUATOR) -> list[dict]:
    if version not in EVALUATORS:
        raise ValueError(f"Unknown evaluator {version!r}. Available: {', '.join(EVALUATORS)}")
    return EVALUATORS[version](scenario, trace)


__all__ = ["DEFAULT_EVALUATOR", "EVALUATORS", "METRICS", "evaluate_trace"]
