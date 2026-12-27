"""Compares two graded runs, or one run under two evaluators."""
from __future__ import annotations

import sqlite3
from collections import Counter

from app.evaluators import METRICS
from app.store import run_verdicts, score


def classify(before: str | None, after: str | None) -> str:
    if before == after:
        return "unchanged"
    if (before, after) == ("fail", "pass"):
        return "improved"
    if (before, after) == ("pass", "fail"):
        return "regressed"
    return "changed"


def compare(conn: sqlite3.Connection, run_a: int, eval_a: str, run_b: int, eval_b: str) -> dict:
    a = run_verdicts(conn, run_a, eval_a)
    b = run_verdicts(conn, run_b, eval_b)

    rows = []
    for scenario_id in list(a) + [s for s in b if s not in a]:
        for name in METRICS:
            before = a.get(scenario_id, {}).get(name)
            after = b.get(scenario_id, {}).get(name)
            if before or after:
                rows.append({
                    "scenario_id": scenario_id,
                    "metric": name,
                    "before": before,
                    "after": after,
                    "change": classify(before and before["verdict"], after and after["verdict"]),
                })
    return {
        "rows": rows,
        "counts": Counter(row["change"] for row in rows),
        "scores": {name: (score(a)[name], score(b)[name]) for name in METRICS},
        "warnings": _warnings(conn, run_a, eval_a, run_b, eval_b),
    }


def _warnings(conn: sqlite3.Connection, run_a: int, eval_a: str, run_b: int, eval_b: str) -> list[str]:
    def run(run_id: int):
        return conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()

    a, b = run(run_a), run(run_b)
    warnings = []
    if a["scenario_snapshot"] != b["scenario_snapshot"]:
        warnings.append("The two runs used different scenarios.")
    if a["policy_snapshot"] != b["policy_snapshot"]:
        warnings.append("The two runs used different policies.")
    if run_a != run_b and eval_a != eval_b:
        warnings.append("Both the agent and the evaluator differ, so a change cannot be attributed to either one.")
    return warnings
