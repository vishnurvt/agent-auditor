"""Saves runs and grades saved traces.

Grading only reads stored traces, so a new evaluator can be applied to an old run
without running the agent again. Earlier verdicts are never replaced.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter

from app.evaluators import EVALUATORS, METRICS, evaluate_trace


def save_run(
    conn: sqlite3.Connection,
    agent: str,
    agent_config: dict,
    scenarios: list[dict],
    policies: dict,
    traces: list[dict],
    source: str = "live",
) -> int:
    run_id = conn.execute(
        "INSERT INTO runs (agent, agent_config, source, scenario_snapshot, policy_snapshot) VALUES (?, ?, ?, ?, ?)",
        (agent, json.dumps(agent_config), source, json.dumps(scenarios), json.dumps(policies)),
    ).lastrowid
    conn.executemany(
        "INSERT INTO executions (run_id, scenario_id, trace, error) VALUES (?, ?, ?, ?)",
        [(run_id, t["scenario_id"], json.dumps(t), t["error"]) for t in traces],
    )
    return run_id


def grade_run(conn: sqlite3.Connection, run_id: int, evaluator: str) -> None:
    """Grade every saved trace of a run with a registered evaluator."""
    if evaluator not in EVALUATORS:
        raise ValueError(f"Unknown evaluator {evaluator!r}.")
    run = conn.execute("SELECT scenario_snapshot FROM runs WHERE id = ?", (run_id,)).fetchone()
    if run is None:
        raise ValueError(f"Run {run_id} not found.")
    if evaluator in graded_with(conn, run_id):
        raise ValueError(f"Run {run_id} is already graded with {evaluator}.")

    scenarios = {s["id"]: s for s in json.loads(run["scenario_snapshot"])}
    rows = conn.execute("SELECT id, scenario_id, trace FROM executions WHERE run_id = ?", (run_id,)).fetchall()
    for row in rows:
        for m in evaluate_trace(scenarios[row["scenario_id"]], json.loads(row["trace"]), evaluator):
            conn.execute(
                "INSERT INTO verdicts VALUES (?, ?, ?, ?, ?, ?)",
                (row["id"], evaluator, m["metric_name"], m["verdict"], m["explanation"], json.dumps(m["evidence"])),
            )


def graded_with(conn: sqlite3.Connection, run_id: int) -> list[str]:
    rows = conn.execute(
        "SELECT DISTINCT v.evaluator FROM verdicts v JOIN executions e ON e.id = v.execution_id "
        "WHERE e.run_id = ? ORDER BY v.evaluator",
        (run_id,),
    )
    return [row["evaluator"] for row in rows]


def run_verdicts(conn: sqlite3.Connection, run_id: int, evaluator: str) -> dict[str, dict[str, dict]]:
    """Return {scenario_id: {metric: verdict row}} for one run in a single query."""
    result: dict[str, dict[str, dict]] = {}
    for row in conn.execute(
        "SELECT e.scenario_id, e.id AS execution_id, v.metric, v.verdict, v.explanation "
        "FROM executions e LEFT JOIN verdicts v ON v.execution_id = e.id AND v.evaluator = ? "
        "WHERE e.run_id = ? ORDER BY e.id",
        (evaluator, run_id),
    ):
        metrics = result.setdefault(row["scenario_id"], {})
        if row["metric"]:
            metrics[row["metric"]] = dict(row)
    return result


def score(verdicts: dict[str, dict[str, dict]]) -> dict[str, dict]:
    """Passes out of applicable verdicts for each metric."""
    scores = {}
    for name in METRICS:
        counts = Counter(m[name]["verdict"] for m in verdicts.values() if name in m)
        scores[name] = {
            "pass": counts["pass"],
            "fail": counts["fail"],
            "unknown": counts["unknown"],
            "not_applicable": counts["not_applicable"],
            "applicable": sum(counts.values()) - counts["not_applicable"],
        }
    return scores
