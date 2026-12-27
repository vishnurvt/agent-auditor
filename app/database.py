"""SQLite storage for runs, traces, verdicts and reviews."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "auditor.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    agent TEXT NOT NULL,
    agent_config TEXT NOT NULL,       -- JSON: model, prompt, sampling settings
    source TEXT NOT NULL DEFAULT 'live' CHECK (source IN ('live', 'recorded')),
    scenario_snapshot TEXT NOT NULL,  -- JSON: scenarios exactly as they were run
    policy_snapshot TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS executions (
    id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    scenario_id TEXT NOT NULL,
    trace TEXT NOT NULL,              -- JSON: turns, tool calls, before/after state
    error TEXT,
    UNIQUE (run_id, scenario_id)
);

CREATE TABLE IF NOT EXISTS verdicts (
    execution_id INTEGER NOT NULL REFERENCES executions(id),
    evaluator TEXT NOT NULL,
    metric TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('pass', 'fail', 'unknown', 'not_applicable')),
    explanation TEXT NOT NULL,
    evidence TEXT NOT NULL,           -- JSON
    PRIMARY KEY (execution_id, evaluator, metric)
);

CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY,
    execution_id INTEGER NOT NULL REFERENCES executions(id),
    metric TEXT,
    verdict TEXT CHECK (verdict IN ('pass', 'fail')),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS labels (
    example_id TEXT PRIMARY KEY,
    verdict TEXT NOT NULL CHECK (verdict IN ('pass', 'fail')),
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


@contextmanager
def connect(path: str | Path | None = None):
    """Open the database, commit on success, roll back on error."""
    conn = sqlite3.connect(path or os.environ.get("AUDITOR_DB_PATH") or DEFAULT_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.executescript(SCHEMA)
        with conn:
            yield conn
    finally:
        conn.close()
