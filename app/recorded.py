"""Loads model runs that were recorded earlier, so they can be viewed without a model."""
from __future__ import annotations

import json
from pathlib import Path

RECORDED_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "llm_traces.json"


def load_recorded_runs(path: Path = RECORDED_PATH) -> list[dict]:
    """Return runs in the shape `store.save_run` expects."""
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        {
            "agent": run["agent"],
            "agent_config": run["config"],
            "scenarios": data["scenarios"],
            "policies": data["policies"],
            "traces": run["traces"],
        }
        for run in data["runs"]
    ]
