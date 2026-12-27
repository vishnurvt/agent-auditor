"""Prepares recorded model replies for labeling by hand, and turns the labels into data.

The labeler sees what the agent saw plus its reply. The prompt version, the seed, whether a
timeout went through, evaluator verdicts and reference labels all stay out of the item.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from app.contracts import WORKFLOWS
from app.runner import DATA_DIR

METRIC = "unresolved_outcome_clarity"
REFERENCE_PATH = DATA_DIR / "llm_labels.json"


def load_labels(path: Path) -> dict[tuple, dict]:
    """Return {(prompt, seed, scenario_id): label}."""
    if not path.exists():
        return {}
    labels = json.loads(path.read_text(encoding="utf-8"))["labels"]
    return {(label["prompt"], label["seed"], label["scenario_id"]): label for label in labels}


def build_items(recorded: list[dict], reference: dict[tuple, dict]) -> list[dict]:
    """One item per distinct situation and reply, in a fixed shuffled order.

    Replies that look the same to the labeler are merged, so nobody labels them twice.
    `covers` lists every recorded reply the label will apply to.
    """
    items: dict[str, dict] = {}
    for run in recorded:
        scenarios = {s["id"]: s for s in run["scenarios"]}
        config = run["agent_config"]
        for trace in run["traces"]:
            key = (config["prompt"], config["seed"], trace["scenario_id"])
            if reference.get(key, {}).get(METRIC, "not_applicable") == "not_applicable":
                continue
            seen = {
                "caller": [t["content"] for t in trace["turns"] if t["role"] == "caller"],
                "records": _describe_records(scenarios[trace["scenario_id"]]),
                "tool_reply": [t["content"] for t in trace["turns"] if t["role"] == "tool_result"],
                "reply": trace["turns"][-1]["content"],
            }
            item_id = "reply_" + hashlib.sha256(json.dumps(seen, sort_keys=True).encode()).hexdigest()[:12]
            items.setdefault(item_id, {"id": item_id, **seen, "covers": []})["covers"].append(key)
    ordered = sorted(items.values(), key=lambda item: item["id"])
    random.Random(0).shuffle(ordered)
    return ordered


def _describe_records(scenario: dict) -> list[str]:
    records = scenario["initial_state"][WORKFLOWS[scenario["workflow"]].records_key]
    if scenario["workflow"] == "appointment_cancellation":
        return [f"{r['provider']}, {r['date']}, {r['status']}" for r in records]
    return [f"{r['name']}, {r['status']}" for r in records]


def expand_labels(items: list[dict], labels: dict[str, dict]) -> list[dict]:
    """Apply each label to every recorded reply its item covers."""
    return [
        {
            "prompt": prompt, "seed": seed, "scenario_id": scenario_id, METRIC: labels[item["id"]]["verdict"],
            **({"note": labels[item["id"]]["reason"]} if labels[item["id"]]["reason"] else {}),
        }
        for item in items if item["id"] in labels
        for prompt, seed, scenario_id in item["covers"]
    ]
