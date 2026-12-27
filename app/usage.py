"""Summarizes how long an agent took and how many tokens it used."""
from __future__ import annotations

from statistics import median


def summarize_usage(traces: list[dict]) -> dict | None:
    """Median per scenario run, or None if the agent doesn't report usage."""
    reported = [t["usage"] for t in traces if t.get("usage")]
    if not reported:
        return None
    return {
        "runs": len(reported),
        "seconds": round(median(u["seconds"] for u in reported), 1),
        "slowest_seconds": round(max(u["seconds"] for u in reported), 1),
        "input_tokens": round(median(u["input_tokens"] for u in reported)),
        "output_tokens": round(median(u["output_tokens"] for u in reported)),
    }
