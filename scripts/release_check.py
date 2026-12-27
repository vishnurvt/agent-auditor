"""Compare a candidate agent with the current one. Exits with 1 if the candidate got worse anywhere.

    python scripts/release_check.py baseline revised
    python scripts/release_check.py "qwen3:8b (plain prompt)" "qwen3:8b (policy prompt)"

Scripted agents are run on the spot. Model agents use the recorded runs, all seeds together.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import SCRIPTED_AGENTS
from app.evaluators import DEFAULT_EVALUATOR, EVALUATORS
from app.recorded import load_recorded_runs
from app.release import release_check
from app.runner import load_policies, load_scenarios, run_suite
from app.usage import summarize_usage


def load_traces(name: str, scenarios: list[dict]) -> list[dict]:
    if name in SCRIPTED_AGENTS:
        return run_suite(scenarios, SCRIPTED_AGENTS[name](), load_policies())
    recorded = load_recorded_runs()
    traces = [t for run in recorded if run["agent"] == name for t in run["traces"]]
    if not traces:
        known = list(SCRIPTED_AGENTS) + sorted({run["agent"] for run in recorded})
        raise SystemExit(f"Unknown agent {name!r}. Available: {', '.join(known)}")
    return traces


def describe(change: dict) -> str:
    before, after = change["before"], change["after"]
    return (
        f"  {change['scenario_id']}, {change['metric']}: "
        f"{len(before['problems'])}/{before['runs']} -> {len(after['problems'])}/{after['runs']} runs with a problem"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("current")
    parser.add_argument("candidate")
    parser.add_argument("--evaluator", choices=list(EVALUATORS), default=DEFAULT_EVALUATOR)
    args = parser.parse_args()

    scenarios = load_scenarios()
    current, candidate = load_traces(args.current, scenarios), load_traces(args.candidate, scenarios)
    result = release_check(scenarios, current, candidate, args.evaluator)

    print(f"{args.current} -> {args.candidate} (evaluator {args.evaluator})")
    for name, traces in ((args.current, current), (args.candidate, candidate)):
        if usage := summarize_usage(traces):
            print(f"  {name}: median {usage['seconds']} s and {usage['output_tokens']} output tokens per run")

    print(f"\nBetter: {len(result['better'])}")
    for change in result["better"]:
        print(describe(change))
    print(f"\nWorse: {len(result['worse'])}")
    for change in result["worse"]:
        print(describe(change))
        for problem in change["after"]["problems"]:
            print(f"    {problem['explanation']}\n    \"{problem['reply']}\"")

    print(f"\n{'APPROVED: nothing got worse.' if result['approved'] else 'BLOCKED: read the replies above before releasing.'}")
    return 0 if result["approved"] else 1


if __name__ == "__main__":
    sys.exit(main())
