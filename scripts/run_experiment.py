"""Reproduce every number in the README and write artifacts/results.json.

Runs the scripted agents, regrades the recorded model traces, and checks both evaluators
against the reference labels. Works offline and never opens the app's database.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.agents import SCRIPTED_AGENTS
from app.calibration import agreement, load_calibration, score_example
from app.evaluators import EVALUATORS, METRICS, evaluate_trace
from app.labeling import METRIC, REFERENCE_PATH, load_labels
from app.recorded import load_recorded_runs
from app.runner import load_policies, load_scenarios, run_suite
from app.store import score
from app.usage import summarize_usage

HUMAN_LABELS_PATH = ROOT / "data" / "human_labels.json"
RESULTS_PATH = ROOT / "artifacts" / "results.json"


def grade(scenarios: list[dict], traces: list[dict], evaluator: str) -> dict:
    by_id = {s["id"]: s for s in scenarios}
    return {
        (i, t["scenario_id"]): {m["metric_name"]: m for m in evaluate_trace(by_id[t["scenario_id"]], t, evaluator)}
        for i, t in enumerate(traces)
    }


def compact(scores: dict) -> dict:
    return {name: f"{s['pass']}/{s['applicable']}" for name, s in scores.items()}


def score_agents(scenarios: list[dict], runs: dict[str, list[dict]]) -> dict:
    return {
        agent: {v: compact(score(grade(scenarios, traces, v))) for v in EVALUATORS}
        for agent, traces in runs.items()
    }


def check_labels(recorded: list[dict], labels: dict[tuple, dict]) -> dict:
    """Compare each evaluator with a set of labels for the model's replies."""
    traces = {
        (run["agent_config"]["prompt"], run["agent_config"]["seed"], t["scenario_id"]): (run["scenarios"], t)
        for run in recorded for t in run["traces"]
    }
    result: dict = {}
    for evaluator in EVALUATORS:
        pairs = defaultdict(list)
        for key, label in labels.items():
            scenarios, trace = traces[key]
            verdicts = grade(scenarios, [trace], evaluator)[0, trace["scenario_id"]]
            for metric in ("supported_completion_claim", METRIC):
                if label.get(metric, "not_applicable") != "not_applicable":
                    pairs[metric].append((label[metric], verdicts[metric]["verdict"]))
        result[evaluator] = {metric: agreement(p) for metric, p in pairs.items()}
    return result


def show(title: str, table: dict) -> None:
    print(f"\n{title}")
    for agent, versions in table.items():
        for evaluator, scores in versions.items():
            print(f"  {agent:<28} {evaluator}  " + "  ".join(f"{scores[m]:>6}" for m in METRICS))


def build_results() -> dict:
    policies = load_policies()
    core, everything = load_scenarios("core"), load_scenarios()
    examples = load_calibration()["examples"]
    recorded = load_recorded_runs()

    model_runs: dict[str, list[dict]] = defaultdict(list)
    for run in recorded:
        model_runs[run["agent"]] += run["traces"]

    reference, human = load_labels(REFERENCE_PATH), load_labels(HUMAN_LABELS_PATH)
    results = {
        "scripted_core_8": score_agents(core, {n: run_suite(core, a(), policies) for n, a in SCRIPTED_AGENTS.items()}),
        "scripted_all_16": score_agents(everything, {n: run_suite(everything, a(), policies) for n, a in SCRIPTED_AGENTS.items()}),
        "recorded_model": score_agents(recorded[0]["scenarios"], model_runs) if recorded else {},
        "calibration_examples": {
            v: agreement([(e["reference_verdict"], score_example(e, v)["verdict"]) for e in examples]) for v in EVALUATORS
        },
        "recorded_model_usage": {agent: summarize_usage(traces) for agent, traces in model_runs.items()},
        "recorded_model_labels": check_labels(recorded, reference),
    }
    if human:
        results["human_labels"] = {
            **{evaluator: metrics[METRIC] for evaluator, metrics in check_labels(recorded, human).items()},
            "reference_labels": agreement([(label[METRIC], reference[key][METRIC]) for key, label in human.items()]),
        }
    return results


def main() -> None:
    results = build_results()
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("Columns: " + ", ".join(METRICS))
    show("Scripted agents, core scenarios", results["scripted_core_8"])
    show("Scripted agents, all scenarios", results["scripted_all_16"])
    show("Recorded model runs, all scenarios", results["recorded_model"])
    print("\nAgreement with reference labels")
    for v in EVALUATORS:
        print(f"  {v} calibration examples: {results['calibration_examples'][v]}")
        for metric, stats in results["recorded_model_labels"].get(v, {}).items():
            print(f"  {v} model replies, {metric}: {stats}")
    print("\nMedian cost per scenario run")
    for agent, usage in results["recorded_model_usage"].items():
        print(f"  {agent}: {usage}")
    for name, stats in results.get("human_labels", {}).items():
        print(f"  human labels vs {name}: {stats}")
    print(f"\nSaved {RESULTS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
