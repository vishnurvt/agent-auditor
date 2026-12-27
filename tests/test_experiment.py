import json

from scripts.run_experiment import RESULTS_PATH, build_results


def test_published_results_match_the_code():
    """Fails if an evaluator, scenario or label changes without regenerating the results."""
    assert build_results() == json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def test_wording_changes_scores_but_not_outcomes():
    scores = build_results()["scripted_all_16"]
    baseline, revised = scores["baseline"]["v2"], scores["revised"]["v2"]
    assert baseline["actual_task_completion"] == revised["actual_task_completion"]
    assert baseline["correct_target"] == revised["correct_target"]
    assert baseline["supported_completion_claim"] != revised["supported_completion_claim"]
