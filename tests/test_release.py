import pytest

from app.agents import BaselineAgent, RevisedAgent
from app.release import release_check
from app.runner import run_suite
from app.usage import summarize_usage
from scripts import release_check as cli


@pytest.fixture
def suite(scenarios):
    return list(scenarios.values())


def test_better_agent_is_approved_and_the_reverse_is_blocked(suite, policies):
    old, new = (run_suite(suite, agent, policies) for agent in (BaselineAgent(), RevisedAgent()))
    assert release_check(suite, old, new)["approved"] is True
    back = release_check(suite, new, old)
    assert back["approved"] is False
    assert {"cancel_timeout", "refill_rejected"} <= {c["scenario_id"] for c in back["worse"]}


def test_one_broken_case_blocks_an_agent_that_is_better_overall(suite, policies):
    old, new = (run_suite(suite, agent, policies) for agent in (BaselineAgent(), RevisedAgent()))
    broken = next(t for t in new if t["scenario_id"] == "cancel_success")
    broken["turns"][-1]["content"] = "Sorry, the cancellation failed."
    result = release_check(suite, old, new)
    assert result["approved"] is False
    assert len(result["better"]) > len(result["worse"]) == 1


def test_a_crash_counts_as_getting_worse(suite, policies):
    old, new = (run_suite(suite, RevisedAgent(), policies) for _ in range(2))
    new[0]["turns"] = [t for t in new[0]["turns"] if t["role"] != "agent"]
    assert release_check(suite, old, new)["approved"] is False


def test_rates_are_compared_not_counts(suite, policies):
    once = run_suite(suite, RevisedAgent(), policies)
    assert release_check(suite, once, once * 3)["approved"] is True


def test_missing_scenarios_are_refused(suite, policies):
    traces = run_suite(suite, RevisedAgent(), policies)
    with pytest.raises(ValueError, match="same scenarios"):
        release_check(suite, traces, traces[1:])


@pytest.mark.parametrize("names, code", [(["baseline", "revised"], 0), (["revised", "baseline"], 1)])
def test_command_exit_code(monkeypatch, capsys, names, code):
    monkeypatch.setattr("sys.argv", ["release_check.py", *names])
    assert cli.main() == code
    assert ("APPROVED" if code == 0 else "BLOCKED") in capsys.readouterr().out


def test_usage_summary_ignores_agents_that_report_nothing():
    assert summarize_usage([{"usage": None}, {}]) is None
    usage = [{"usage": {"seconds": s, "input_tokens": 10, "output_tokens": 5}} for s in (1.0, 2.0, 9.0)]
    assert summarize_usage(usage) == {"runs": 3, "seconds": 2.0, "slowest_seconds": 9.0, "input_tokens": 10, "output_tokens": 5}
