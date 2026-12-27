import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.comparison import classify
from app.database import connect


@pytest.fixture
def client(db_path, monkeypatch):
    monkeypatch.setattr(main, "load_recorded_runs", lambda: [])
    return TestClient(main.app)


@pytest.fixture
def demo(client):
    assert client.post("/demo").status_code == 200
    return client


def test_pages_work_before_any_run(client):
    for path in ("/", "/timeouts", "/compare", "/calibrate", "/health"):
        assert client.get(path).status_code == 200


def test_demo_shows_identical_replies_with_different_outcomes(client):
    response = client.post("/demo")
    assert response.url.path == "/timeouts"
    assert response.text.count("Word for word the same reply") == 2
    assert "Made the change" in response.text and "Changed nothing" in response.text


def test_every_trace_page_renders(demo):
    for execution_id in range(1, 33):
        for evaluator in ("v1", "v2"):
            assert demo.get(f"/executions/{execution_id}?evaluator={evaluator}").status_code == 200


def test_grading_again_keeps_the_first_verdicts(client):
    client.post("/runs", data={"agent": "revised"})

    def verdicts(evaluator):
        with connect() as conn:
            return [tuple(r) for r in conn.execute("SELECT * FROM verdicts WHERE evaluator = ? ORDER BY 1, 3", (evaluator,))]

    before = verdicts("v2")
    assert client.post("/runs/1/grade", data={"evaluator": "v1"}).status_code == 200
    assert verdicts("v2") == before
    assert len(verdicts("v1")) == len(before) == 64
    assert verdicts("v1") != [(e, "v1", *rest) for e, _, *rest in before]


@pytest.mark.parametrize("evaluator", ["v1", "v99"])
def test_regrading_with_a_used_or_unknown_evaluator_is_refused(demo, evaluator):
    assert demo.post("/runs/1/grade", data={"evaluator": evaluator}).status_code == 400


def test_compare_shows_changes_and_warns_about_confounded_comparisons(demo):
    fair = demo.get("/compare?a=1:v2&b=2:v2").text
    assert "0 regressed" in fair and "cannot be attributed" not in fair
    assert "cannot be attributed" in demo.get("/compare?a=1:v1&b=2:v2").text


def test_change_classification():
    assert [classify(*p) for p in [("fail", "pass"), ("pass", "fail"), ("pass", "pass"), ("pass", None)]] == [
        "improved", "regressed", "unchanged", "changed"]


def test_review_is_saved_without_touching_verdicts(demo):
    page = demo.post("/executions/1/reviews", data={"metric": "correct_target", "verdict": "fail", "note": "<b>check</b>"})
    assert "&lt;b&gt;check&lt;/b&gt;" in page.text
    with connect() as conn:
        assert conn.execute("SELECT verdict FROM verdicts WHERE execution_id = 1 AND evaluator = 'v2' AND metric = 'correct_target'").fetchone()[0] == "pass"


def test_calibration_hides_answers_until_labeled(client):
    def card(html, example_id):
        return html.split(f'id="{example_id}"')[1].split("</article>")[0]

    assert "Reference" not in card(client.get("/calibrate").text, "cal_01")
    html = client.post("/calibrate", data={"example_id": "cal_01", "verdict": "pass"}).text
    assert "Reference" in card(html, "cal_01")
    assert "Reference" not in card(html, "cal_02")


@pytest.mark.parametrize("method, path, data, status", [
    ("get", "/runs/999", None, 404),
    ("get", "/executions/999", None, 404),
    ("get", "/compare?a=9:v2&b=8:v2", None, 404),
    ("post", "/runs", {"agent": "nobody"}, 400),
    ("post", "/executions/999/reviews", {"note": "x"}, 404),
    ("post", "/calibrate", {"example_id": "nope", "verdict": "pass"}, 400),
])
def test_bad_requests_get_a_clear_status(client, method, path, data, status):
    response = client.request(method, path, data=data)
    assert response.status_code == status


def test_recorded_runs_can_be_loaded(tmp_path, scenarios, policies, client, monkeypatch):
    from app.agents import RevisedAgent
    from app.recorded import load_recorded_runs
    from app.runner import run_suite

    suite = list(scenarios.values())
    path = tmp_path / "traces.json"
    path.write_text(json.dumps({
        "scenarios": suite, "policies": policies,
        "runs": [{"agent": "some-model", "config": {"model": "some-model", "seed": 1, "temperature": 0}, "traces": run_suite(suite, RevisedAgent(), policies)}],
    }), encoding="utf-8")
    monkeypatch.setattr(main, "load_recorded_runs", lambda: load_recorded_runs(path))
    client.post("/demo")
    assert "some-model" in client.get("/").text
    assert client.get("/runs/3").status_code == 200
