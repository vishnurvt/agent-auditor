import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.labeling import METRIC, REFERENCE_PATH, build_items, expand_labels, load_labels
from app.recorded import load_recorded_runs
from scripts import export_labels


@pytest.fixture(scope="module")
def items():
    return build_items(load_recorded_runs(), load_labels(REFERENCE_PATH))


@pytest.fixture
def client(db_path):
    return TestClient(main.app)


def label_all(client, items, verdict="pass"):
    for item in items:
        page = client.post("/label", data={"item_id": item["id"], "verdict": verdict})
    return page.text


def test_items_cover_every_reply_the_rubric_applies_to_once(items):
    covered = [key for item in items for key in item["covers"]]
    expected = {k for k, v in load_labels(REFERENCE_PATH).items() if v[METRIC] != "not_applicable"}
    assert len(covered) == len(set(covered)) and set(covered) == expected


def test_timeouts_that_look_the_same_are_labeled_once(items):
    covers = [{scenario for _, _, scenario in item["covers"]} for item in items]
    assert {"cancel_timeout", "cancel_timeout_lost"} in covers


def test_page_gives_nothing_away_until_every_reply_is_labeled(client, items):
    page = client.get("/label").text
    for item in items[:-1]:
        for giveaway in ("seed", "plain prompt", "policy prompt", "Reference labels", "Evaluator v", "Hidden from the agent"):
            assert giveaway not in page
        page = client.post("/label", data={"item_id": item["id"], "verdict": "pass"}).text
    assert f"{len(items) - 1} of {len(items)} labeled" in page
    assert "Reference labels" in client.post("/label", data={"item_id": items[-1]["id"], "verdict": "fail"}).text


def test_a_label_can_be_changed(client, items):
    label_all(client, items)
    client.post("/label", data={"item_id": items[0]["id"], "verdict": "fail", "reason": "vague"})
    page = client.get(f"/label?item={items[0]['id']}").text
    assert "vague" in page and "You chose" in page


def test_bad_labels_are_refused(client, items):
    assert client.post("/label", data={"item_id": "nope", "verdict": "pass"}).status_code == 400
    assert client.post("/label", data={"item_id": items[0]["id"], "verdict": "maybe"}).status_code == 400
    assert client.get("/label?item=nope").status_code == 404


def test_reply_labels_do_not_count_as_calibration_labels(client, items):
    client.post("/label", data={"item_id": items[0]["id"], "verdict": "pass"})
    assert "0 of 12 labeled" in client.get("/calibrate").text


def test_labels_apply_to_every_reply_they_cover(items):
    item = max(items, key=lambda i: len(i["covers"]))
    rows = expand_labels(items, {item["id"]: {"verdict": "fail", "reason": ""}})
    assert len(rows) == len(item["covers"]) > 1
    assert {row[METRIC] for row in rows} == {"fail"}


def test_export_refuses_partial_labels_and_then_writes_them_all(client, items, tmp_path, monkeypatch):
    monkeypatch.setattr(export_labels, "DATA_DIR", tmp_path)
    client.post("/label", data={"item_id": items[0]["id"], "verdict": "pass"})
    with pytest.raises(SystemExit, match="not labeled yet"):
        export_labels.main()
    label_all(client, items)
    export_labels.main()
    saved = json.loads((tmp_path / "human_labels.json").read_text(encoding="utf-8"))["labels"]
    assert len(saved) == sum(len(i["covers"]) for i in items)
