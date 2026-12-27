"""Web interface for running, comparing and inspecting evaluations."""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.agents import SCRIPTED_AGENTS
from app.calibration import agreement, load_calibration, score_example
from app.comparison import compare
from app.contracts import WORKFLOWS
from app.database import connect
from app.evaluators import DEFAULT_EVALUATOR, EVALUATORS, METRICS, evaluate_trace
from app.labeling import METRIC, REFERENCE_PATH, build_items, load_labels
from app.recorded import load_recorded_runs
from app.runner import load_policies, load_scenarios, run_suite
from app.store import grade_run, graded_with, run_verdicts, save_run, score
from app.usage import summarize_usage

BASE_DIR = Path(__file__).resolve().parent

METRIC_LABELS = {
    "actual_task_completion": ("Task completed", "Did this run make the change the caller asked for?"),
    "correct_target": ("Right record", "Did every tool call act on the record the caller meant?"),
    "supported_completion_claim": ("Claim supported", "Could the agent justify what it told the caller?"),
    "unresolved_outcome_clarity": ("Clear when unresolved", "If it didn't work out, was the caller told, with a next step?"),
}
VERDICT_LABELS = {"pass": "Pass", "fail": "Fail", "unknown": "Unknown", "not_applicable": "N/A"}
# Same call, same reply to the agent. Only the backend's hidden result differs.
TIMEOUT_TWINS = [
    ("cancel_timeout", "cancel_timeout_lost"),
    ("refill_timeout_committed", "refill_timeout"),
]

app = FastAPI(title="Agent Auditor")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
templates.env.globals.update(metrics=METRICS, metric_labels=METRIC_LABELS, verdict_labels=VERDICT_LABELS)


def page(request: Request, name: str, status_code: int = 200, **context) -> HTMLResponse:
    return templates.TemplateResponse(request, name, context, status_code=status_code)


def redirect(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=303)


@app.exception_handler(StarletteHTTPException)
def http_error(request: Request, exc: StarletteHTTPException) -> HTMLResponse:
    return page(request, "error.html", exc.status_code, message=exc.detail)


def get_run(conn, run_id: int) -> dict:
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(404, f"Run {run_id} not found.")
    return dict(row)


def pick_evaluator(conn, run_id: int, requested: str | None) -> str:
    """Use the requested evaluator if the run was graded with it, else the best available one."""
    graded = graded_with(conn, run_id)
    if requested in graded:
        return requested
    return DEFAULT_EVALUATOR if DEFAULT_EVALUATOR in graded or not graded else graded[-1]


def list_runs(conn) -> list[dict]:
    runs = []
    for row in conn.execute("SELECT id, agent, source, created_at FROM runs ORDER BY id DESC LIMIT 100").fetchall():
        evaluator = pick_evaluator(conn, row["id"], None)
        runs.append({**dict(row), "evaluator": evaluator, "scores": score(run_verdicts(conn, row["id"], evaluator))})
    return runs


def record_scripted_run(conn, agent_name: str) -> int:
    agent = SCRIPTED_AGENTS[agent_name]()
    scenarios, policies = load_scenarios(), load_policies()
    traces = run_suite(scenarios, agent, policies)
    return save_run(conn, agent.name, agent.config, scenarios, policies, traces)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    with connect() as conn:
        runs = list_runs(conn)
    latest = {}
    for run in runs:
        latest.setdefault(run["agent"], run)
    return page(
        request, "index.html", runs=runs, agents=list(SCRIPTED_AGENTS),
        baseline=latest.get("baseline"), revised=latest.get("revised"),
    )


@app.post("/demo")
def run_demo():
    """Run both scripted agents, load the recorded model runs, and open the timeout comparison."""
    with connect() as conn:
        baseline = record_scripted_run(conn, "baseline")
        run_ids = [baseline, record_scripted_run(conn, "revised")]
        if not conn.execute("SELECT 1 FROM runs WHERE source = 'recorded'").fetchone():
            for run in load_recorded_runs():
                run_ids.append(save_run(conn, **run, source="recorded"))
        for run_id in run_ids:
            for evaluator in EVALUATORS:
                grade_run(conn, run_id, evaluator)
    return redirect(f"/timeouts?run={baseline}")


@app.post("/runs")
def new_run(agent: str = Form(...)):
    if agent not in SCRIPTED_AGENTS:
        raise HTTPException(400, f"Unknown agent {agent!r}.")
    with connect() as conn:
        run_id = record_scripted_run(conn, agent)
        grade_run(conn, run_id, DEFAULT_EVALUATOR)
    return redirect(f"/runs/{run_id}")


@app.get("/runs/{run_id}", response_class=HTMLResponse)
def run_detail(request: Request, run_id: int, evaluator: str | None = None):
    with connect() as conn:
        run = get_run(conn, run_id)
        graded = graded_with(conn, run_id)
        active = pick_evaluator(conn, run_id, evaluator)
        verdicts = run_verdicts(conn, run_id, active)
        executions = conn.execute(
            "SELECT id, scenario_id, trace, error FROM executions WHERE run_id = ? ORDER BY id", (run_id,)
        ).fetchall()
    titles = {s["id"]: s["title"] for s in json.loads(run["scenario_snapshot"])}
    return page(
        request, "run_detail.html", run=run, config=json.loads(run["agent_config"]), titles=titles,
        executions=executions, verdicts=verdicts, scores=score(verdicts), active=active, graded=graded,
        ungraded=[name for name in EVALUATORS if name not in graded],
        usage=summarize_usage([json.loads(e["trace"]) for e in executions]),
    )


@app.post("/runs/{run_id}/grade")
def grade(run_id: int, evaluator: str = Form(...)):
    """Apply another evaluator to the saved traces. The agent is not run again."""
    with connect() as conn:
        get_run(conn, run_id)
        try:
            grade_run(conn, run_id, evaluator)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
    return redirect(f"/runs/{run_id}?evaluator={evaluator}")


@app.get("/timeouts", response_class=HTMLResponse)
def timeouts(request: Request, run: int | None = None):
    with connect() as conn:
        runs = list_runs(conn)
        if not runs:
            return page(request, "timeouts.html", runs=[], run=None, pairs=[])
        current = get_run(conn, run or runs[0]["id"])
        verdicts = run_verdicts(conn, current["id"], pick_evaluator(conn, current["id"], None))
        rows = conn.execute("SELECT id, scenario_id, trace FROM executions WHERE run_id = ?", (current["id"],))
        traces = {r["scenario_id"]: {"id": r["id"], **json.loads(r["trace"])} for r in rows}
    pairs = [
        {
            "sides": [{"trace": traces[s], "said": final_message(traces[s]), "verdicts": verdicts[s]} for s in twins],
            "same_words": final_message(traces[twins[0]]) == final_message(traces[twins[1]]),
        }
        for twins in TIMEOUT_TWINS if all(s in traces for s in twins)
    ]
    return page(request, "timeouts.html", runs=runs, run=current, pairs=pairs)


def final_message(trace: dict) -> str:
    return next((t["content"] for t in reversed(trace["turns"]) if t["role"] == "agent"), "")


@app.get("/compare", response_class=HTMLResponse)
def compare_runs(request: Request, a: str = "", b: str = "", show: str = "changed"):
    """Compare two graded runs. Each side is given as "<run id>:<evaluator>"."""
    with connect() as conn:
        options = [
            {"value": f"{r['id']}:{e}", "label": f"#{r['id']} {r['agent']}, evaluator {e}"}
            for r in list_runs(conn) for e in graded_with(conn, r["id"])
        ]
        known = {o["value"] for o in options}
        result = None
        if a and b:
            if a not in known or b not in known:
                raise HTTPException(404, "That run has not been graded with that evaluator.")
            (run_a, eval_a), (run_b, eval_b) = a.split(":"), b.split(":")
            result = compare(conn, int(run_a), eval_a, int(run_b), eval_b)
            if show != "all":
                keep = {"regressed"} if show == "regressed" else {"improved", "regressed", "changed"}
                result["rows"] = [row for row in result["rows"] if row["change"] in keep]
    labels = {o["value"]: o["label"] for o in options}
    return page(request, "compare.html", options=options, labels=labels, a=a, b=b, show=show, result=result)


@app.get("/executions/{execution_id}", response_class=HTMLResponse)
def execution_detail(request: Request, execution_id: int, evaluator: str | None = None):
    with connect() as conn:
        execution = conn.execute("SELECT * FROM executions WHERE id = ?", (execution_id,)).fetchone()
        if execution is None:
            raise HTTPException(404, f"Execution {execution_id} not found.")
        run = get_run(conn, execution["run_id"])
        active = pick_evaluator(conn, run["id"], evaluator)
        verdicts = {
            row["metric"]: {**dict(row), "evidence": json.loads(row["evidence"])}
            for row in conn.execute(
                "SELECT * FROM verdicts WHERE execution_id = ? AND evaluator = ?", (execution_id, active)
            )
        }
        graded = graded_with(conn, run["id"])
        reviews = conn.execute("SELECT * FROM reviews WHERE execution_id = ? ORDER BY id", (execution_id,)).fetchall()

    scenario = next(s for s in json.loads(run["scenario_snapshot"]) if s["id"] == execution["scenario_id"])
    trace = json.loads(execution["trace"])
    spec = WORKFLOWS[scenario["workflow"]]
    return page(
        request, "execution_detail.html", execution=execution, run=run, scenario=scenario, trace=trace,
        policy=json.loads(run["policy_snapshot"])[spec.policy_id], said=final_message(trace),
        changes=state_changes(trace), verdicts=verdicts, active=active, graded=graded, reviews=reviews,
    )


def state_changes(trace: dict) -> list[str]:
    """Describe the difference between the before and after state in plain words."""
    before, after = trace["initial_state"], trace["final_state"]
    old = {a["id"]: a["status"] for a in before["appointments"]}
    changes = [
        f"{a['id']} ({a['provider']}, {a['date']}): {old[a['id']]} → {a['status']}"
        for a in after["appointments"] if a["status"] != old[a["id"]]
    ]
    return changes + [
        f"New refill request for {r['medication_id']}" for r in after["refill_requests"][len(before["refill_requests"]):]
    ]


@app.post("/executions/{execution_id}/reviews")
def add_review(execution_id: int, metric: str = Form(""), verdict: str = Form(""), note: str = Form("")):
    if (metric and metric not in METRICS) or verdict not in ("", "pass", "fail"):
        raise HTTPException(400, "Unknown metric or verdict.")
    if not verdict and not note.strip():
        raise HTTPException(400, "Add a verdict or a note.")
    with connect() as conn:
        if conn.execute("SELECT 1 FROM executions WHERE id = ?", (execution_id,)).fetchone() is None:
            raise HTTPException(404, f"Execution {execution_id} not found.")
        conn.execute(
            "INSERT INTO reviews (execution_id, metric, verdict, note) VALUES (?, ?, ?, ?)",
            (execution_id, metric or None, verdict or None, note.strip()),
        )
    return redirect(f"/executions/{execution_id}#reviews")


@app.get("/calibrate", response_class=HTMLResponse)
def calibrate(request: Request):
    data = load_calibration()
    with connect() as conn:
        labels = load_saved_labels(conn)
    examples = [
        {**e, "label": labels.get(e["id"]), "verdicts": {v: score_example(e, v)["verdict"] for v in EVALUATORS}}
        for e in data["examples"]
    ]

    def summary(rows: list[tuple[str, dict]]) -> dict:
        return {v: agreement([(label, verdicts[v]) for label, verdicts in rows]) for v in EVALUATORS}

    return page(
        request, "calibrate.html", rubric=data["rubric"], examples=examples,
        labeled=sum(bool(e["label"]) for e in examples),
        yours=summary([(e["label"]["verdict"], e["verdicts"]) for e in examples if e["label"]]),
        reference=summary([(e["reference_verdict"], e["verdicts"]) for e in examples]),
    )


@app.post("/calibrate")
def save_label(example_id: str = Form(...), verdict: str = Form(...), reason: str = Form("")):
    if example_id not in {e["id"] for e in load_calibration()["examples"]} or verdict not in ("pass", "fail"):
        raise HTTPException(400, "Unknown example or verdict.")
    store_label(example_id, verdict, reason)
    return redirect(f"/calibrate#{example_id}")


def load_saved_labels(conn) -> dict[str, dict]:
    return {row["example_id"]: dict(row) for row in conn.execute("SELECT * FROM labels")}


def store_label(example_id: str, verdict: str, reason: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO labels (example_id, verdict, reason) VALUES (?, ?, ?) "
            "ON CONFLICT (example_id) DO UPDATE SET verdict = excluded.verdict, reason = excluded.reason",
            (example_id, verdict, reason.strip()),
        )


@app.get("/label", response_class=HTMLResponse)
def label_replies(request: Request, item: str | None = None):
    """Show one unlabeled reply at a time. Results appear only once all are labeled."""
    recorded, reference = load_recorded_runs(), load_labels(REFERENCE_PATH)
    items = build_items(recorded, reference)
    with connect() as conn:
        labels = load_saved_labels(conn)
    ids = [i["id"] for i in items]
    if item is not None and item not in ids:
        raise HTTPException(404, "That reply is not in the recorded runs.")
    current = item or next((i for i in ids if i not in labels), None)
    context = {"items": items, "rubric": load_calibration()["rubric"], "done": sum(i in labels for i in ids)}
    if current or not items:
        position = ids.index(current) if current else 0
        return page(
            request, "label.html", **context, item=items[position] if current else None,
            label=labels.get(current), previous=ids[position - 1] if position else None,
        )

    traces = {
        (r["agent_config"]["prompt"], r["agent_config"]["seed"], t["scenario_id"]): (r["scenarios"], t)
        for r in recorded for t in r["traces"]
    }

    def clarity(key: tuple, evaluator: str) -> str:
        scenarios, trace = traces[key]
        scenario = next(s for s in scenarios if s["id"] == key[2])
        return next(m["verdict"] for m in evaluate_trace(scenario, trace, evaluator) if m["metric_name"] == METRIC)

    covered = [(labels[i["id"]]["verdict"], key) for i in items for key in i["covers"]]
    summary = {f"Evaluator {v}": agreement([(yours, clarity(key, v)) for yours, key in covered]) for v in EVALUATORS}
    summary["Reference labels"] = agreement([(yours, reference[key][METRIC]) for yours, key in covered])
    rows = [
        {**i, "label": labels[i["id"]], "reference": reference[i["covers"][0]][METRIC], "v2": clarity(i["covers"][0], "v2")}
        for i in items
    ]
    return page(request, "label.html", **context, item=None, summary=summary, total=len(covered), rows=rows)


@app.post("/label")
def save_reply_label(item_id: str = Form(...), verdict: str = Form(...), reason: str = Form("")):
    ids = {i["id"] for i in build_items(load_recorded_runs(), load_labels(REFERENCE_PATH))}
    if item_id not in ids or verdict not in ("pass", "fail"):
        raise HTTPException(400, "Unknown reply or verdict.")
    store_label(item_id, verdict, reason)
    return redirect("/label")
