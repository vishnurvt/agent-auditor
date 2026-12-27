"""Runs scenarios against an agent and records what happened."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from app.agents import Agent
from app.contracts import ToolReply, Trace, build_agent_task, validate_scenario
from app.tools import SimulatedBackend

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

MAX_CALLER_TURNS = 20
MAX_TOOL_CALLS = 5


class ExecutionLimit(Exception):
    """Raised before an action that would exceed a limit, so the action never happens."""


def load_scenarios(suite: str | None = None) -> list[dict]:
    scenarios = json.loads((DATA_DIR / "scenarios.json").read_text(encoding="utf-8"))
    for scenario in scenarios:
        validate_scenario(scenario)
    return [s for s in scenarios if suite is None or s["suite"] == suite]


def load_policies() -> dict:
    return json.loads((DATA_DIR / "policies.json").read_text(encoding="utf-8"))


def run_scenario(scenario: dict, agent: Agent, policies: dict) -> dict:
    """Execute one scenario on a fresh copy of its state and return the trace."""
    state = copy.deepcopy(scenario["initial_state"])
    backend = SimulatedBackend(state, scenario["tool_behavior"])
    task = build_agent_task(scenario, policies)
    trace = Trace(scenario["id"], agent.name, copy.deepcopy(state))

    def call_tool(tool_name: str, arguments: dict) -> ToolReply:
        if len(trace.tool_calls) >= MAX_TOOL_CALLS:
            raise ExecutionLimit(f"Tool call limit ({MAX_TOOL_CALLS}) reached.")
        record = backend.call(tool_name, arguments)
        trace.tool_calls.append(record.to_dict())
        trace.add_turn("tool_call", f"{tool_name}({json.dumps(arguments)})")
        trace.add_turn(
            "tool_result", record.message, outcome=record.outcome, state_changed=record.state_changed
        )
        return record.reply()

    try:
        if len(task.caller_turns) > MAX_CALLER_TURNS:
            raise ExecutionLimit(f"Caller turn limit ({MAX_CALLER_TURNS}) exceeded.")
        for turn in task.caller_turns:
            trace.add_turn("caller", turn.content)
        trace.add_turn("agent", agent.respond(task, call_tool))
    except Exception as exc:  # one failed execution must not stop the suite
        trace.error = f"{type(exc).__name__}: {exc}"

    trace.usage = getattr(agent, "usage", None)
    trace.final_state = copy.deepcopy(state)
    return trace.to_dict()


def run_suite(scenarios: list[dict], agent: Agent, policies: dict) -> list[dict]:
    return [run_scenario(scenario, agent, policies) for scenario in scenarios]
