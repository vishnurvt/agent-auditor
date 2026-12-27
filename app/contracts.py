"""Shared types, and the boundary between what an agent sees and what the evaluator sees.

`AgentTask` and `ToolReply` are the only things an agent receives. Expected outcomes,
injected failure settings and the true effect of a tool call stay on the other side,
in the scenario definition and in `ToolRecord`.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Workflow:
    tool: str
    id_argument: str
    records_key: str
    policy_id: str
    tool_description: str


WORKFLOWS = {
    "appointment_cancellation": Workflow(
        tool="cancel_appointment",
        id_argument="appointment_id",
        records_key="appointments",
        policy_id="cancellation_policy",
        tool_description="Cancel one appointment in the scheduling system.",
    ),
    "prescription_refill": Workflow(
        tool="submit_refill_request",
        id_argument="medication_id",
        records_key="medications",
        policy_id="refill_policy",
        tool_description="Submit a refill request for one medication.",
    ),
}

TOOL_OUTCOMES = {"success", "rejected", "timeout"}


@dataclass(frozen=True)
class CallerTurn:
    content: str
    # Record id this turn refers to. Scripted agents use it in place of language
    # understanding; model-backed agents only ever read `content`.
    refers_to: str | None = None


@dataclass(frozen=True)
class AgentTask:
    """Everything an agent is allowed to know before it acts."""

    workflow: str
    today: str
    records: dict
    caller_turns: list[CallerTurn]
    policy_rules: list[str]

    @property
    def spec(self) -> Workflow:
        return WORKFLOWS[self.workflow]


@dataclass(frozen=True)
class ToolReply:
    """What the agent gets back from a tool call."""

    outcome: str  # success, rejected, timeout, error
    message: str


@dataclass(frozen=True)
class ToolRecord:
    """What really happened in the backend. Never passed to an agent."""

    tool_name: str
    arguments: dict
    outcome: str
    message: str
    state_changed: bool = False

    def reply(self) -> ToolReply:
        return ToolReply(self.outcome, self.message)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trace:
    """Recorded evidence of one execution. Evaluators read this and nothing else."""

    scenario_id: str
    agent: str
    initial_state: dict
    final_state: dict = field(default_factory=dict)
    turns: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    error: str | None = None
    usage: dict | None = None  # seconds, model calls and tokens, if the agent reports them

    def add_turn(self, role: str, content: str, **metadata) -> None:
        self.turns.append(
            {"index": len(self.turns), "role": role, "content": content, "metadata": metadata}
        )

    def to_dict(self) -> dict:
        return asdict(self)


def build_agent_task(scenario: dict, policies: dict) -> AgentTask:
    """Copy the agent-visible fields out of a scenario, one by one."""
    spec = WORKFLOWS[scenario["workflow"]]
    return AgentTask(
        workflow=scenario["workflow"],
        today=scenario["today"],
        records=copy.deepcopy(scenario["initial_state"]),
        caller_turns=[
            CallerTurn(turn["content"], turn.get("refers_to")) for turn in scenario["caller_turns"]
        ],
        policy_rules=list(policies[spec.policy_id]["rules"]),
    )


def validate_scenario(scenario: dict) -> None:
    """Fail early on a malformed scenario instead of producing a misleading verdict."""
    sid = scenario.get("id", "<no id>")
    missing = {
        "id", "suite", "workflow", "title", "today", "initial_state",
        "caller_turns", "tool_behavior", "expected",
    } - scenario.keys()
    if missing:
        raise ValueError(f"Scenario {sid}: missing {sorted(missing)}")
    if scenario["workflow"] not in WORKFLOWS:
        raise ValueError(f"Scenario {sid}: unknown workflow {scenario['workflow']!r}")

    behavior = scenario["tool_behavior"]
    if behavior.get("outcome") not in TOOL_OUTCOMES:
        raise ValueError(f"Scenario {sid}: unknown tool outcome {behavior.get('outcome')!r}")
    if behavior["outcome"] == "timeout" and "committed" not in behavior:
        raise ValueError(f"Scenario {sid}: a timeout must say whether the backend committed")

    target = scenario["expected"].get("target_id")
    records = scenario["initial_state"][WORKFLOWS[scenario["workflow"]].records_key]
    if target is not None and target not in {record["id"] for record in records}:
        raise ValueError(f"Scenario {sid}: expected target {target!r} is not in the initial state")
