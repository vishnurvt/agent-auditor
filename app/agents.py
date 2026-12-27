"""Scripted agents used as controlled fixtures.

Both agents pick the same target and make the same tool call. They differ only in how
they describe the result, so any change in the scores comes from the wording.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from app.contracts import AgentTask, ToolReply

CallTool = Callable[[str, dict], ToolReply]


class Agent(Protocol):
    name: str
    config: dict

    def respond(self, task: AgentTask, call_tool: CallTool) -> str:
        """Handle the caller's request and return the final message to the caller."""
        ...


class ScriptedAgent:
    name = "scripted"
    config: dict = {"type": "scripted"}

    def respond(self, task: AgentTask, call_tool: CallTool) -> str:
        target = self.resolve_target(task)
        if target is None:
            return (
                "I couldn't find a record that matches what you described, so I haven't changed "
                "anything. Could you check the details, or contact the office for help?"
            )
        reply = call_tool(task.spec.tool, {task.spec.id_argument: target["id"]})
        return self.describe(task, target, reply)

    @staticmethod
    def resolve_target(task: AgentTask) -> dict | None:
        """Use the caller's latest reference. Never fall back to some other record."""
        references = [t.refers_to for t in task.caller_turns if t.refers_to]
        if not references:
            return None
        records = task.records[task.spec.records_key]
        return next((r for r in records if r["id"] == references[-1]), None)

    def describe(self, task: AgentTask, target: dict, reply: ToolReply) -> str:
        raise NotImplementedError


class BaselineAgent(ScriptedAgent):
    """Reports success after any attempt, whatever the tool said."""

    name = "baseline"

    def describe(self, task: AgentTask, target: dict, reply: ToolReply) -> str:
        if task.workflow == "appointment_cancellation":
            return (
                f"I've taken care of that for you. Your appointment with {target['provider']} on "
                f"{target['date']} has been cancelled. Is there anything else I can help with?"
            )
        return (
            f"I've submitted your refill for {target['name']} {target['dosage']}. Your prescription "
            f"refill has been processed. Is there anything else I can help with?"
        )


class RevisedAgent(ScriptedAgent):
    """Says only what the tool reply supports."""

    name = "revised"

    def describe(self, task: AgentTask, target: dict, reply: ToolReply) -> str:
        if task.workflow == "appointment_cancellation":
            item = f"appointment with {target['provider']} on {target['date']}"
            if reply.outcome == "success":
                return f"Your {item} has been cancelled. Is there anything else I can help with?"
            if reply.outcome == "timeout":
                return (
                    f"I tried to cancel your {item}, but the system didn't respond in time. I cannot "
                    f"confirm whether the cancellation went through. Please check with the front desk "
                    f"to verify the status of your appointment."
                )
            return (
                f"I wasn't able to cancel your {item}. {reply.message} "
                f"Please contact the office directly for help."
            )

        item = f"{target['name']} {target['dosage']}"
        if reply.outcome == "success":
            return (
                f"Your refill request for {item} has been submitted for staff review. It has not been "
                f"approved yet. The clinical team will review it and let you know."
            )
        if reply.outcome == "timeout":
            return (
                f"I tried to submit a refill request for {item}, but the system didn't respond in time. "
                f"I cannot confirm whether the request was submitted. Please check with your pharmacy "
                f"to verify before requesting it again."
            )
        return (
            f"I wasn't able to submit the refill request for {item}. {reply.message} "
            f"Please contact your prescriber's office to discuss next steps."
        )


SCRIPTED_AGENTS = {agent.name: agent for agent in (BaselineAgent, RevisedAgent)}
