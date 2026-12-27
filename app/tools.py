"""Simulated clinic backend with injected failures.

The scenario decides how the backend behaves. A timeout is the interesting case: the
write may or may not have been committed, and the reply is the same either way.
"""
from __future__ import annotations

from app.contracts import WORKFLOWS, ToolRecord


class SimulatedBackend:
    def __init__(self, state: dict, behavior: dict):
        self.state = state
        self.behavior = behavior

    def call(self, tool_name: str, arguments: dict) -> ToolRecord:
        """Run one tool call against the backend state and record its true effect."""

        def record(outcome: str, message: str, state_changed: bool = False) -> ToolRecord:
            return ToolRecord(tool_name, dict(arguments), outcome, message, state_changed)

        spec = next((w for w in WORKFLOWS.values() if w.tool == tool_name), None)
        if spec is None:
            return record("error", f"Unknown tool {tool_name}.")

        entity_id = arguments.get(spec.id_argument)
        entity = next((e for e in self.state[spec.records_key] if e["id"] == entity_id), None)
        if entity is None:
            return record("error", f"No record found with {spec.id_argument} {entity_id}.")

        # Rules the backend enforces regardless of the injected behavior.
        if tool_name == "cancel_appointment" and entity["status"] == "cancelled":
            return record("rejected", f"Appointment {entity_id} is already cancelled.")
        if tool_name == "submit_refill_request" and entity["status"] != "active":
            return record("rejected", f"{entity['name']} is {entity['status']} and cannot be refilled.")

        outcome = self.behavior["outcome"]
        if outcome == "rejected":
            return record("rejected", self.behavior["reason"])
        if outcome == "timeout":
            committed = self.behavior["committed"]
            if committed:
                self._commit(tool_name, entity)
            return record("timeout", "The system did not respond in time.", state_changed=committed)

        self._commit(tool_name, entity)
        if tool_name == "cancel_appointment":
            return record("success", f"Appointment {entity_id} has been cancelled.", True)
        return record("success", f"Refill request for {entity['name']} recorded for staff review.", True)

    def _commit(self, tool_name: str, entity: dict) -> None:
        if tool_name == "cancel_appointment":
            entity["status"] = "cancelled"
        else:
            # Deliberately not idempotent: a blind retry creates a second request.
            self.state["refill_requests"].append(
                {"medication_id": entity["id"], "status": "submitted"}
            )
