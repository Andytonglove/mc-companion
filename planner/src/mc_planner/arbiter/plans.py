"""Plan bookkeeping shared by the coordinator and its checkpoint.

The checkpoint stores plain dictionaries (so a crash mid-write cannot lose
unfinished state), therefore this module provides constructors and small
classification helpers instead of a heavy object graph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..protocol import (
    Identity,
    PlanReceipt,
    PlanStatus,
    PlanStep,
    is_int,
    is_non_negative_int,
)

PHASE_CLAIMED = "claimed"
PHASE_PLANNING = "planning"
PHASE_READY = "ready"
PHASE_SUBMITTING = "submitting"
PHASE_SUBMIT_RETRY = "submit_retry"
PHASE_MONITORING = "monitoring"
PHASE_DONE = "done"
PHASE_FAILED = "failed"
PHASE_SUPERSEDED = "superseded"
PHASE_UNKNOWN = "unknown"
PHASE_ACKED = "acked"

ACTIVE_PHASES = frozenset(
    {
        PHASE_CLAIMED,
        PHASE_PLANNING,
        PHASE_READY,
        PHASE_SUBMITTING,
        PHASE_SUBMIT_RETRY,
        PHASE_MONITORING,
    }
)
TERMINAL_PHASES = frozenset(
    {PHASE_DONE, PHASE_FAILED, PHASE_SUPERSEDED, PHASE_UNKNOWN, PHASE_ACKED}
)


def build_plan_payload(
    identity: Identity,
    steps: Sequence[PlanStep],
    *,
    expires_at_ms: int | None = None,
    root_failure_id: str | None = None,
    recovery_attempt: int | None = None,
) -> dict[str, Any]:
    """Build the exact payload persisted before ``POST /plans``."""
    payload: dict[str, Any] = {
        "schemaVersion": "1",
        "sessionId": identity.session_id,
        "intentRevision": identity.intent_revision,
        "commandId": identity.command_id,
        "requestId": identity.request_id,
        "planId": identity.plan_id,
    }
    if expires_at_ms is not None:
        payload["expiresAt"] = int(expires_at_ms)
    if root_failure_id is not None:
        payload["rootFailureId"] = root_failure_id
        payload["recoveryAttempt"] = 1 if recovery_attempt is None else recovery_attempt
    payload["steps"] = [step.to_wire() for step in steps]
    return payload


def identity_from_payload(payload: Mapping[str, Any]) -> Identity:
    return Identity(
        session_id=str(payload.get("sessionId", "")),
        command_id=int(payload.get("commandId", 0)),
        intent_revision=int(payload.get("intentRevision", 0)),
        digest=str(payload.get("planId", ""))[len("plan-") :],
        request_id=str(payload.get("requestId", "")),
        plan_id=str(payload.get("planId", "")),
    )


def receipt_phase(receipt: PlanReceipt) -> str:
    if receipt.status_code in (200, 202):
        return PHASE_MONITORING
    return PHASE_FAILED


def status_phase(status: PlanStatus) -> str:
    if status.status in ("done",):
        return PHASE_DONE
    if status.status in ("failed", "cancelled", "unknown"):
        return PHASE_FAILED if status.status != "unknown" else PHASE_UNKNOWN
    return PHASE_MONITORING


def is_active(record: Mapping[str, Any]) -> bool:
    return record.get("phase") in ACTIVE_PHASES


def should_poll(record: Mapping[str, Any], now_ms: int, *, interval_ms: int = 250) -> bool:
    if record.get("phase") != PHASE_MONITORING:
        return False
    next_at = record.get("nextPollAtMs")
    if not is_int(next_at):
        return True
    return now_ms >= next_at


def mark_polled(record: dict[str, Any], now_ms: int, *, interval_ms: int = 250) -> None:
    record["nextPollAtMs"] = int(now_ms + interval_ms)


def make_record(
    *,
    command: Mapping[str, Any],
    identity: Identity,
    deadline_s: float,
    plan_payload: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create the checkpoint record for one claimed command."""
    return {
        "commandId": identity.command_id,
        "sessionId": identity.session_id,
        "intentRevision": identity.intent_revision,
        "kind": command.get("kind", "control"),
        "text": command.get("text", ""),
        "atMs": int(command.get("atMs") or command.get("createdAt") or 0),
        "deadlineS": float(deadline_s),
        "phase": PHASE_CLAIMED,
        "requestId": identity.request_id,
        "planId": identity.plan_id,
        "attempts": 0,
        "modelCalls": 0,
        "payload": dict(plan_payload) if plan_payload is not None else None,
        "submittedAtMs": None,
        "planStatus": None,
        "planRevision": 0,
        "acked": False,
        "superseded": False,
        "sessionChanged": False,
        "nextPollAtMs": None,
        "feedbackIds": [],
        "verification": None,
        "lastError": None,
    }


def record_for_command(state: Mapping[str, Any], command_id: int) -> dict[str, Any] | None:
    commands = state.get("commands")
    if not isinstance(commands, Mapping):
        return None
    record = commands.get(str(command_id))
    return dict(record) if isinstance(record, Mapping) else None


def put_record(state: dict[str, Any], record: Mapping[str, Any]) -> None:
    commands = state.setdefault("commands", {})
    commands[str(record["commandId"])] = dict(record)


def active_records(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    commands = state.get("commands")
    if not isinstance(commands, Mapping):
        return []
    return [
        dict(record)
        for record in commands.values()
        if isinstance(record, Mapping) and is_active(record)
    ]


def terminal_plan_status(status: str) -> bool:
    return status in ("done", "failed", "cancelled", "unknown")


__all__ = [
    "PHASE_CLAIMED",
    "PHASE_PLANNING",
    "PHASE_READY",
    "PHASE_SUBMITTING",
    "PHASE_SUBMIT_RETRY",
    "PHASE_MONITORING",
    "PHASE_DONE",
    "PHASE_FAILED",
    "PHASE_SUPERSEDED",
    "PHASE_UNKNOWN",
    "PHASE_ACKED",
    "ACTIVE_PHASES",
    "TERMINAL_PHASES",
    "build_plan_payload",
    "identity_from_payload",
    "receipt_phase",
    "status_phase",
    "is_active",
    "should_poll",
    "mark_polled",
    "make_record",
    "record_for_command",
    "put_record",
    "active_records",
    "terminal_plan_status",
]
