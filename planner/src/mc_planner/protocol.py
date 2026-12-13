"""Bridge protocol v1: identities, wire types, skill catalogue and validation.

Everything in this module is derived from ``AGENT_REPRODUCTION_SPEC.md``
sections 4, 6, 7 and 8 plus ``schemas/bridge/v1/*.json`` and
``schemas/bridge/v1/cases.json``.  The Node executor remains the final
authority: the Python pre-check exists to avoid spending a model call on a plan
that cannot be accepted, not to replace the executor validator.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "1"
MAX_PLAN_STEPS = 4
MAX_ID_LEN = 200
MAX_REASON_LEN = 200
MAX_SESSION_LEN = 200

TASK_STATUSES = (
    "success",
    "failed",
    "preempted",
    "timeout",
    "unavailable",
    "cancelled",
)
STEP_STATUSES = ("pending", "running") + TASK_STATUSES
PLAN_STATUSES = ("accepted", "running", "done", "failed", "cancelled", "unknown")
TERMINAL_PLAN_STATUSES = frozenset({"done", "failed", "cancelled", "unknown"})
EFFECT_STATES = ("known", "unknown")
COMMAND_KINDS = ("control", "chat", "query")
COMMAND_STATUSES = ("pending", "claimed", "done", "failed")
ACK_STATUSES = ("no_plan", "failed", "done")

DEFAULT_BRIDGE_URL = "http://127.0.0.1:8765"
DEFAULT_PLANNING_TIMEOUT_S = 10.0
MAX_PLANNING_TIMEOUT_S = 10.0
DEFAULT_POLL_MS = 200
MIN_POLL_MS = 10
MAX_POLL_MS = 1000
LONG_POLL_MAX_MS = 1000

_ITEM_RE = re.compile(r"^[a-z0-9_]{1,128}$")
_BLOCK_RE = _ITEM_RE


# ---------------------------------------------------------------------------
# Small predicates
# ---------------------------------------------------------------------------


def is_int(value: Any) -> bool:
    """True for real integers, excluding ``bool`` (which is an ``int``)."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_number(value: Any) -> bool:
    """True for finite ints/floats, excluding ``bool`` and NaN/Infinity."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def is_non_negative_int(value: Any) -> bool:
    return is_int(value) and value >= 0


def _short(text: str, limit: int = 120) -> str:
    text = text.replace("\n", " ")
    return text if len(text) <= limit else text[: limit - 1] + "…"


# ---------------------------------------------------------------------------
# Stable identities (spec 8.2)
# ---------------------------------------------------------------------------


def digest_for(session_id: str, command_id: int, intent_revision: int) -> str:
    """Return the stable 24-hex identity digest for one claimed command.

    This is an identity digest, not a payload hash: the same session, command
    and intent revision must always map to the same request/plan ids, even
    across a planner restart.
    """
    raw = f"{session_id}:{command_id}:{intent_revision}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]


@dataclass(frozen=True)
class Identity:
    """Stable identities for one (sessionId, commandId, intentRevision)."""

    session_id: str
    command_id: int
    intent_revision: int
    digest: str
    request_id: str
    plan_id: str

    def task_id(self, index: int) -> str:
        return task_id_for(self.plan_id, index)


def identity_for(
    session_id: str, command_id: int, intent_revision: int
) -> Identity:
    if not isinstance(session_id, str) or not session_id:
        raise ProtocolError("sessionId must be a non-empty string")
    if not is_non_negative_int(command_id):
        raise ProtocolError("commandId must be a non-negative integer")
    if not is_non_negative_int(intent_revision):
        raise ProtocolError("intentRevision must be a non-negative integer")
    digest = digest_for(session_id, command_id, intent_revision)
    return Identity(
        session_id=session_id,
        command_id=command_id,
        intent_revision=intent_revision,
        digest=digest,
        request_id="request-" + digest,
        plan_id="plan-" + digest,
    )


def task_id_for(plan_id: str, index: int) -> str:
    if not is_non_negative_int(index):
        raise ProtocolError("step index must be a non-negative integer")
    return f"{plan_id}-s{index}"


def deadline_for(at_ms: int, planning_timeout_s: float) -> float:
    """Absolute epoch-seconds deadline: ``command.at/1000 + planning_timeout``.

    The deadline starts when the command was appended, not when the model call
    starts, and callers persist it so a restart never refreshes it.
    """
    if not is_number(at_ms):
        raise ProtocolError("command.at must be a finite epoch millisecond value")
    if not is_number(planning_timeout_s) or planning_timeout_s <= 0:
        raise ProtocolError("planning_timeout must be > 0 seconds")
    return at_ms / 1000.0 + float(planning_timeout_s)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ProtocolError(ValueError):
    """Raised when a bridge payload does not match the v1 contract."""


class DuplicateKeyError(ProtocolError):
    """Raised by :func:`loads_strict` when a JSON object repeats a key."""


class NonFiniteNumberError(ProtocolError):
    """Raised by :func:`loads_strict` for NaN/Infinity literals or values."""


# ---------------------------------------------------------------------------
# Strict JSON loading
# ---------------------------------------------------------------------------


def _reject_constant(token: str) -> Any:
    raise NonFiniteNumberError(f"non-finite JSON constant rejected: {token}")


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DuplicateKeyError(f"duplicate JSON key: {key}")
        out[key] = value
    return out


def _assert_finite(value: Any, path: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise NonFiniteNumberError(f"non-finite number at {path}")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")


def loads_strict(text: str) -> Any:
    """Parse JSON while rejecting duplicate keys and NaN/Infinity.

    Used for model output, replay files and checkpoint payload snippets where a
    tolerant parser would silently hide a protocol violation.
    """
    value = json.loads(
        text,
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=_reject_constant,
    )
    _assert_finite(value)
    return value


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _first_int(obj: Mapping[str, Any], *names: str) -> int | None:
    for name in names:
        value = obj.get(name)
        if is_int(value):
            return value
    return None


@dataclass
class Command:
    """One trusted input record from the Node command log.

    ``command_id`` is read from ``id`` (executor ``CommandRecord``) or
    ``commandId`` (spec prose); both spellings exist across the documents.
    """

    command_id: int
    kind: str
    text: str
    sender: str
    session_id: str
    intent_revision: int
    at_ms: int
    status: str = "pending"
    handled_by_rule: bool = False
    request_id: str | None = None
    detail: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def read_only(self) -> bool:
        """Chat/query commands can never authorise a body plan (spec 6.2)."""
        return self.kind in ("chat", "query")

    @property
    def can_authorise_plan(self) -> bool:
        return self.kind == "control"

    @property
    def claimed(self) -> bool:
        return self.status != "pending" or self.request_id is not None

    @classmethod
    def from_wire(
        cls,
        obj: Mapping[str, Any],
        *,
        page_session_id: str | None = None,
        page_intent_revision: int | None = None,
    ) -> "Command":
        if not isinstance(obj, Mapping):
            raise ProtocolError("command record must be an object")
        command_id = _first_int(obj, "id", "commandId")
        if command_id is None or command_id < 0:
            raise ProtocolError("command record lacks a non-negative integer id")
        kind = obj.get("kind") or obj.get("type") or "control"
        if not isinstance(kind, str):
            raise ProtocolError("command kind must be a string")
        kind = {
            "plan": "control",
            "command": "control",
            "stop": "control",
            "read_only": "query",
            "say": "chat",
        }.get(kind, kind)
        if kind not in COMMAND_KINDS:
            raise ProtocolError(f"unknown command kind: {kind}")

        text = obj.get("text")
        if not isinstance(text, str):
            text = obj.get("message") if isinstance(obj.get("message"), str) else ""
        sender = obj.get("from") or obj.get("sender") or obj.get("username") or ""
        if not isinstance(sender, str):
            sender = str(sender)

        session_id = obj.get("sessionId") or page_session_id
        if not isinstance(session_id, str) or not session_id:
            raise ProtocolError("command record lacks sessionId")
        revision = obj.get("intentRevision")
        if not is_non_negative_int(revision):
            revision = page_intent_revision
        if not is_non_negative_int(revision):
            raise ProtocolError("command record lacks intentRevision")

        at_ms = _first_int(obj, "at", "createdAt", "ts", "created")
        if at_ms is None:
            raise ProtocolError("command record lacks createdAt/at epoch milliseconds")

        status = obj.get("status") or "pending"
        if status not in COMMAND_STATUSES:
            # Unknown future statuses are treated as claimed so we never steal.
            status = "claimed"
        handled_by_rule = bool(
            obj.get("handledByRule")
            or obj.get("ruleHandled")
            or obj.get("handledBy") == "rule"
        )
        request_id = obj.get("requestId")
        if not isinstance(request_id, str) or not request_id:
            request_id = None
        detail = obj.get("detail")
        if not isinstance(detail, str):
            detail = None
        return cls(
            command_id=command_id,
            kind=kind,
            text=text,
            sender=sender,
            session_id=session_id,
            intent_revision=int(revision),
            at_ms=int(at_ms),
            status=status,
            handled_by_rule=handled_by_rule,
            request_id=request_id,
            detail=detail,
            raw=dict(obj),
        )

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.command_id,
            "kind": self.kind,
            "text": self.text,
            "sessionId": self.session_id,
            "intentRevision": self.intent_revision,
            "createdAt": self.at_ms,
            "status": self.status,
        }
        if self.request_id is not None:
            out["requestId"] = self.request_id
        return out


@dataclass
class CommandPage:
    commands: list[Command]
    next_cursor: int
    gap: bool
    session_id: str
    intent_revision: int
    bridge_epoch: str | None = None

    @classmethod
    def from_wire(cls, obj: Mapping[str, Any]) -> "CommandPage":
        if not isinstance(obj, Mapping):
            raise ProtocolError("command page must be an object")
        session_id = obj.get("sessionId")
        if not isinstance(session_id, str) or not session_id:
            raise ProtocolError("command page lacks sessionId")
        revision = obj.get("intentRevision")
        if not is_non_negative_int(revision):
            raise ProtocolError("command page lacks intentRevision")
        raw_commands = obj.get("commands")
        if not isinstance(raw_commands, list):
            raise ProtocolError("command page lacks a commands array")
        commands = [
            Command.from_wire(
                item,
                page_session_id=session_id,
                page_intent_revision=int(revision),
            )
            for item in raw_commands
        ]
        next_cursor = obj.get("nextCursor")
        if not is_non_negative_int(next_cursor):
            # Fall back to the highest id we saw; never move backwards later.
            next_cursor = max((c.command_id + 1 for c in commands), default=0)
        gap = bool(obj.get("gap"))
        epoch = obj.get("bridgeEpoch")
        return cls(
            commands=commands,
            next_cursor=int(next_cursor),
            gap=gap,
            session_id=session_id,
            intent_revision=int(revision),
            bridge_epoch=epoch if isinstance(epoch, str) and epoch else None,
        )


# ---------------------------------------------------------------------------
# Plan requests
# ---------------------------------------------------------------------------


@dataclass
class PlanStep:
    task_id: str
    skill_id: str
    params: dict[str, Any] = field(default_factory=dict)
    timeout_ms: int | None = None
    reason: str | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "taskId": self.task_id,
            "skillId": self.skill_id,
            "params": dict(self.params),
        }
        if self.timeout_ms is not None:
            out["timeoutMs"] = self.timeout_ms
        if self.reason is not None:
            out["reason"] = self.reason
        return out


@dataclass
class PlanRequest:
    session_id: str
    intent_revision: int
    request_id: str
    plan_id: str
    steps: list[PlanStep]
    command_id: int | None = None
    expires_at: int | None = None
    root_failure_id: str | None = None
    recovery_attempt: int | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schemaVersion": SCHEMA_VERSION,
            "sessionId": self.session_id,
            "intentRevision": self.intent_revision,
        }
        if self.command_id is not None:
            out["commandId"] = self.command_id
        out["requestId"] = self.request_id
        out["planId"] = self.plan_id
        if self.expires_at is not None:
            out["expiresAt"] = self.expires_at
        if self.root_failure_id is not None:
            out["rootFailureId"] = self.root_failure_id
        if self.recovery_attempt is not None:
            out["recoveryAttempt"] = self.recovery_attempt
        out["steps"] = [step.to_wire() for step in self.steps]
        return out

    @classmethod
    def from_wire(cls, payload: Mapping[str, Any]) -> "PlanRequest":
        steps: list[PlanStep] = []
        raw_steps = payload.get("steps")
        if isinstance(raw_steps, list):
            for raw in raw_steps:
                if not isinstance(raw, Mapping):
                    raise ProtocolError("plan step must be an object")
                steps.append(
                    PlanStep(
                        task_id=raw.get("taskId", ""),
                        skill_id=raw.get("skillId", ""),
                        params=dict(raw.get("params") or {}),
                        timeout_ms=raw.get("timeoutMs"),
                        reason=raw.get("reason"),
                    )
                )
        return cls(
            session_id=payload.get("sessionId", ""),
            intent_revision=payload.get("intentRevision", 0),
            request_id=payload.get("requestId", ""),
            plan_id=payload.get("planId", ""),
            steps=steps,
            command_id=payload.get("commandId"),
            expires_at=payload.get("expiresAt"),
            root_failure_id=payload.get("rootFailureId"),
            recovery_attempt=payload.get("recoveryAttempt"),
        )


# ---------------------------------------------------------------------------
# Plan records / status
# ---------------------------------------------------------------------------


@dataclass
class StepResult:
    task_id: str
    skill_id: str
    status: str
    duration_ms: float
    effect_state: str | None = None
    reason: str | None = None
    cancel_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    plan_id: str | None = None
    step_index: int | None = None
    retry_safe: bool | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return self.status == "success"

    @classmethod
    def from_wire(cls, obj: Mapping[str, Any]) -> "StepResult":
        if not isinstance(obj, Mapping):
            raise ProtocolError("task result must be an object")
        for key in ("taskId", "skillId", "status", "durationMs"):
            if key not in obj:
                raise ProtocolError(f"task result lacks {key}")
        if obj["status"] not in TASK_STATUSES:
            raise ProtocolError(f"invalid task status: {obj['status']}")
        if not is_number(obj["durationMs"]) or obj["durationMs"] < 0:
            raise ProtocolError("durationMs must be a finite non-negative number")
        metrics = obj.get("metrics")
        data = obj.get("data")
        effect_state = obj.get("effectState")
        if effect_state is not None and effect_state not in EFFECT_STATES:
            raise ProtocolError("invalid effectState")
        retry_safe = obj.get("retrySafe")
        if retry_safe is not None and not isinstance(retry_safe, bool):
            retry_safe = None
        return cls(
            task_id=str(obj["taskId"]),
            skill_id=str(obj["skillId"]),
            status=str(obj["status"]),
            duration_ms=float(obj["durationMs"]),
            effect_state=effect_state,
            reason=obj.get("reason") if isinstance(obj.get("reason"), str) else None,
            cancel_reason=obj.get("cancelReason")
            if isinstance(obj.get("cancelReason"), str)
            else None,
            metrics=dict(metrics) if isinstance(metrics, Mapping) else {},
            data=dict(data) if isinstance(data, Mapping) else {},
            plan_id=obj.get("planId") if isinstance(obj.get("planId"), str) else None,
            step_index=obj.get("stepIndex") if is_int(obj.get("stepIndex")) else None,
            retry_safe=retry_safe,
            raw=dict(obj),
        )


@dataclass
class PlanStepStatus:
    task_id: str
    skill_id: str
    params: dict[str, Any]
    status: str
    original_params: dict[str, Any] | None = None
    result: StepResult | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, obj: Mapping[str, Any]) -> "PlanStepStatus":
        if not isinstance(obj, Mapping):
            raise ProtocolError("plan step record must be an object")
        for key in ("taskId", "skillId", "params", "status"):
            if key not in obj:
                raise ProtocolError(f"plan step record lacks {key}")
        if obj["status"] not in STEP_STATUSES:
            raise ProtocolError(f"invalid step status: {obj['status']}")
        params = obj["params"]
        if not isinstance(params, Mapping):
            raise ProtocolError("plan step params must be an object")
        original = obj.get("originalParams")
        result = obj.get("result")
        return cls(
            task_id=str(obj["taskId"]),
            skill_id=str(obj["skillId"]),
            params=dict(params),
            status=str(obj["status"]),
            original_params=dict(original) if isinstance(original, Mapping) else None,
            result=StepResult.from_wire(result) if isinstance(result, Mapping) else None,
            raw=dict(obj),
        )


@dataclass
class PlanStatus:
    plan_id: str
    status: str
    revision: int
    steps: list[PlanStepStatus]
    session_id: str | None = None
    intent_revision: int | None = None
    request_id: str | None = None
    command_id: int | None = None
    priority: int | None = None
    accepted_at: int | None = None
    updated_at: int | None = None
    expires_at: int | None = None
    root_failure_id: str | None = None
    recovery_attempt: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_PLAN_STATUSES

    @property
    def unknown(self) -> bool:
        return self.status == "unknown"

    @property
    def accepted_or_running(self) -> bool:
        return self.status in ("accepted", "running")

    @property
    def success(self) -> bool:
        return self.status == "done" and all(s.status == "success" for s in self.steps)

    def step(self, task_id: str) -> PlanStepStatus | None:
        for step in self.steps:
            if step.task_id == task_id:
                return step
        return None

    @classmethod
    def unknown_for(cls, plan_id: str) -> "PlanStatus":
        """The authoritative "no history" envelope (spec 6.1)."""
        return cls(plan_id=plan_id, status="unknown", revision=0, steps=[])

    @classmethod
    def from_wire(cls, obj: Mapping[str, Any]) -> "PlanStatus":
        if not isinstance(obj, Mapping):
            raise ProtocolError("plan record must be an object")
        if isinstance(obj.get("plan"), Mapping):
            obj = obj["plan"]  # tolerate the PlanAcceptEnvelope wrapper
        plan_id = obj.get("planId")
        if not isinstance(plan_id, str) or not plan_id:
            raise ProtocolError("plan record lacks planId")
        status = obj.get("status")
        if status not in PLAN_STATUSES:
            raise ProtocolError(f"invalid plan status: {status!r}")
        revision = obj.get("revision")
        if not is_non_negative_int(revision):
            raise ProtocolError("plan record lacks a non-negative revision")
        raw_steps = obj.get("steps")
        if not isinstance(raw_steps, list):
            raise ProtocolError("plan record lacks a steps array")
        steps = [PlanStepStatus.from_wire(item) for item in raw_steps]
        command_id = obj.get("commandId")
        priority = obj.get("priority")
        expires_at = obj.get("expiresAt")
        recovery = obj.get("recoveryAttempt")
        return cls(
            plan_id=plan_id,
            status=str(status),
            revision=int(revision),
            steps=steps,
            session_id=obj.get("sessionId")
            if isinstance(obj.get("sessionId"), str)
            else None,
            intent_revision=obj.get("intentRevision")
            if is_non_negative_int(obj.get("intentRevision"))
            else None,
            request_id=obj.get("requestId")
            if isinstance(obj.get("requestId"), str)
            else None,
            command_id=int(command_id) if is_non_negative_int(command_id) else None,
            priority=int(priority) if is_int(priority) and 0 <= priority <= 3 else None,
            accepted_at=obj.get("acceptedAt")
            if is_non_negative_int(obj.get("acceptedAt"))
            else None,
            updated_at=obj.get("updatedAt")
            if is_non_negative_int(obj.get("updatedAt"))
            else None,
            expires_at=int(expires_at) if is_non_negative_int(expires_at) else None,
            root_failure_id=obj.get("rootFailureId")
            if isinstance(obj.get("rootFailureId"), str)
            else None,
            recovery_attempt=int(recovery) if is_int(recovery) else None,
            raw=dict(obj),
        )


@dataclass
class PlanReceipt:
    """Result of ``POST /plans`` (202 new / 200 duplicate / 409 conflict)."""

    status_code: int
    plan: PlanStatus | None
    duplicate: bool
    enforced: dict[str, Any] | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        if self.status_code == 202:
            return "new"
        if self.status_code == 200:
            return "duplicate" if self.duplicate else "existing"
        return "rejected"

    @classmethod
    def from_response(cls, status_code: int, body: Mapping[str, Any]) -> "PlanReceipt":
        plan: PlanStatus | None = None
        record: Mapping[str, Any] = body if isinstance(body, Mapping) else {}
        if isinstance(record.get("plan"), Mapping):
            record = record["plan"]  # PlanAcceptEnvelope wrapper
        if isinstance(record.get("planId"), str):
            try:
                plan = PlanStatus.from_wire(record)
            except ProtocolError:
                plan = None
        enforced = body.get("enforced") if isinstance(body, Mapping) else None
        return cls(
            status_code=int(status_code),
            plan=plan,
            duplicate=bool(body.get("duplicate")) if isinstance(body, Mapping) else False,
            enforced=dict(enforced) if isinstance(enforced, Mapping) else None,
            raw=dict(body) if isinstance(body, Mapping) else {},
        )


@dataclass
class Ack:
    session_id: str
    intent_revision: int
    request_id: str
    status: str
    detail: str = ""

    def __post_init__(self) -> None:
        if self.status not in ACK_STATUSES:
            raise ProtocolError(f"invalid ack status: {self.status}")
        if len(self.detail) > 1000:
            self.detail = self.detail[:1000]

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "sessionId": self.session_id,
            "intentRevision": self.intent_revision,
            "requestId": self.request_id,
            "status": self.status,
        }
        if self.detail:
            out["detail"] = self.detail
        return out


# ---------------------------------------------------------------------------
# Skill catalogue (spec 7)
# ---------------------------------------------------------------------------

WOOD_TYPES = (
    "oak",
    "spruce",
    "birch",
    "jungle",
    "acacia",
    "dark_oak",
    "mangrove",
    "cherry",
    "pale_oak",
    "crimson",
    "warped",
    "bamboo",
)
LOG_ITEMS = frozenset(f"{wood}_log" for wood in WOOD_TYPES)
PLANK_ITEMS = frozenset(f"{wood}_planks" for wood in WOOD_TYPES)
LOG_GROUP = frozenset(LOG_ITEMS | {"logs"})
PLANK_GROUP = frozenset(PLANK_ITEMS | {"planks"})

_TOOL_MATERIALS = ("wooden", "stone", "iron", "diamond")
_TOOL_KINDS = ("sword", "pickaxe", "axe", "shovel", "hoe")
_BED_COLORS = (
    "white",
    "light_gray",
    "gray",
    "black",
    "brown",
    "red",
    "orange",
    "yellow",
    "lime",
    "green",
    "cyan",
    "light_blue",
    "blue",
    "purple",
    "magenta",
    "pink",
)
CRAFTABLE_ITEMS = frozenset(
    set(PLANK_ITEMS)
    | {f"{wood}_door" for wood in WOOD_TYPES}
    | {f"{color}_bed" for color in _BED_COLORS}
    | {
        "crafting_table",
        "stick",
        "torch",
        "chest",
        "furnace",
        "shield",
        "iron_door",
        "shears",
        "bucket",
        "bread",
        "flint_and_steel",
        "bow",
        "arrow",
    }
    | {f"{material}_{kind}" for material in _TOOL_MATERIALS for kind in _TOOL_KINDS}
    | {
        f"{material}_{piece}"
        for material in ("iron", "diamond")
        for piece in ("helmet", "chestplate", "leggings", "boots")
    }
)

MOB_WHITELIST = frozenset(
    {
        "blaze",
        "bogged",
        "breeze",
        "cave_spider",
        "creeper",
        "drowned",
        "elder_guardian",
        "ender_dragon",
        "endermite",
        "evoker",
        "ghast",
        "guardian",
        "hoglin",
        "husk",
        "magma_cube",
        "phantom",
        "piglin_brute",
        "pillager",
        "ravager",
        "shulker",
        "silverfish",
        "skeleton",
        "slime",
        "spider",
        "stray",
        "vex",
        "vindicator",
        "warden",
        "witch",
        "wither",
        "wither_skeleton",
        "zoglin",
        "zombie",
        "zombie_villager",
        # Explicitly huntable livestock (never targeted by generic target="hostile")
        "chicken",
        "cow",
        "pig",
        "sheep",
        "rabbit",
    }
)

PLACEABLE_BLOCKS = frozenset({"crafting_table"})
BUILD_MATERIALS = frozenset(
    {"oak_planks", "spruce_planks", "birch_planks", "cobblestone"}
)
BUILD_BLUEPRINTS = frozenset({"hut_5x5"})
EQUIP_SLOTS = ("hand", "off-hand", "head", "torso", "legs", "feet")


@dataclass(frozen=True)
class ParamRule:
    name: str
    kind: str  # int | float | item | block | enum | bool | str
    required: bool = False
    minimum: int | float | None = None
    maximum: int | float | None = None
    enum: tuple[str, ...] = ()
    note: str = ""


@dataclass(frozen=True)
class SkillSpec:
    skill_id: str
    title: str
    description: str
    params: tuple[ParamRule, ...] = ()
    rule: str = ""

    @property
    def param_names(self) -> tuple[str, ...]:
        return tuple(rule.name for rule in self.params)


SKILL_CATALOG: dict[str, SkillSpec] = {
    "follow": SkillSpec(
        skill_id="follow",
        title="跟随玩家",
        description="有限时间跟随主人；distance 米，durationMs 毫秒（默认600000）",
        params=(
            ParamRule("distance", "int", minimum=1, maximum=10, note="默认3"),
            ParamRule(
                "durationMs", "int", minimum=1000, maximum=3600000, note="默认600000"
            ),
        ),
    ),
    "go_to_host": SkillSpec(
        skill_id="go_to_host",
        title="靠近主人",
        description="导航到主人身边 range 米内（默认2）",
        params=(ParamRule("range", "int", minimum=1, maximum=8, note="默认2"),),
    ),
    "collect_blocks": SkillSpec(
        skill_id="collect_blocks",
        title="采集方块",
        description="采集指定方块并使掉落入包；block 必填，count 1..256，radius 4..128",
        params=(
            ParamRule("block", "block", required=True),
            ParamRule("count", "int", minimum=1, maximum=256, note="默认1"),
            ParamRule("radius", "int", minimum=4, maximum=128, note="默认32"),
        ),
    ),
    "pickup_items": SkillSpec(
        skill_id="pickup_items",
        title="拾取物品",
        description="有限时间拾取附近物品；seconds 1..120（默认20）",
        params=(ParamRule("seconds", "int", minimum=1, maximum=120, note="默认20"),),
    ),
    "inventory": SkillSpec(
        skill_id="inventory",
        title="查看背包",
        description="自身背包跨槽汇总；可选 item 过滤",
        params=(ParamRule("item", "item"),),
    ),
    "give_item": SkillSpec(
        skill_id="give_item",
        title="交给主人",
        description="把 item 投给主人并确认拾取；all=true 时不能同时给 count",
        params=(
            ParamRule("item", "item", required=True),
            ParamRule("count", "int", minimum=1, maximum=2147483647, note="默认1"),
            ParamRule("all", "bool"),
        ),
        rule="transfer",
    ),
    "drop_item": SkillSpec(
        skill_id="drop_item",
        title="丢弃物品",
        description="把 item 丢到脚下并确认库存减少；all=true 时不能同时给 count",
        params=(
            ParamRule("item", "item", required=True),
            ParamRule("count", "int", minimum=1, maximum=2147483647, note="默认1"),
            ParamRule("all", "bool"),
        ),
        rule="transfer",
    ),
    "craft_item": SkillSpec(
        skill_id="craft_item",
        title="有限合成",
        description="仅限白名单配方；count 是新增产量（1..256），不自动采矿/熔炼",
        params=(
            ParamRule("item", "craftable_item", required=True),
            ParamRule("count", "int", minimum=1, maximum=256, note="默认1"),
        ),
    ),
    "place_block": SkillSpec(
        skill_id="place_block",
        title="放置工作台",
        description="当前只支持 crafting_table；near=host/bot，distance 1..6",
        params=(
            ParamRule("block", "placeable_block", required=True),
            ParamRule("near", "enum", enum=("host", "bot"), note="默认host"),
            ParamRule("distance", "int", minimum=1, maximum=6, note="默认3"),
        ),
    ),
    "attack_mob": SkillSpec(
        skill_id="attack_mob",
        title="攻击敌对生物",
        description="target=hostile 或白名单生物；count 1..8；radius 4..32",
        params=(
            ParamRule("target", "mob_target", required=True),
            ParamRule("count", "int", minimum=1, maximum=8, note="默认1"),
            ParamRule("radius", "int", minimum=4, maximum=32, note="默认16"),
            ParamRule("weapon", "item"),
        ),
    ),
    "equip_item": SkillSpec(
        skill_id="equip_item",
        title="装备物品",
        description="item+可选 slot，或 mode=best_armor 二选一",
        params=(
            ParamRule("item", "item"),
            ParamRule("slot", "enum", enum=EQUIP_SLOTS),
            ParamRule("mode", "enum", enum=("best_armor",)),
        ),
        rule="equip",
    ),
    "mine_blocks": SkillSpec(
        skill_id="mine_blocks",
        title="安全采矿",
        description="只挖可视表面方块；block 必填，count 1..64，radius 4..32，tool 可选",
        params=(
            ParamRule("block", "block", required=True),
            ParamRule("count", "int", minimum=1, maximum=64, note="默认1"),
            ParamRule("radius", "int", minimum=4, maximum=32, note="默认16"),
            ParamRule("tool", "item"),
        ),
    ),
    "build_shelter": SkillSpec(
        skill_id="build_shelter",
        title="建5×5小屋",
        description="固定蓝图 hut_5x5；material 四种之一；near=host/bot，distance 4..16",
        params=(
            ParamRule("blueprint", "enum", required=True, enum=("hut_5x5",)),
            ParamRule(
                "material", "enum", enum=tuple(sorted(BUILD_MATERIALS)), note="默认oak_planks"
            ),
            ParamRule("near", "enum", enum=("host", "bot"), note="默认host"),
            ParamRule("distance", "int", minimum=4, maximum=16, note="默认8"),
        ),
    ),
    "place_torch": SkillSpec(
        skill_id="place_torch",
        title="插火把",
        description="在自己或主人附近的实体地面上插一根火把照明",
        params=(
            ParamRule("near", "enum", enum=("bot", "host"), note="默认bot"),
            ParamRule("radius", "int", minimum=1, maximum=5, note="默认2"),
            ParamRule("skipIfLit", "bool", note="已有光源或亮度足够时跳过，默认false"),
        ),
    ),
    "sleep": SkillSpec(
        skill_id="sleep",
        title="睡觉过夜/设复活点",
        description="黄昏或夜晚走到附近床上睡觉跳过夜晚；白天若只是用床设复活点可传 setSpawnOnly=true 右键床设置重生点",
        params=(
            ParamRule("maxDistance", "int", minimum=4, maximum=24, note="默认12"),
            ParamRule("setSpawnOnly", "bool", note="仅右键床设复活点（白天可用），默认false"),
        ),
    ),
    "chest": SkillSpec(
        skill_id="chest",
        title="使用箱子",
        description="查看(inspect)/存入(deposit)/取出(withdraw)附近箱子或木桶并返回最新快照；withdraw时item可填auto自动取所需武器/工具/食物/常用材料",
        params=(
            ParamRule("action", "enum", enum=("inspect", "deposit", "withdraw"), note="默认inspect"),
            ParamRule("item", "item", note="具体物品ID，或withdraw时填auto自动取补给"),
            ParamRule("count", "int", minimum=1, maximum=64, note="默认1"),
            ParamRule("maxDistance", "int", minimum=4, maximum=24, note="默认12"),
        ),
    ),
    "smelt": SkillSpec(
        skill_id="smelt",
        title="熔炼/异步开始熔炼/取熔炉成品",
        description="往附近熔炉放入燃料和原料并等待取出(action=smelt)，或放入后立刻返回去做别的事、烤完自动回来收(action=start)，或直接取出已烧好的成品(action=collect，无需input/fuel)",
        params=(
            ParamRule("action", "enum", enum=("smelt", "start", "collect"), note="默认smelt；异步烤填start；取成品填collect"),
            ParamRule("input", "item", note="action=smelt/start时必填"),
            ParamRule("count", "int", minimum=1, maximum=64, note="默认1"),
            ParamRule("fuel", "item"),
            ParamRule("maxDistance", "int", minimum=4, maximum=32, note="默认12"),
            ParamRule("waitMs", "int", minimum=500, maximum=120000, note="默认30000"),
        ),
    ),
    "share_supply": SkillSpec(
        skill_id="share_supply",
        title="分享补给",
        description="走到主人身边递给食物、火把或常用材料",
        params=(
            ParamRule("category", "enum", enum=("food", "torch", "material", "auto"), note="默认auto"),
            ParamRule("item", "item"),
            ParamRule("count", "int", minimum=1, maximum=64, note="默认1"),
        ),
    ),
    "travel": SkillSpec(
        skill_id="travel",
        title="前往坐标",
        description="导航前往指定坐标（回家/已知箱子/POI/主人视线落点）",
        params=(
            ParamRule("x", "number", required=True),
            ParamRule("y", "number", required=True),
            ParamRule("z", "number", required=True),
            ParamRule("range", "int", minimum=1, maximum=6, note="默认2"),
            ParamRule("label", "string"),
        ),
    ),
}

SKILL_IDS: tuple[str, ...] = tuple(SKILL_CATALOG)


def skill_catalog_summary() -> list[dict[str, Any]]:
    """Compact catalogue for the model prompt (bounded, deterministic order)."""
    out: list[dict[str, Any]] = []
    for skill_id in SKILL_IDS:
        spec = SKILL_CATALOG[skill_id]
        params = []
        for rule in spec.params:
            piece: dict[str, Any] = {"name": rule.name, "type": rule.kind}
            if rule.required:
                piece["required"] = True
            if rule.minimum is not None:
                piece["min"] = rule.minimum
            if rule.maximum is not None:
                piece["max"] = rule.maximum
            if rule.enum:
                piece["enum"] = list(rule.enum)
            params.append(piece)
        out.append(
            {
                "id": spec.skill_id,
                "title": spec.title,
                "description": spec.description,
                "params": params,
            }
        )
    return out


def _check_item(value: Any) -> str | None:
    if not isinstance(value, str) or not _ITEM_RE.match(value):
        return "must be a bare item id matching ^[a-z0-9_]{1,128}$"
    return None


def validate_skill_params(skill_id: str, params: Any) -> list[str]:
    """Validate already-bound params against the Python mirror of paramsSchema.

    Defaults are *not* filled: an omitted ``count`` stays omitted, matching the
    Node validator that fills defaults only in its own copy.
    """
    spec = SKILL_CATALOG.get(skill_id)
    if spec is None:
        return [f"unknown skill: {skill_id}"]
    if not isinstance(params, Mapping):
        return ["params must be a JSON object"]
    errors: list[str] = []
    known = set(spec.param_names)
    for key in params:
        if key not in known:
            errors.append(f"params.{key} is not an allowed parameter for {skill_id}")
    for rule in spec.params:
        if rule.required and rule.name not in params:
            errors.append(f"params.{rule.name} is required for {skill_id}")
            continue
        if rule.name not in params:
            continue
        value = params[rule.name]
        where = f"params.{rule.name}"
        if rule.kind == "int":
            if not is_int(value):
                errors.append(f"{where} must be an integer")
                continue
            if rule.minimum is not None and value < rule.minimum:
                errors.append(f"{where} must be >= {rule.minimum}")
            if rule.maximum is not None and value > rule.maximum:
                errors.append(f"{where} must be <= {rule.maximum}")
        elif rule.kind == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                errors.append(f"{where} must be a finite number")
                continue
            if rule.minimum is not None and float(value) < rule.minimum:
                errors.append(f"{where} must be >= {rule.minimum}")
            if rule.maximum is not None and float(value) > rule.maximum:
                errors.append(f"{where} must be <= {rule.maximum}")
        elif rule.kind == "string":
            if not isinstance(value, str) or not value.strip() or len(value) > 128:
                errors.append(f"{where} must be a non-empty string (<=128 chars)")
        elif rule.kind == "bool":
            if not isinstance(value, bool):
                errors.append(f"{where} must be a boolean")
        elif rule.kind == "enum":
            if value not in rule.enum:
                errors.append(f"{where} must be one of {list(rule.enum)}")
        elif rule.kind == "item":
            problem = _check_item(value)
            if problem:
                errors.append(f"{where} {problem}")
        elif rule.kind == "block":
            if not isinstance(value, str) or not _BLOCK_RE.match(value):
                errors.append(
                    f"{where} must be a bare block id matching ^[a-z0-9_]{{1,128}}$"
                )
        elif rule.kind == "craftable_item":
            problem = _check_item(value)
            if problem:
                errors.append(f"{where} {problem}")
            elif value not in CRAFTABLE_ITEMS:
                errors.append(f"{where} is not in the finite crafting whitelist")
        elif rule.kind == "placeable_block":
            if value not in PLACEABLE_BLOCKS:
                errors.append(
                    f"{where} must be one of {sorted(PLACEABLE_BLOCKS)}"
                )
        elif rule.kind == "mob_target":
            if not isinstance(value, str) or (
                value != "hostile" and value not in MOB_WHITELIST
            ):
                errors.append(
                    f"{where} must be 'hostile' or a whitelisted mob id"
                )
    if spec.rule == "transfer":
        if params.get("all") is True and "count" in params:
            errors.append("params.all=true cannot be combined with params.count")
    if spec.rule == "equip":
        has_item = "item" in params
        has_mode = "mode" in params
        if has_item == has_mode:
            errors.append("params must provide exactly one of item or mode")
        if has_mode and "slot" in params:
            errors.append("params.slot cannot be combined with params.mode")
    if skill_id == "smelt":
        action = params.get("action", "smelt")
        if action != "collect" and "input" not in params:
            errors.append("params.input is required for smelt when action != 'collect'")
    if skill_id == "build_shelter":
        # material/near/distance are optional with defaults; blueprint is
        # required by the schema and validated as an enum above.
        pass
    return errors


# ---------------------------------------------------------------------------
# JSON-Schema loading + fail-closed fallback
# ---------------------------------------------------------------------------

try:  # jsonschema is a dev/test dependency; absence must degrade safely.
    import jsonschema as _jsonschema
    from jsonschema import Draft202012Validator as _Draft202012Validator
    from jsonschema.exceptions import SchemaError as _SchemaError

    JSONSCHEMA_AVAILABLE = True
except Exception:  # pragma: no cover - exercised only without jsonschema
    _jsonschema = None
    _Draft202012Validator = None
    _SchemaError = Exception
    JSONSCHEMA_AVAILABLE = False

_SCHEMA_CACHE: dict[str, Any] = {}
_SCHEMA_ISSUES: dict[str, list[str]] = {}


def _schema_candidates(filename: str) -> list[Path]:
    env_dir = os.environ.get("MC_PLAN_SCHEMA_DIR")
    paths: list[Path] = []
    if env_dir:
        paths.append(Path(env_dir) / filename)
    here = Path(__file__).resolve()
    for parent in list(here.parents)[:6]:
        paths.append(parent / "schemas" / "bridge" / "v1" / filename)
    cwd = Path.cwd()
    paths.append(cwd / "schemas" / "bridge" / "v1" / filename)
    paths.append(cwd.parent / "schemas" / "bridge" / "v1" / filename)
    return paths


def _load_schema(filename: str) -> dict[str, Any] | None:
    if filename in _SCHEMA_CACHE:
        return _SCHEMA_CACHE[filename]
    for path in _schema_candidates(filename):
        try:
            if path.is_file():
                schema = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(schema, dict):
                    _SCHEMA_CACHE[filename] = schema
                    _SCHEMA_ISSUES[filename] = _schema_contract_issues(schema)
                    return schema
        except (OSError, ValueError):
            continue
    _SCHEMA_CACHE[filename] = None
    _SCHEMA_ISSUES[filename] = ["schema file not found"]
    return None


_SCHEMA_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "$comment",
        "$ref",
        "$defs",
        "definitions",
        "title",
        "description",
        "type",
        "properties",
        "patternProperties",
        "additionalProperties",
        "propertyNames",
        "required",
        "dependentRequired",
        "dependentSchemas",
        "minProperties",
        "maxProperties",
        "items",
        "prefixItems",
        "contains",
        "minContains",
        "maxContains",
        "minItems",
        "maxItems",
        "uniqueItems",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "minLength",
        "maxLength",
        "pattern",
        "format",
        "enum",
        "const",
        "anyOf",
        "oneOf",
        "allOf",
        "not",
        "if",
        "then",
        "else",
        "unevaluatedProperties",
        "unevaluatedItems",
        "default",
        "examples",
        "deprecated",
        "readOnly",
        "writeOnly",
        "contentEncoding",
        "contentMediaType",
    }
)
_SCHEMA_MAP_OF_SCHEMAS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)
_SCHEMA_SINGLE = frozenset(
    {
        "additionalProperties",
        "propertyNames",
        "items",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
)
_SCHEMA_LIST = frozenset({"prefixItems", "anyOf", "oneOf", "allOf"})


def _schema_contract_issues(schema: Mapping[str, Any]) -> list[str]:
    """Reject schema shapes we cannot validate safely.

    External ``$ref`` values, unknown keywords and ``format`` assertions are
    rejected (fail closed): the shared schema is the contract, and silently
    ignoring a keyword would weaken the pre-check.
    """
    issues: list[str] = []

    def walk(node: Any) -> None:
        if not isinstance(node, Mapping):
            return
        for key, value in node.items():
            if key == "$ref":
                if isinstance(value, str) and not value.startswith("#/"):
                    issues.append(f"external $ref rejected: {value}")
                continue
            if key not in _SCHEMA_KEYWORDS:
                issues.append(f"unknown schema keyword rejected: {key}")
                continue
            if key == "format" and value not in (None, ""):
                issues.append(f"unsupported format keyword rejected: {value}")
                continue
            if key in _SCHEMA_MAP_OF_SCHEMAS and isinstance(value, Mapping):
                for sub in value.values():
                    walk(sub)
            elif key in _SCHEMA_SINGLE:
                if isinstance(value, Mapping):
                    walk(value)
            elif key in _SCHEMA_LIST and isinstance(value, list):
                for sub in value:
                    walk(sub)

    walk(schema)
    return issues


def reset_schema_cache() -> None:
    """Testing helper: forget loaded schemas (e.g. after monkeypatching paths)."""
    _SCHEMA_CACHE.clear()
    _SCHEMA_ISSUES.clear()


def schema_issues(schema_name: str = "plan-request.schema.json") -> list[str]:
    _load_schema(schema_name)
    return list(_SCHEMA_ISSUES.get(schema_name, []))


def validation_backend() -> str:
    return "jsonschema" if JSONSCHEMA_AVAILABLE else "subset"


def _fallback_plan_request_errors(payload: Any) -> list[str]:
    """Strictly mirror plan-request.schema.json without jsonschema installed."""
    errors: list[str] = []

    def integer(value: Any, minimum: int | None = None) -> bool:
        return is_int(value) and (minimum is None or value >= minimum)

    if not isinstance(payload, Mapping):
        return ["plan request must be a JSON object"]
    allowed = {
        "schemaVersion",
        "sessionId",
        "intentRevision",
        "commandId",
        "requestId",
        "planId",
        "expiresAt",
        "rootFailureId",
        "recoveryAttempt",
        "steps",
    }
    for key in payload:
        if key not in allowed:
            errors.append(f"additional property not allowed: {key}")
    for key in ("schemaVersion", "sessionId", "intentRevision", "requestId", "planId", "steps"):
        if key not in payload:
            errors.append(f"missing required property: {key}")
    if payload.get("schemaVersion") != SCHEMA_VERSION:
        errors.append('schemaVersion must be the string "1"')
    for key in ("sessionId", "requestId", "planId"):
        value = payload.get(key)
        if not isinstance(value, str) or not 1 <= len(value) <= MAX_ID_LEN:
            errors.append(f"{key} must be a string of 1..{MAX_ID_LEN} characters")
    if not integer(payload.get("intentRevision"), 0):
        errors.append("intentRevision must be a non-negative integer")
    if "commandId" in payload and not integer(payload["commandId"], 0):
        errors.append("commandId must be a non-negative integer")
    if "expiresAt" in payload and not integer(payload["expiresAt"], 0):
        errors.append("expiresAt must be a non-negative integer")
    if "rootFailureId" in payload:
        value = payload["rootFailureId"]
        if not isinstance(value, str) or not 1 <= len(value) <= MAX_ID_LEN:
            errors.append("rootFailureId must be a string of 1..200 characters")
    if "recoveryAttempt" in payload and payload["recoveryAttempt"] != 1:
        errors.append("recoveryAttempt must be 1")
    if ("rootFailureId" in payload) != ("recoveryAttempt" in payload):
        errors.append("rootFailureId and recoveryAttempt must be provided together")
    steps = payload.get("steps")
    if not isinstance(steps, list):
        errors.append("steps must be an array")
        return errors
    if not 1 <= len(steps) <= MAX_PLAN_STEPS:
        errors.append(f"steps must contain 1..{MAX_PLAN_STEPS} entries")
    for index, step in enumerate(steps):
        prefix = f"steps[{index}]"
        if not isinstance(step, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        step_allowed = {"taskId", "skillId", "params", "timeoutMs", "reason"}
        for key in step:
            if key not in step_allowed:
                errors.append(f"{prefix}.{key} is not allowed")
        for key in ("taskId", "skillId", "params"):
            if key not in step:
                errors.append(f"{prefix} lacks {key}")
        for key in ("taskId", "skillId"):
            value = step.get(key)
            if not isinstance(value, str) or not 1 <= len(value) <= MAX_ID_LEN:
                errors.append(f"{prefix}.{key} must be a string of 1..200 characters")
        if not isinstance(step.get("params"), Mapping):
            errors.append(f"{prefix}.params must be an object")
        if "timeoutMs" in step:
            if not integer(step["timeoutMs"], 1) or step["timeoutMs"] > 3600000:
                errors.append(f"{prefix}.timeoutMs must be an integer in 1..3600000")
        if "reason" in step:
            reason = step["reason"]
            if not isinstance(reason, str) or len(reason) > MAX_REASON_LEN:
                errors.append(f"{prefix}.reason must be a string of at most 200 characters")
    return errors


def _fallback_plan_status_errors(payload: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return ["plan status must be a JSON object"]
    allowed = {
        "schemaVersion",
        "planId",
        "sessionId",
        "intentRevision",
        "requestId",
        "commandId",
        "priority",
        "status",
        "acceptedAt",
        "updatedAt",
        "revision",
        "expiresAt",
        "rootFailureId",
        "recoveryAttempt",
        "steps",
    }
    for key in payload:
        if key not in allowed:
            errors.append(f"additional property not allowed: {key}")
    for key in ("schemaVersion", "planId", "status", "revision", "steps"):
        if key not in payload:
            errors.append(f"missing required property: {key}")
    if payload.get("schemaVersion") != SCHEMA_VERSION:
        errors.append('schemaVersion must be the string "1"')
    if not isinstance(payload.get("planId"), str) or not payload.get("planId"):
        errors.append("planId must be a non-empty string")
    if payload.get("status") not in PLAN_STATUSES:
        errors.append("status must be one of " + str(list(PLAN_STATUSES)))
    if not is_int(payload.get("revision")) or payload["revision"] < 0:
        errors.append("revision must be a non-negative integer")
    if "priority" in payload and payload["priority"] not in (0, 1, 2, 3):
        errors.append("priority must be 0..3")
    steps = payload.get("steps")
    if not isinstance(steps, list):
        errors.append("steps must be an array")
        return errors
    for index, step in enumerate(steps):
        prefix = f"steps[{index}]"
        if not isinstance(step, Mapping):
            errors.append(f"{prefix} must be an object")
            continue
        for key in ("taskId", "skillId", "params", "status"):
            if key not in step:
                errors.append(f"{prefix} lacks {key}")
        if step.get("status") not in STEP_STATUSES:
            errors.append(f"{prefix}.status is invalid")
        if "result" in step:
            result = step["result"]
            if not isinstance(result, Mapping):
                errors.append(f"{prefix}.result must be an object")
            else:
                for key in ("taskId", "skillId", "status", "durationMs"):
                    if key not in result:
                        errors.append(f"{prefix}.result lacks {key}")
                if result.get("status") not in TASK_STATUSES:
                    errors.append(f"{prefix}.result.status is invalid")
                if not is_number(result.get("durationMs")) or result.get("durationMs") < 0:
                    errors.append(f"{prefix}.result.durationMs is invalid")
    return errors


def _jsonschema_errors(schema: Mapping[str, Any], payload: Any) -> list[str]:
    try:
        validator = _Draft202012Validator(schema)
        return [
            f"{'.'.join(str(p) for p in error.absolute_path) or '$'}: {error.message}"
            for error in sorted(
                validator.iter_errors(payload), key=lambda e: list(e.absolute_path)
            )
        ]
    except _SchemaError as exc:  # pragma: no cover - shipped schema is valid
        return [f"schema itself is invalid: {exc.message}"]


# ---------------------------------------------------------------------------
# Plan request validation
# ---------------------------------------------------------------------------


def validate_plan_semantics(payload: Mapping[str, Any]) -> list[str]:
    """Semantic rules the shared cases mark as ``check=semantic|both``.

    Python enforces taskId uniqueness *inside* the plan.  It cannot know the
    executor's ledger of previously used action ids, so "must not reuse a known
    action id" remains the Node side's authoritative check.
    """
    errors: list[str] = []
    steps = payload.get("steps")
    if not isinstance(steps, list):
        return ["steps must be an array"]
    if len(steps) > MAX_PLAN_STEPS:
        errors.append(f"at most {MAX_PLAN_STEPS} steps may be accepted atomically")
    seen: set[str] = set()
    for index, step in enumerate(steps):
        if not isinstance(step, Mapping):
            continue
        prefix = f"steps[{index}]"
        task_id = step.get("taskId")
        if isinstance(task_id, str):
            if task_id in seen:
                errors.append(f"{prefix}.taskId is duplicated: {task_id}")
            seen.add(task_id)
        skill_id = step.get("skillId")
        if not isinstance(skill_id, str):
            continue
        if skill_id not in SKILL_CATALOG:
            errors.append(f"{prefix}.skillId is not in the skill catalogue: {skill_id}")
            continue
        params = step.get("params")
        if isinstance(params, Mapping):
            for message in validate_skill_params(skill_id, params):
                errors.append(f"{prefix}.{message}")
        if skill_id == "follow" and index < len(steps) - 1:
            duration = (params or {}).get("durationMs") if isinstance(params, Mapping) else None
            if duration is None:
                errors.append(
                    f"{prefix}: a follow that is not last must carry an explicit durationMs"
                )
            elif not is_int(duration) or not 1000 <= duration <= 3600000:
                errors.append(
                    f"{prefix}.params.durationMs must be an integer in 1000..3600000"
                )
    return errors


def validate_plan_request(
    payload: Any, *, use_jsonschema: bool | None = None
) -> list[str]:
    """Full Python pre-check: schema + semantic rules; never fills defaults.

    Returns a list of human-readable errors; an empty list means "pass".
    When ``jsonschema`` is unavailable (or the shared schema cannot be loaded)
    a restricted fail-closed subset is used instead.
    """
    if use_jsonschema is None:
        use_jsonschema = JSONSCHEMA_AVAILABLE
    errors: list[str] = []
    schema = _load_schema("plan-request.schema.json") if use_jsonschema else None
    if use_jsonschema and schema is not None:
        issues = schema_issues("plan-request.schema.json")
        if issues:
            errors.extend(f"schema unavailable: {issue}" for issue in issues)
        else:
            errors.extend(_jsonschema_errors(schema, payload))
    else:
        errors.extend(_fallback_plan_request_errors(payload))
    if isinstance(payload, Mapping):
        errors.extend(validate_plan_semantics(payload))
    return errors


def validate_plan_status(
    payload: Any, *, use_jsonschema: bool | None = None
) -> list[str]:
    if use_jsonschema is None:
        use_jsonschema = JSONSCHEMA_AVAILABLE
    schema = _load_schema("plan-status.schema.json") if use_jsonschema else None
    if use_jsonschema and schema is not None and not schema_issues("plan-status.schema.json"):
        return _jsonschema_errors(schema, payload)
    return _fallback_plan_status_errors(payload)


# ---------------------------------------------------------------------------
# Outbox entries
# ---------------------------------------------------------------------------


@dataclass
class OutboxEntry:
    message_id: str
    text: str
    session_id: str
    intent_revision: int
    command_id: int | None = None
    status: str = "pending"  # pending | sent | failed | skipped
    attempts: int = 0
    reason: str | None = None

    def to_wire(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "messageId": self.message_id,
            "text": self.text,
            "sessionId": self.session_id,
            "intentRevision": self.intent_revision,
        }
        if self.command_id is not None:
            out["commandId"] = self.command_id
        return out

    def to_state(self) -> dict[str, Any]:
        return {
            "messageId": self.message_id,
            "text": self.text,
            "sessionId": self.session_id,
            "intentRevision": self.intent_revision,
            "commandId": self.command_id,
            "status": self.status,
            "attempts": self.attempts,
            "reason": self.reason,
        }

    @classmethod
    def from_state(cls, obj: Mapping[str, Any]) -> "OutboxEntry":
        return cls(
            message_id=str(obj.get("messageId") or ""),
            text=str(obj.get("text") or ""),
            session_id=str(obj.get("sessionId") or ""),
            intent_revision=int(obj.get("intentRevision") or 0),
            command_id=obj.get("commandId")
            if is_int(obj.get("commandId"))
            else None,
            status=str(obj.get("status") or "pending"),
            attempts=int(obj.get("attempts") or 0),
            reason=obj.get("reason") if isinstance(obj.get("reason"), str) else None,
        )


__all__ = [
    "SCHEMA_VERSION",
    "MAX_PLAN_STEPS",
    "TASK_STATUSES",
    "PLAN_STATUSES",
    "STEP_STATUSES",
    "TERMINAL_PLAN_STATUSES",
    "COMMAND_KINDS",
    "SKILL_IDS",
    "SKILL_CATALOG",
    "SkillSpec",
    "ParamRule",
    "WOOD_TYPES",
    "LOG_ITEMS",
    "PLANK_ITEMS",
    "LOG_GROUP",
    "PLANK_GROUP",
    "CRAFTABLE_ITEMS",
    "MOB_WHITELIST",
    "BUILD_MATERIALS",
    "ProtocolError",
    "DuplicateKeyError",
    "NonFiniteNumberError",
    "is_int",
    "is_number",
    "loads_strict",
    "digest_for",
    "Identity",
    "identity_for",
    "task_id_for",
    "deadline_for",
    "Command",
    "CommandPage",
    "PlanStep",
    "PlanRequest",
    "StepResult",
    "PlanStepStatus",
    "PlanStatus",
    "PlanReceipt",
    "Ack",
    "OutboxEntry",
    "skill_catalog_summary",
    "validate_skill_params",
    "validate_plan_semantics",
    "validate_plan_request",
    "validate_plan_status",
    "JSONSCHEMA_AVAILABLE",
    "validation_backend",
    "reset_schema_cache",
]
