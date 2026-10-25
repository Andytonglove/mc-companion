"""One-shot recovery plan construction (spec 6.4).

The coordinator may build exactly ONE recovery plan for a failed
``collect_blocks`` step when every safety precondition holds:

* the step failed with ``effectState=known`` and ``retrySafe`` is not false;
* its ``data.kind`` is a collect result and ``metrics.collected`` is an integer
  strictly between 0 and the requested count;
* no later step of the original plan has started;
* the command has not already used its single recovery attempt;
* the remaining prefix plus the untouched tail still fits in 4 steps.

The recovery plan keeps the original session/intent/binding, changes the plan and
request identity (the executor treats identities as immutable), asks only for the
remaining blocks, preserves the untouched tail, and records ``rootFailureId`` /
``recoveryAttempt: 1``.  Confidence that the ORIGINAL goal is complete is only
reached by adding the original partial evidence to the recovery plan's evidence;
that cumulative count is returned as ``prior_evidence``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

MAX_PLAN_STEPS = 4
MAX_BLOCK_COUNT = 256
DEFAULT_ACCEPT_WINDOW_MS = 15_000


@dataclass(frozen=True)
class RecoveryPlan:
    payload: dict[str, Any]
    prior_evidence: dict[str, int] = field(default_factory=dict)
    root_failure_id: str = ""
    collected: int = 0
    requested: int = 0
    remaining: int = 0


def _int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def build_recovery_payload(
    payload: Mapping[str, Any],
    status: Any,
    *,
    now_ms: int,
    accept_window_ms: int = DEFAULT_ACCEPT_WINDOW_MS,
) -> RecoveryPlan | None:
    """Return the recovery plan for a failed partial collect, or None.

    ``payload`` is the persisted plan request that produced ``status``; both are
    the exact objects the coordinator already holds, so the recovery cannot drift
    from what the executor actually ran.
    """
    if not isinstance(payload, Mapping):
        return None
    steps = payload.get("steps")
    if not isinstance(steps, list) or not steps:
        return None
    status_steps = getattr(status, "steps", None)
    if not isinstance(status_steps, list) or not status_steps:
        return None

    failing_index: int | None = None
    failing: Any = None
    for index, step in enumerate(status_steps):
        result = getattr(step, "result", None)
        if result is None or getattr(result, "status", None) != "failed":
            continue
        if getattr(step, "skill_id", None) != "collect_blocks":
            continue
        failing_index = index
        failing = step
        break
    if failing is None or failing_index is None:
        return None

    result = failing.result
    if getattr(result, "effect_state", None) != "known":
        return None
    if getattr(result, "retry_safe", None) is False:
        return None
    data = result.data if isinstance(result.data, Mapping) else {}
    if data.get("kind") not in ("collect", "collected", "collected_blocks"):
        return None

    params = failing.params if isinstance(failing.params, Mapping) else {}
    requested = _int(params.get("count"))
    if requested is None:
        requested = 1
    metrics = result.metrics if isinstance(result.metrics, Mapping) else {}
    collected = _int(metrics.get("collected"))
    if collected is None:
        collected = _int(data.get("collected"))
    if collected is None or not (0 < collected < requested):
        return None

    remaining = requested - collected
    if remaining < 1 or remaining > MAX_BLOCK_COUNT:
        return None

    block = params.get("block")
    if not isinstance(block, str) or not block:
        return None

    # Nothing after the failing step may have started; the executor cancels the
    # untouched tail, so only cancelled/pending statuses are acceptable and any
    # result must be effectless.
    for step in status_steps[failing_index + 1:]:
        tail_result = getattr(step, "result", None)
        tail_status = getattr(step, "status", None)
        if tail_result is not None and getattr(tail_result, "status", None) != "cancelled":
            return None
        if tail_status not in ("cancelled", "pending", "unavailable"):
            return None

    new_request_id = f"{payload.get('requestId')}-recovery"
    new_plan_id = f"{payload.get('planId')}-recovery"
    if len(new_request_id) > 200 or len(new_plan_id) > 200:
        return None

    recovery_params: dict[str, Any] = {"block": block, "count": remaining}
    radius = _int(params.get("radius"))
    if radius is not None:
        recovery_params["radius"] = radius
    if isinstance(params.get("tool"), str):
        recovery_params["tool"] = params["tool"]

    new_steps: list[dict[str, Any]] = [
        {"taskId": f"{new_plan_id}-s0", "skillId": "collect_blocks", "params": recovery_params}
    ]
    tail_index = 1
    for step in status_steps[failing_index + 1:]:
        bound = getattr(step, "original_params", None) or getattr(step, "params", None) or {}
        entry: dict[str, Any] = {
            "taskId": f"{new_plan_id}-s{tail_index}",
            "skillId": getattr(step, "skill_id", None),
            "params": dict(bound) if isinstance(bound, Mapping) else {},
        }
        timeout_ms = getattr(step, "timeout_ms", None)
        if timeout_ms is not None:
            entry["timeoutMs"] = timeout_ms
        new_steps.append(entry)
        tail_index += 1
    if len(new_steps) > MAX_PLAN_STEPS:
        return None

    new_payload: dict[str, Any] = {
        "schemaVersion": payload.get("schemaVersion", "1"),
        "sessionId": payload.get("sessionId"),
        "intentRevision": payload.get("intentRevision"),
        "requestId": new_request_id,
        "planId": new_plan_id,
        "steps": new_steps,
        "rootFailureId": getattr(failing, "task_id", ""),
        "recoveryAttempt": 1,
        "expiresAt": int(now_ms) + int(accept_window_ms),
    }
    if payload.get("commandId") is not None:
        new_payload["commandId"] = payload.get("commandId")
    if not new_payload["sessionId"] or "intentRevision" not in new_payload:
        return None
    if not new_payload["rootFailureId"]:
        return None

    return RecoveryPlan(
        payload=new_payload,
        prior_evidence={block: collected},
        root_failure_id=str(new_payload["rootFailureId"]),
        collected=collected,
        requested=requested,
        remaining=remaining,
    )
