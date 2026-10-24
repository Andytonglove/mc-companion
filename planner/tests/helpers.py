"""Shared test helpers: fake bridge, observation factories, HTTP transports."""

from __future__ import annotations

import copy
import json
import time
from typing import Any, Callable, Mapping, Sequence

import httpx

from mc_planner.bridge.client import (
    BridgeHTTPError,
    ClaimResult,
    HealthReport,
    PlanConflictError,
)
from mc_planner.protocol import (
    Ack,
    Command,
    CommandPage,
    PlanReceipt,
    PlanStatus,
)

REPO_ROOT = None


def json_response(
    status: int, body: Mapping[str, Any] | Sequence[Any], headers: Mapping[str, str] | None = None
) -> httpx.Response:
    return httpx.Response(status, json=body, headers=dict(headers or {}))


def make_observation(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "ts": 1_700_000_000_000,
        "sessionId": "s-fake",
        "bot": {
            "username": "Companion",
            "position": {"x": 10.0, "y": 64.0, "z": -3.5},
            "health": 20,
            "food": 18,
            "oxygen": 300,
            "inWater": False,
            "onFire": None,
            "dimension": "overworld",
        },
        "inventory": [
            {"name": "oak_log", "count": 4},
            {"name": "crafting_table", "count": 1},
            {"name": "oak_planks", "count": 8},
        ],
        "equipment": {"hand": "wooden_sword", "head": None},
        "entities": [
            {
                "id": 7,
                "name": "zombie",
                "type": "mob",
                "category": "hostile",
                "position": {"x": 12.0, "y": 64.0, "z": 0.0},
                "distance": 3.9,
            }
        ],
        "currentTask": None,
        "chat": [
            {"ts": 1_700_000_000_000, "username": "Player", "message": "过来"}
        ],
        "host": {
            "username": "Player",
            "present": True,
            "position": {"x": 11.0, "y": 64.0, "z": 1.0},
            "distance": 4.6,
        },
    }
    data.update(overrides)
    return data


def make_command(
    command_id: int = 1,
    *,
    text: str = "采集4个橡木原木",
    kind: str = "control",
    session_id: str = "s-fake",
    intent_revision: int = 1,
    at_ms: int | None = None,
    status: str = "pending",
    handled_by_rule: bool = False,
    request_id: str | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": command_id,
        "kind": kind,
        "text": text,
        "from": "Player",
        "sessionId": session_id,
        "intentRevision": intent_revision,
        "createdAt": at_ms if at_ms is not None else int(time.time() * 1000),
        "status": status,
    }
    if handled_by_rule:
        body["handledByRule"] = True
    if request_id is not None:
        body["requestId"] = request_id
    return body


def success_steps(
    payload: Mapping[str, Any], overrides: Mapping[str, Mapping[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Build a fully successful plan step list with plausible result data."""
    steps: list[dict[str, Any]] = []
    overrides = overrides or {}
    for index, step in enumerate(payload.get("steps") or []):
        skill = step["skillId"]
        params = dict(step.get("params") or {})
        data = default_data_for(skill, params)
        if index in overrides:
            data.update(overrides[index])
        result = {
            "taskId": step["taskId"],
            "skillId": skill,
            "status": "success",
            "durationMs": 7,
            "effectState": "known",
            "metrics": {},
            "data": data,
        }
        steps.append(
            {
                "taskId": step["taskId"],
                "skillId": skill,
                "params": params,
                "status": "success",
                "result": result,
            }
        )
    return steps


def default_data_for(skill: str, params: Mapping[str, Any]) -> dict[str, Any]:
    count = params.get("count", 1)
    if not isinstance(count, int):
        count = 1
    item = params.get("item")
    block = params.get("block")
    if skill == "inventory":
        return {"kind": "inventory", "items": [{"name": "oak_log", "count": 4}], "totalCount": 4}
    if skill == "give_item":
        return {
            "kind": "delivered",
            "item": item,
            "requestedCount": count,
            "deliveredCount": count if params.get("all") is not True else 4,
            "recipient": "Player",
        }
    if skill == "drop_item":
        return {
            "kind": "dropped",
            "item": item,
            "requestedCount": count,
            "droppedCount": count if params.get("all") is not True else 4,
        }
    if skill == "collect_blocks":
        return {"kind": "collected", "block": block, "collected": count}
    if skill == "mine_blocks":
        return {"kind": "mined", "block": block, "mined": count, "countUnit": "blocks"}
    if skill == "craft_item":
        return {"kind": "crafted", "item": item, "actualCount": count, "requestedCount": count}
    if skill == "place_block":
        return {"kind": "placed", "block": "crafting_table", "created": True, "count": 1}
    if skill == "go_to_host":
        return {"kind": "arrived", "distance": 1.2}
    if skill == "follow":
        return {"kind": "followed"}
    if skill == "equip_item":
        slot = params.get("slot") or ("head" if "helmet" in str(item) else "hand")
        return {"kind": "equipped", "equipment": {slot: item}, "slot": slot, "item": item}
    if skill == "attack_mob":
        return {
            "kind": "combat",
            "target": params.get("target"),
            "killed": [{"id": 7, "name": params.get("target")}],
            "killedCount": 1,
        }
    if skill == "build_shelter":
        return {
            "kind": "built",
            "complete": True,
            "worldCounts": {
                "blocks": 68,
                "roof": 25,
                "base": 25,
                "interiorAir": 27,
                "doorway": 2,
                "windows": 3,
            },
        }
    if skill == "pickup_items":
        return {"kind": "pickup_finished", "approached": 1}
    return {"kind": skill}


class FakeBridge:
    """Duck-typed bridge used by coordinator tests; no sockets involved."""

    def __init__(
        self,
        *,
        session_id: str = "s-fake",
        intent_revision: int = 1,
        commands: Sequence[Mapping[str, Any]] | None = None,
        observation: Mapping[str, Any] | None = None,
        skills: Mapping[str, Any] | None = None,
        candidates: Mapping[str, Any] | None = None,
        plan_status: str = "done",
        plan_steps_builder: Callable[[Mapping[str, Any]], list[dict[str, Any]]] | None = None,
        gap: bool = False,
    ) -> None:
        self.base_url = "http://fake-bridge"
        self.session_id = session_id
        self.intent_revision = intent_revision
        self._commands = [dict(command) for command in (commands or [])]
        self.observation_data = dict(observation or make_observation())
        self.skills_data = dict(skills or skills_payload())
        self.candidates_data = dict(candidates or candidates_payload())
        self.default_plan_status = plan_status
        self.plan_steps_builder = plan_steps_builder or success_steps
        self.gap = gap
        self.plans: dict[str, dict[str, Any]] = {}
        self.plan_status_overrides: dict[str, str] = {}
        self.claim_calls: list[dict[str, Any]] = []
        self.commands_calls: list[dict[str, Any]] = []
        self.acks: list[dict[str, Any]] = []
        self.plans_received: list[dict[str, Any]] = []
        self.said: list[dict[str, Any]] = []
        self.get_plan_calls: list[str] = []
        self.cancel_calls: list[dict[str, Any]] = []
        self.fail_next: dict[str, Exception] = {}
        self.fail_after: dict[str, Exception] = {}
        self.health_calls = 0
        self.closed = False
        self.plan_status_sequence: list[str] = []

    # -- failure injection --------------------------------------------------
    def fail_once(self, method: str, error: Exception) -> None:
        self.fail_next[method] = error

    def fail_after_once(self, method: str, error: Exception) -> None:
        """Simulate a request that reached the bridge but lost its receipt."""
        self.fail_after[method] = error

    def _check(self, method: str) -> None:
        error = self.fail_next.pop(method, None)
        if error is not None:
            raise error

    # -- health/state -------------------------------------------------------
    def health(self) -> HealthReport:
        self.health_calls += 1
        self._check("health")
        return HealthReport(
            ok=True,
            schema_version="1",
            capabilities={"plans", "command-claims"},
            session_id=self.session_id,
            state="idle",
            faults=[],
            raw={"ok": True},
        )

    def state(self) -> dict[str, Any]:
        self._check("state")
        return {
            "sessionId": self.session_id,
            "intentRevision": self.intent_revision,
            "state": "idle",
            "faults": [],
            "current": None,
        }

    def observation(self) -> dict[str, Any]:
        self._check("observation")
        return copy.deepcopy(self.observation_data)

    def skills(self, all: bool = True) -> dict[str, Any]:
        self._check("skills")
        return copy.deepcopy(self.skills_data)

    def candidates(self) -> dict[str, Any]:
        self._check("candidates")
        return copy.deepcopy(self.candidates_data)

    def post_candidates(self, bindings: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        return copy.deepcopy(self.candidates_data)

    # -- commands -----------------------------------------------------------
    def commands(self, after: int = 0, wait_ms: int = 0, pending: bool = False) -> CommandPage:
        self.commands_calls.append(
            {"after": after, "wait_ms": wait_ms, "pending": pending}
        )
        self._check("commands")
        selected = [command for command in self._commands if int(command["id"]) >= after]
        if pending:
            selected = [
                command
                for command in selected
                if command.get("status", "pending") == "pending"
            ]
        next_cursor = max([after] + [int(command["id"]) + 1 for command in selected])
        page = {
            "schemaVersion": "1",
            "sessionId": self.session_id,
            "intentRevision": self.intent_revision,
            "commands": copy.deepcopy(selected),
            "nextCursor": next_cursor,
            "gap": self.gap,
        }
        return CommandPage.from_wire(page)

    def claim_command(
        self,
        command_id: int,
        *,
        request_id: str,
        session_id: str,
        intent_revision: int,
    ) -> ClaimResult:
        self.claim_calls.append(
            {
                "commandId": command_id,
                "requestId": request_id,
                "sessionId": session_id,
                "intentRevision": intent_revision,
            }
        )
        self._check("claim_command")
        for command in self._commands:
            if int(command["id"]) != command_id:
                continue
            existing = command.get("requestId")
            if existing is not None and existing != request_id:
                raise BridgeHTTPError(409, "command claimed by another request")
            duplicate = existing == request_id
            command["requestId"] = request_id
            command["status"] = "claimed"
            parsed = Command.from_wire(
                command,
                page_session_id=session_id,
                page_intent_revision=intent_revision,
            )
            return ClaimResult(command=parsed, duplicate=duplicate, raw={})
        raise BridgeHTTPError(404, "unknown command")

    def ack_command(self, command_id: int, ack: Ack) -> dict[str, Any]:
        self.acks.append({"commandId": command_id, **ack.to_wire()})
        self._check("ack_command")
        return {"schemaVersion": "1"}

    # -- plans --------------------------------------------------------------
    def submit_plan(self, payload: Mapping[str, Any]) -> PlanReceipt:
        self._check("submit_plan")
        plan_id = str(payload["planId"])
        fingerprint = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        self.plans_received.append(copy.deepcopy(dict(payload)))
        error = self.fail_after.pop("submit_plan", None)
        if error is not None:
            raise error
        if plan_id in self.plans:
            if self.plans[plan_id]["fingerprint"] != fingerprint:
                raise PlanConflictError(409, "plan identity conflict")
            doc = self._plan_doc(plan_id)
            return PlanReceipt(
                status_code=200,
                plan=PlanStatus.from_wire(doc),
                duplicate=True,
                enforced={"priority": 1, "origin": "plan"},
                raw=doc,
            )
        self.plans[plan_id] = {
            "fingerprint": fingerprint,
            "payload": copy.deepcopy(dict(payload)),
            "status": self.default_plan_status,
        }
        doc = self._plan_doc(plan_id)
        return PlanReceipt(
            status_code=202,
            plan=PlanStatus.from_wire(doc),
            duplicate=False,
            enforced={"priority": 1, "origin": "plan"},
            raw=doc,
        )

    def set_plan_status(self, plan_id: str, status: str) -> None:
        self.plan_status_overrides[plan_id] = status

    def _plan_doc(self, plan_id: str) -> dict[str, Any]:
        entry = self.plans[plan_id]
        payload = entry["payload"]
        status = self.plan_status_overrides.get(plan_id, entry["status"])
        if status == "unknown":
            return {
                "schemaVersion": "1",
                "planId": plan_id,
                "status": "unknown",
                "revision": 0,
                "steps": [],
            }
        if status in ("accepted", "running"):
            steps = [
                {
                    "taskId": step["taskId"],
                    "skillId": step["skillId"],
                    "params": step["params"],
                    "status": "pending",
                }
                for step in payload["steps"]
            ]
        elif status == "done":
            steps = self.plan_steps_builder(payload)
        elif status in ("failed", "cancelled", "preempted"):
            steps = []
            for index, step in enumerate(payload["steps"]):
                if index == 0:
                    steps.append(
                        {
                            "taskId": step["taskId"],
                            "skillId": step["skillId"],
                            "params": step["params"],
                            "status": "failed",
                            "result": {
                                "taskId": step["taskId"],
                                "skillId": step["skillId"],
                                "status": "failed",
                                "durationMs": 3,
                                "effectState": "known",
                                "reason": "no_material",
                            },
                        }
                    )
                else:
                    steps.append(
                        {
                            "taskId": step["taskId"],
                            "skillId": step["skillId"],
                            "params": step["params"],
                            "status": "cancelled",
                        }
                    )
        else:
            raise AssertionError(f"bad fake plan status {status}")
        return {
            "schemaVersion": "1",
            "planId": plan_id,
            "sessionId": payload["sessionId"],
            "intentRevision": payload["intentRevision"],
            "requestId": payload["requestId"],
            "commandId": payload.get("commandId"),
            "priority": 1,
            "status": status,
            "acceptedAt": 1_700_000_000_000,
            "updatedAt": 1_700_000_000_100,
            "revision": 2,
            "steps": steps,
        }

    def get_plan(self, plan_id: str) -> PlanStatus:
        self.get_plan_calls.append(plan_id)
        self._check("get_plan")
        if self.plan_status_sequence:
            status = self.plan_status_sequence.pop(0)
            self.plan_status_overrides[plan_id] = status
        if plan_id not in self.plans:
            return PlanStatus.unknown_for(plan_id)
        return PlanStatus.from_wire(self._plan_doc(plan_id))

    # -- say ----------------------------------------------------------------
    def say(
        self,
        text: str,
        *,
        message_id: str,
        session_id: str | None = None,
        intent_revision: int | None = None,
    ) -> dict[str, Any]:
        self._check("say")
        for entry in self.said:
            if entry["messageId"] == message_id:
                if entry["text"] != text:
                    raise BridgeHTTPError(409, "messageId conflict")
                return {"schemaVersion": "1", "duplicate": True}
        self.said.append(
            {
                "text": text,
                "messageId": message_id,
                "sessionId": session_id,
                "intentRevision": intent_revision,
            }
        )
        return {"schemaVersion": "1"}

    # -- unused but present for interface parity ---------------------------
    def post_task(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return {"schemaVersion": "1", "taskId": payload.get("taskId")}

    def get_task(self, task_id: str):
        from mc_planner.bridge.client import TaskQuery

        return TaskQuery(status_code=404, body={"error": "unknown task", "taskId": task_id})

    def events(self, after: int = 0) -> dict[str, Any]:
        return {"events": [], "nextCursor": after, "gap": False}

    def cancel(self, request: Mapping[str, Any]) -> dict[str, Any]:
        self.cancel_calls.append(dict(request))
        return {"ok": True}

    def clear_fault(self, reason: str = "") -> dict[str, Any]:
        return {"ok": True}

    def close(self) -> None:
        self.closed = True


def skills_payload() -> dict[str, Any]:
    return {
        "schemaVersion": "1",
        "skills": [
            {
                "id": skill_id,
                "title": skill_id,
                "description": skill_id,
                "paramsSchema": {"type": "object", "properties": {}},
                "interruptible": True,
                "maxRuntimeMs": 60000,
            }
            for skill_id in (
                "follow",
                "go_to_host",
                "collect_blocks",
                "pickup_items",
                "inventory",
                "give_item",
                "drop_item",
                "craft_item",
                "place_block",
                "attack_mob",
                "equip_item",
                "mine_blocks",
                "build_shelter",
            )
        ],
        "diagnoses": [],
    }


def candidates_payload() -> dict[str, Any]:
    return {
        "schemaVersion": "1",
        "candidates": [
            {
                "skillId": "collect_blocks",
                "params": {"block": "oak_log", "count": 4},
                "title": "采集方块",
            },
            {
                "skillId": "follow",
                "params": {"distance": 3, "durationMs": 5000},
                "title": "跟随",
            },
        ],
        "diagnoses": [],
    }
