"""Deterministic stub/replay planners (test and offline use only).

These are explicitly **not** the LLM.  The daemon labels runs that use them
(``--stub`` / ``--plans-file``) and their plans must never be reported as model
quality.  They exist so the full claim -> plan -> monitor chain can be
exercised without network access.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from ..goals import parse_goal
from ..planner import ParsedPlanStep, PlanParseError, PlannerResult, parse_plan_steps
from ..protocol import loads_strict


@dataclass
class StubPlanner:
    """Tiny template planner: one step derived from the recognised goal."""

    kind = "stub"
    clock = time.monotonic

    def plan(
        self,
        *,
        request_text: str,
        summary: str = "",
        skills: Any = None,
        deadline: float | None = None,
        hint: str | None = None,
        goal_text: str | None = None,
        max_attempts: int = 2,
    ) -> PlannerResult:
        if deadline is not None and self.clock() >= deadline:
            return PlannerResult(ok=False, error_code="deadline", error="deadline elapsed")
        goal = parse_goal(request_text)
        steps: list[dict[str, Any]] = []
        # Cover every recognised clause up to the four-step atomic limit; a
        # single-target stub would wrongly fail coverage for compound requests.
        for target in goal.targets[:4]:
            step = _step_for_target(target)
            if step is not None:
                steps.append(step)
        raw = json.dumps(steps, ensure_ascii=False)
        try:
            parsed = parse_plan_steps(raw)
        except PlanParseError as exc:  # pragma: no cover - templates are valid
            return PlannerResult(ok=False, error_code=exc.code, error=str(exc))
        return PlannerResult(
            ok=True,
            steps=parsed,
            raw_text=raw,
            model="stub",
        )


def _step_for_target(target: Any) -> dict[str, Any] | None:
    kind = getattr(target, "kind", None)
    params: dict[str, Any] = {}
    if kind == "inventory":
        if getattr(target, "item", None):
            params["item"] = target.item
        return {"skill_id": "inventory", "params": params, "reason": "stub: 查看背包"}
    if kind in ("collect", "mine"):
        block = getattr(target, "item", None)
        if not block:
            return None
        params = {"block": block}
        if getattr(target, "count", None):
            params["count"] = target.count
        return {
            "skill_id": "collect_blocks" if kind == "collect" else "mine_blocks",
            "params": params,
            "reason": "stub: 有限采集/采矿",
        }
    if kind == "craft":
        item = getattr(target, "item", None)
        if not item or item == "planks":
            item = "oak_planks"
        params = {"item": item, "count": getattr(target, "count", None) or 1}
        return {"skill_id": "craft_item", "params": params, "reason": "stub: 有限合成"}
    if kind in ("give", "drop"):
        item = getattr(target, "item", None)
        if not item:
            return None
        params = {"item": item}
        if getattr(target, "all", False):
            params["all"] = True
        elif getattr(target, "count", None):
            params["count"] = target.count
        return {
            "skill_id": "give_item" if kind == "give" else "drop_item",
            "params": params,
            "reason": "stub: 交付/丢弃",
        }
    if kind == "follow":
        params = {"distance": getattr(target, "distance", None) or 3}
        params["durationMs"] = getattr(target, "duration_ms", None) or 5000
        return {"skill_id": "follow", "params": params, "reason": "stub: 有限跟随"}
    if kind == "go_to_host":
        params = {}
        if getattr(target, "distance", None):
            params["range"] = target.distance
        return {"skill_id": "go_to_host", "params": params, "reason": "stub: 靠近主人"}
    if kind == "equip":
        if getattr(target, "item", None):
            params["item"] = target.item
            if getattr(target, "slot", None):
                params["slot"] = target.slot
        else:
            params["mode"] = "best_armor"
        return {"skill_id": "equip_item", "params": params, "reason": "stub: 装备核验"}
    if kind == "attack":
        params = {"target": getattr(target, "mob", None) or "hostile"}
        if getattr(target, "count", None):
            params["count"] = target.count
        return {"skill_id": "attack_mob", "params": params, "reason": "stub: 受控战斗"}
    if kind == "place":
        return {
            "skill_id": "place_block",
            "params": {"block": "crafting_table"},
            "reason": "stub: 放置工作台",
        }
    if kind == "build":
        params = {"blueprint": "hut_5x5"}
        if getattr(target, "material", None):
            params["material"] = target.material
        return {"skill_id": "build_shelter", "params": params, "reason": "stub: 固定小屋"}
    return None


@dataclass
class ReplayPlanner:
    """Serve plans from a JSON file keyed by request text.

    File shapes accepted::

        {"plans": [{"match": "给我3个木板", "steps": [...]}]}
        {"给我3个木板": [...]}
        [{"match": "...", "steps": [...]}]

    Unknown requests return an empty plan (0 steps) instead of guessing.
    """

    plans: list[tuple[str, list[dict[str, Any]]]] = field(default_factory=list)
    kind = "replay"
    clock = time.monotonic

    @classmethod
    def from_file(cls, path: str | Path) -> "ReplayPlanner":
        raw = Path(path).read_text(encoding="utf-8")
        payload = loads_strict(raw)
        entries: list[tuple[str, list[dict[str, Any]]]] = []
        if isinstance(payload, Mapping):
            plans = payload.get("plans")
            if isinstance(plans, list):
                for item in plans:
                    if not isinstance(item, Mapping):
                        continue
                    match = item.get("match") or item.get("request")
                    steps = item.get("steps")
                    if isinstance(match, str) and isinstance(steps, list):
                        entries.append((match, [dict(step) for step in steps if isinstance(step, Mapping)]))
            else:
                for match, steps in payload.items():
                    if isinstance(match, str) and isinstance(steps, list):
                        entries.append(
                            (match, [dict(step) for step in steps if isinstance(step, Mapping)])
                        )
        elif isinstance(payload, list):
            for item in payload:
                if not isinstance(item, Mapping):
                    continue
                match = item.get("match") or item.get("request")
                steps = item.get("steps")
                if isinstance(match, str) and isinstance(steps, list):
                    entries.append((match, [dict(step) for step in steps if isinstance(step, Mapping)]))
        return cls(plans=entries)

    def plan(
        self,
        *,
        request_text: str,
        summary: str = "",
        skills: Any = None,
        deadline: float | None = None,
        hint: str | None = None,
        goal_text: str | None = None,
        max_attempts: int = 2,
    ) -> PlannerResult:
        if deadline is not None and self.clock() >= deadline:
            return PlannerResult(ok=False, error_code="deadline", error="deadline elapsed")
        text = (request_text or "").strip()
        chosen: list[dict[str, Any]] | None = None
        for match, steps in self.plans:
            if match.strip() == text:
                chosen = steps
                break
        if chosen is None:
            for match, steps in self.plans:
                if match and match in text:
                    chosen = steps
                    break
        if chosen is None:
            return PlannerResult(ok=True, steps=[], raw_text="[]", model="replay")
        raw = json.dumps(chosen, ensure_ascii=False)
        try:
            parsed = parse_plan_steps(raw)
        except PlanParseError as exc:
            return PlannerResult(ok=False, error_code=exc.code, error=str(exc), raw_text=raw)
        return PlannerResult(ok=True, steps=parsed, raw_text=raw, model="replay")


@dataclass
class OfflinePlanner:
    """Production mode without a model: never generates an L3 plan.

    ``MC_MODEL_MODE=offline`` (or an empty ``LLM_BASE_URL``/``LLM_MODEL``) must
    not fabricate plans; it acknowledges commands with ``no_plan`` so the host
    gets an honest answer while deterministic rules keep working on the Node
    side.  Chat still uses local read-only replies.
    """

    kind = "offline"
    clock = time.monotonic

    def plan(
        self,
        *,
        request_text: str,
        summary: str = "",
        skills: Any = None,
        deadline: float | None = None,
        hint: str | None = None,
        goal_text: str | None = None,
        max_attempts: int = 2,
    ) -> PlannerResult:
        return PlannerResult(
            ok=False,
            error_code="offline",
            error="model planning is disabled (offline mode)",
            model="offline",
        )


__all__ = ["StubPlanner", "ReplayPlanner", "OfflinePlanner"]
