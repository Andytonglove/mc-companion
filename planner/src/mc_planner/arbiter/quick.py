"""Deterministic bindings for the JEV quick-action lane.

A single parsed goal target maps to exactly one skill with fully bound
parameters. The judge may pick it (or ``other``) but can never edit params, so
the quick lane cannot invent an action: it only decides whether the candidate
actually answers the request. Anything else falls back to the LLM planner.
"""

from __future__ import annotations

from typing import Any, Mapping

from ..goals import GoalSpec

_SKILL_BY_KIND = {
    "craft": "craft_item",
    "place": "place_block",
    "give": "give_item",
    "drop": "drop_item",
    "equip": "equip_item",
    "collect": "collect_blocks",
    "mine": "mine_blocks",
    "attack": "attack_mob",
    "follow": "follow",
    "go_to_host": "go_to_host",
    "inventory": "inventory",
    "build": "build_shelter",
}


def quick_binding(goal: GoalSpec | None) -> dict[str, Mapping[str, Any]] | None:
    """Return ``{skillId: params}`` for one unambiguous target, else ``None``.

    Multi-target, unsupported or parameterless-by-nature requests are left to
    the LLM planner on purpose: the quick lane is a fast path, not a planner.
    """
    if goal is None or len(goal.targets) != 1 or goal.unresolved or goal.unsupported:
        return None
    target = goal.targets[0]
    if target.kind not in _SKILL_BY_KIND:
        return None
    item = target.item
    count = target.count or 1
    if target.kind == "craft":
        if not item or item == "planks":
            return None
        return {"craft_item": {"item": item, "count": count}}
    if target.kind == "place":
        if item != "crafting_table":
            return None
        return {"place_block": {"block": "crafting_table", "near": "host", "distance": 2}}
    if target.kind in ("give", "drop"):
        if not item:
            return None
        return {_SKILL_BY_KIND[target.kind]: {"item": item, "count": count}}
    if target.kind == "equip":
        if not item:
            return None
        return {"equip_item": {"item": item}}
    if target.kind == "collect":
        if not item:
            return None
        return {"collect_blocks": {"block": item, "count": count, "radius": 16}}
    if target.kind == "mine":
        if not item:
            return None
        return {"mine_blocks": {"block": item, "count": count}}
    if target.kind == "attack":
        return {"attack_mob": {"target": target.mob or "hostile", "count": count, "radius": 16}}
    if target.kind == "follow":
        return {"follow": {"distance": 3}}
    if target.kind == "go_to_host":
        return {"go_to_host": {"range": 2}}
    if target.kind == "inventory":
        return {"inventory": {}}
    if target.kind == "build":
        return {
            "build_shelter": {
                "blueprint": target.blueprint or "hut_5x5",
                "material": target.material or "oak_planks",
                "near": "host",
                "distance": 8,
            }
        }
    return None
