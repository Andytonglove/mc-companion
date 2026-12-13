"""Unified Supply Ledger (Companion Memory v3 · Layer 1).

Combines the companion's live backpack + equipment (``on_hand``) with
remembered chests in ``WorldMemory`` (``nearby_chests`` within walking distance
and ``all_chests`` across the base), preserving distance and freshness so the
bot prefers withdrawing from a nearby home chest instead of blindly chopping
trees, mining coal, or claiming missing fuel/food.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .world_memory import FRESH_TTL_S

DEFAULT_NEARBY_CHEST_RADIUS = 20.0


def _bare(name: str) -> str:
    return (name or "").split(":")[-1].strip().lower()


def _bot_pos_and_dim(
    observation: Mapping[str, Any] | None,
) -> tuple[tuple[float, float, float] | None, str]:
    if not isinstance(observation, Mapping):
        return None, "overworld"
    bot = observation.get("bot")
    if not isinstance(bot, Mapping):
        return None, "overworld"
    dim = str(bot.get("dimension") or "overworld")
    pos = bot.get("position")
    if isinstance(pos, Mapping):
        x, y, z = pos.get("x"), pos.get("y"), pos.get("z")
        if all(isinstance(v, (int, float)) for v in (x, y, z)):
            return (float(x), float(y), float(z)), dim
    return None, dim


@dataclass(frozen=True)
class ChestStockMatch:
    item: str
    count: int
    x: int
    y: int
    z: int
    distance: float | None
    fresh: bool


@dataclass(frozen=True)
class SupplyView:
    on_hand: dict[str, int] = field(default_factory=dict)
    nearby_chests: dict[str, int] = field(default_factory=dict)
    all_chests: dict[str, int] = field(default_factory=dict)
    nearest_chest_dist: float | None = None

    @property
    def combined(self) -> dict[str, int]:
        out = dict(self.on_hand)
        for k, v in self.all_chests.items():
            out[k] = out.get(k, 0) + v
        return out


def build_supply_view(
    observation: Mapping[str, Any] | None,
    world_memory: Any | None = None,
    *,
    nearby_radius: float = DEFAULT_NEARBY_CHEST_RADIUS,
) -> SupplyView:
    """Build a unified supply snapshot separating backpack, nearby chests, and remote chests."""
    on_hand: dict[str, int] = {}
    if isinstance(observation, Mapping):
        inv = observation.get("inventory")
        if isinstance(inv, list):
            for stack in inv:
                if not isinstance(stack, Mapping):
                    continue
                name = stack.get("name")
                cnt = stack.get("count")
                if isinstance(name, str) and name and isinstance(cnt, int) and cnt > 0:
                    b = _bare(name)
                    on_hand[b] = on_hand.get(b, 0) + cnt
        equip = observation.get("equipment")
        if isinstance(equip, Mapping):
            for item in equip.values():
                if isinstance(item, str) and item:
                    b = _bare(item)
                    on_hand[b] = max(on_hand.get(b, 0), 1)

    nearby_chests: dict[str, int] = {}
    all_chests: dict[str, int] = {}
    nearest_dist: float | None = None

    if world_memory is not None:
        list_chests = getattr(world_memory, "list_chests", None)
        if callable(list_chests):
            bot_pos, bot_dim = _bot_pos_and_dim(observation)
            try:
                chests = list_chests()
            except Exception:
                chests = []
            for chest in chests or ():
                if getattr(chest, "dimension", "overworld") != bot_dim:
                    continue
                dist: float | None = None
                if bot_pos is not None:
                    dist = math.hypot(
                        bot_pos[0] - float(chest.x),
                        bot_pos[1] - float(chest.y),
                        bot_pos[2] - float(chest.z),
                    )
                    if nearest_dist is None or dist < nearest_dist:
                        nearest_dist = dist
                is_nearby = dist is not None and dist <= nearby_radius
                for entry in getattr(chest, "items", ()) or ():
                    if not isinstance(entry, Mapping):
                        continue
                    name = entry.get("name")
                    cnt = entry.get("count")
                    if isinstance(name, str) and name and isinstance(cnt, int) and cnt > 0:
                        b = _bare(name)
                        all_chests[b] = all_chests.get(b, 0) + cnt
                        if is_nearby:
                            nearby_chests[b] = nearby_chests.get(b, 0) + cnt

    return SupplyView(
        on_hand=on_hand,
        nearby_chests=nearby_chests,
        all_chests=all_chests,
        nearest_chest_dist=nearest_dist,
    )


def find_nearby_chest_item(
    candidates: Iterable[str],
    observation: Mapping[str, Any] | None,
    world_memory: Any | None,
    *,
    max_dist: float = DEFAULT_NEARBY_CHEST_RADIUS,
    now: float | None = None,
    ttl_s: float = FRESH_TTL_S,
) -> ChestStockMatch | None:
    """Find the highest-priority item from ``candidates`` stored in a nearby known chest.

    Candidate order defines priority (e.g. ``diamond_sword`` before ``iron_sword``).
    Only considers chests in the same dimension within ``max_dist`` blocks of the bot.
    """
    if world_memory is None:
        return None
    list_chests = getattr(world_memory, "list_chests", None)
    if not callable(list_chests):
        return None
    bot_pos, bot_dim = _bot_pos_and_dim(observation)
    if bot_pos is None:
        return None
    try:
        chests = list_chests()
    except Exception:
        return None

    nearby: list[tuple[float, Any]] = []
    for chest in chests or ():
        if getattr(chest, "dimension", "overworld") != bot_dim:
            continue
        dist = math.hypot(
            bot_pos[0] - float(chest.x),
            bot_pos[1] - float(chest.y),
            bot_pos[2] - float(chest.z),
        )
        if dist <= max_dist:
            nearby.append((dist, chest))
    if not nearby:
        return None
    nearby.sort(key=lambda pair: pair[0])

    for raw_name in candidates:
        target = _bare(raw_name)
        if not target:
            continue
        for dist, chest in nearby:
            total = sum(
                int(entry.get("count") or 0)
                for entry in getattr(chest, "items", ()) or ()
                if isinstance(entry, Mapping) and _bare(str(entry.get("name") or "")) == target
            )
            if total > 0:
                fresh = True
                if now is not None and hasattr(chest, "is_fresh"):
                    fresh = bool(chest.is_fresh(now, ttl_s))
                return ChestStockMatch(
                    item=target,
                    count=total,
                    x=int(chest.x),
                    y=int(chest.y),
                    z=int(chest.z),
                    distance=dist,
                    fresh=fresh,
                )
    return None
