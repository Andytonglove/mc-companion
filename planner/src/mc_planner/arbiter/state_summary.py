"""Bounded observation summary used as model context (~2000 tokens).

The budget is a rough character-based estimate (four characters per token), not
a tokenizer.  Lines are truncated with an explicit omission note so the model
never mistakes a shortened line for complete data.

``focus_items`` exists so a future coordinator can prioritise the items the
original goal mentions, but the current Coordinator does **not** pass it: the
summary therefore follows the Node inventory order (already count-sorted),
which the specification describes as the actual behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from ..survival_needs import format_survival_needs_zh

APPROX_CHARS_PER_TOKEN = 4
DEFAULT_MAX_TOKENS = 2000
MAX_HOSTILES = 6
MAX_INVENTORY = 12
MAX_CHAT = 5
MAX_LINE_CHARS = 140


def estimate_tokens(text: str) -> int:
    """Rough 2000-token style estimate; explicitly not a tokenizer."""
    if not text:
        return 0
    return max(1, (len(text) + APPROX_CHARS_PER_TOKEN - 1) // APPROX_CHARS_PER_TOKEN)


def _truncate_line(text: str, limit: int = MAX_LINE_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 12] + f"…(+{len(text) - (limit - 12)}字)"


def order_inventory_for_focus(
    inventory: Sequence[Mapping[str, Any]],
    focus_items: Iterable[str] | None,
) -> list[Mapping[str, Any]]:
    """Put focus items first, then keep the original (count-sorted) order.

    Helper only: the coordinator does not wire this by default.
    """
    if not focus_items:
        return list(inventory)
    focus = {item.strip().lower() for item in focus_items if isinstance(item, str)}
    preferred: list[Mapping[str, Any]] = []
    rest: list[Mapping[str, Any]] = []
    for stack in inventory:
        name = stack.get("name") if isinstance(stack, Mapping) else None
        if isinstance(name, str) and name.lower() in focus:
            preferred.append(stack)
        else:
            rest.append(stack)
    return preferred + rest


@dataclass
class SummaryOptions:
    max_tokens: int = DEFAULT_MAX_TOKENS
    max_hostiles: int = MAX_HOSTILES
    max_inventory: int = MAX_INVENTORY
    max_chat: int = MAX_CHAT
    max_line_chars: int = MAX_LINE_CHARS


def _position(value: Any) -> str:
    if not isinstance(value, Mapping):
        return "?"
    try:
        return f"({float(value.get('x')):.1f}, {float(value.get('y')):.1f}, {float(value.get('z')):.1f})"
    except (TypeError, ValueError):
        return "?"


def _bot_line(observation: Mapping[str, Any]) -> str:
    bot = observation.get("bot")
    bot = bot if isinstance(bot, Mapping) else {}
    on_fire = bot.get("onFire")
    fire = "未知" if on_fire is None else ("是" if on_fire else "否")
    in_water = bot.get("inWater")
    water = "未知" if in_water is None else ("是" if in_water else "否")
    health = bot.get("health")
    food = bot.get("food")
    oxygen = bot.get("oxygen")
    return _truncate_line(
        f"Bot {bot.get('username', '?')} @ {_position(bot.get('position'))} "
        f"{bot.get('dimension', '?')} | 生命 {health}/20 饥饿 {food}/20 "
        f"氧气 {oxygen} 水中{water} 着火{fire}"
    )


def _host_line(observation: Mapping[str, Any]) -> str:
    host = observation.get("host")
    if not isinstance(host, Mapping) or not host.get("present"):
        return "主人 不在附近/未知"
    distance = host.get("distance")
    distance_text = f" 距离 {float(distance):.1f}m" if isinstance(distance, (int, float)) else ""
    extras: list[str] = []
    activity = host.get("activity")
    if isinstance(activity, str) and activity and activity != "unknown":
        extras.append(f"行为={activity}")
    held = host.get("heldItem")
    if isinstance(held, str) and held:
        extras.append(f"手持={held}")
    gaze = host.get("gazeTarget")
    if isinstance(gaze, Mapping) and isinstance(gaze.get("name"), str):
        extras.append(f"看着={gaze['name']}@{_position(gaze.get('position'))}")
    if host.get("lookingAtBot"):
        extras.append("正看着我")
    suffix = (" | " + " ".join(extras)) if extras else ""
    return _truncate_line(
        f"主人 {host.get('username', '?')}{distance_text} @ {_position(host.get('position'))}{suffix}"
    )


def _world_line(observation: Mapping[str, Any]) -> str | None:
    world = observation.get("world")
    if not isinstance(world, Mapping):
        return None
    parts: list[str] = []
    phase = world.get("dayPhase")
    if isinstance(phase, str) and phase and phase != "unknown":
        phase_zh = {"dawn": "黎明", "day": "白天", "dusk": "黄昏", "night": "夜晚"}.get(
            phase, phase
        )
        parts.append(f"时段={phase_zh}")
    light = world.get("lightLevel")
    if isinstance(light, (int, float)):
        parts.append(f"光照={int(light)}")
    outdoors = world.get("outdoors")
    sky = world.get("skyLight")
    if outdoors is True or (outdoors is None and isinstance(sky, (int, float)) and sky >= 11):
        parts.append("位置=野外露天")
    elif outdoors is False or (isinstance(sky, (int, float)) and sky <= 6):
        parts.append("位置=室内/矿洞")
    interactables = world.get("nearbyInteractables")
    if isinstance(interactables, list) and interactables:
        shown = [str(x) for x in interactables[:6] if isinstance(x, str)]
        if shown:
            parts.append("附近设施=" + "、".join(shown))
    resources = world.get("nearbyResources")
    if isinstance(resources, list) and resources:
        res_parts: list[str] = []
        for entry in resources[:5]:
            if not isinstance(entry, Mapping):
                continue
            rname = entry.get("name")
            rcount = entry.get("count")
            rdist = entry.get("nearestDistance")
            if isinstance(rname, str) and rname:
                cnt_txt = f"x{int(rcount)}" if isinstance(rcount, (int, float)) else ""
                dist_txt = f"({float(rdist):.1f}m)" if isinstance(rdist, (int, float)) else ""
                res_parts.append(f"{rname}{cnt_txt}{dist_txt}")
        if res_parts:
            parts.append("附近资源=" + "、".join(res_parts))
    if not parts:
        return None
    return _truncate_line("环境：" + " | ".join(parts))


def _dropped_items_line(observation: Mapping[str, Any]) -> str | None:
    entities = observation.get("entities")
    if not isinstance(entities, list):
        return None
    drops: list[tuple[float, str]] = []
    for entity in entities:
        if not isinstance(entity, Mapping):
            continue
        name = str(entity.get("name") or "")
        etype = str(entity.get("type") or "")
        if name != "item" and etype != "object":
            continue
        dist = entity.get("distance")
        d = float(dist) if isinstance(dist, (int, float)) else 999.0
        dropped = entity.get("droppedItem")
        if isinstance(dropped, Mapping) and isinstance(dropped.get("name"), str) and dropped.get("name"):
            cnt = dropped.get("count")
            cnt_txt = f"x{int(cnt)}" if isinstance(cnt, (int, float)) and int(cnt) > 1 else ""
            label = f"{dropped['name']}{cnt_txt}({d:.1f}m)"
        else:
            label = f"item({d:.1f}m)"
        drops.append((d, label))
    if not drops:
        return None
    drops.sort(key=lambda pair: pair[0])
    shown = [label for _, label in drops[:6]]
    extra = f"…(+{len(drops) - len(shown)}个)" if len(drops) > len(shown) else ""
    return _truncate_line("地面掉落物：" + "、".join(shown) + extra)


def _host_timeline_line(observation: Mapping[str, Any]) -> str | None:
    host = observation.get("host")
    if not isinstance(host, Mapping):
        return None
    timeline = host.get("timeline")
    if not isinstance(timeline, list) or not timeline:
        return None
    items = [str(entry) for entry in timeline[-6:] if isinstance(entry, str) and entry.strip()]
    if not items:
        return None
    return _truncate_line("玩家近60s：" + " → ".join(items))


_EDIBLE_ANIMALS = frozenset({"cow", "pig", "sheep", "chicken", "rabbit"})


def _animals_line(observation: Mapping[str, Any]) -> str | None:
    """Summarize nearby passive edible livestock so planners can see huntable food sources."""
    entities = observation.get("entities")
    if not isinstance(entities, list):
        return None
    animals: list[tuple[float, str]] = []
    for entity in entities:
        if not isinstance(entity, Mapping):
            continue
        name = str(entity.get("name") or "").split(":")[-1].strip().lower()
        if name not in _EDIBLE_ANIMALS:
            continue
        raw_dist = entity.get("distance")
        dist = float(raw_dist) if isinstance(raw_dist, (int, float)) else 999.0
        dist_text = f"{dist:.1f}m" if dist < 999.0 else "?"
        animals.append((dist, f"{name}({dist_text})"))
    if not animals:
        return None
    animals.sort(key=lambda pair: pair[0])
    shown = [label for _, label in animals[:6]]
    extra = f"…(+{len(animals) - len(shown)}只)" if len(animals) > len(shown) else ""
    return _truncate_line("附近动物：" + "、".join(shown) + extra)


def _entities(observation: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    entities = observation.get("entities")
    if not isinstance(entities, list):
        return []
    hostiles = [
        entity
        for entity in entities
        if isinstance(entity, Mapping) and entity.get("category") == "hostile"
    ]
    hostiles.sort(
        key=lambda entity: float(entity.get("distance") or 0.0)
        if isinstance(entity.get("distance"), (int, float))
        else 0.0
    )
    return hostiles


def summarize_observation(
    observation: Mapping[str, Any] | None,
    *,
    focus_items: Iterable[str] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """Build the bounded prompt summary for one observation."""
    if (
        not isinstance(observation, Mapping)
        or not observation
        or not isinstance(observation.get("bot"), Mapping)
    ):
        return "（没有可用的游戏快照）"
    options = SummaryOptions(max_tokens=max_tokens)
    lines: list[str] = []

    current = observation.get("currentTask")
    if isinstance(current, Mapping):
        task = (
            f"当前任务 {current.get('skillId', '?')} "
            f"taskId={current.get('taskId', '?')} 优先级={current.get('priority', '?')}"
        )
    else:
        task = "当前任务 无"
    lines.append(
        _truncate_line(
            f"会话 {observation.get('sessionId', '?')} | {task}"
        )
    )
    lines.append(_bot_line(observation))
    lines.append(_host_line(observation))
    world_line = _world_line(observation)
    if world_line:
        lines.append(world_line)
    timeline_line = _host_timeline_line(observation)
    if timeline_line:
        lines.append(timeline_line)

    hostiles = _entities(observation)
    if hostiles:
        shown = hostiles[: options.max_hostiles]
        pieces = []
        for entity in shown:
            distance = entity.get("distance")
            distance_text = (
                f"{float(distance):.1f}m" if isinstance(distance, (int, float)) else "?"
            )
            pieces.append(f"{entity.get('name', '?')} {distance_text}")
        line = "敌对 " + str(len(hostiles)) + "：" + "、".join(pieces)
        if len(hostiles) > len(shown):
            line += f"…(+{len(hostiles) - len(shown)}个)"
        lines.append(_truncate_line(line))
    else:
        lines.append("敌对 0")

    drops_line = _dropped_items_line(observation)
    if drops_line:
        lines.append(drops_line)

    animals_line = _animals_line(observation)
    if animals_line:
        lines.append(animals_line)

    inventory = observation.get("inventory")
    stacks = [stack for stack in inventory if isinstance(stack, Mapping)] if isinstance(inventory, list) else []
    ordered = order_inventory_for_focus(stacks, focus_items)
    shown = ordered[: options.max_inventory]
    pieces = [
        f"{stack.get('name', '?')} x{stack.get('count', 0)}" for stack in shown
    ]
    line = f"背包 {len(stacks)} 栈：" + ("、".join(pieces) if pieces else "空")
    if len(ordered) > len(shown):
        line += f"…(+{len(ordered) - len(shown)}栈)"
    lines.append(_truncate_line(line))

    equipment = observation.get("equipment")
    if isinstance(equipment, Mapping):
        equipped = [
            f"{slot}={item}"
            for slot, item in equipment.items()
            if isinstance(item, str) and item
        ]
        lines.append(_truncate_line("装备：" + ("、".join(equipped) if equipped else "无")))

    survival_line = format_survival_needs_zh(observation)
    if survival_line:
        lines.append(_truncate_line(survival_line))

    chat = observation.get("chat")
    if isinstance(chat, list) and chat:
        recent = [line for line in chat if isinstance(line, Mapping)][-options.max_chat :]
        for message in recent:
            lines.append(
                _truncate_line(
                    f"聊天 {message.get('username', '?')}：{message.get('message', '')}"
                )
            )
        if len(chat) > len(recent):
            lines.append(f"聊天（省略较早 {len(chat) - len(recent)} 条）")

    text = "\n".join(lines)
    if estimate_tokens(text) <= options.max_tokens:
        return text
    kept: list[str] = []
    omitted = 0
    for line in lines:
        candidate = "\n".join(kept + [line])
        if estimate_tokens(candidate) > options.max_tokens - 8:
            omitted += 1
            continue
        kept.append(line)
    if omitted and kept:
        kept.append(f"（摘要已截断：省略 {omitted} 行）")
    while kept and estimate_tokens("\n".join(kept)) > options.max_tokens and len(kept) > 1:
        kept.pop(-2)
        omitted += 1
    if omitted and kept and not kept[-1].startswith("（摘要已截断"):
        kept.append(f"（摘要已截断：省略 {omitted} 行）")
    return "\n".join(kept) if kept else _truncate_line(lines[0] if lines else "（空）")


__all__ = [
    "summarize_observation",
    "order_inventory_for_focus",
    "estimate_tokens",
    "SummaryOptions",
    "MAX_HOSTILES",
    "MAX_INVENTORY",
    "MAX_CHAT",
    "DEFAULT_MAX_TOKENS",
]
