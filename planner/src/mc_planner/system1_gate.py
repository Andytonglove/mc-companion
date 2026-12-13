"""System 1 Situational Intuition & Grounded Goal Binder (Local JEV Layer).

Bridges high-frequency perception (HostTracker timeline + gaze + nearbyResources
+ ground drops + CoopState blackboard) and low-frequency System 2 Cloud LLM
reasoning via a single-shot local ``v1/systemone`` typed classification (~100 ms,
zero API cost):

  1. Local JEV classifies the current situation into 1 of 6 orthogonal stances:
       - ``stay_silent``        (nothing needed -> skip cloud LLM)
       - ``assist_gather``      (help mine/chop the resource the player is working on)
       - ``support_logistics``  (pick up visible drops or light a dark area)
       - ``self_supply``        (fill the companion's own survival baseline gap)
       - ``regroup_near``       (return near the host when drifted away)
       - ``escalate_llm``       (social chat, new shared goal, proposal, or complex scene)

  2. JEV never invents free-form skill parameters: a generic Grounded Goal Binder
     binds the chosen stance to concrete, verified parameters strictly from live
     perception (actual nearby resources, actual ground drop entities, actual
     inventory/tool tier). If nothing grounded matches, no ungrounded action runs.

  3. Supports three rollout modes via ``MC_SYSTEM1_MODE``:
       - ``active``: execute high-confidence System 1 decisions & escalate the rest
       - ``shadow``: evaluate & log System 1 verdicts without altering System 2 flow
       - ``off``:    disabled
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from .arbiter.state_summary import summarize_observation
from .coop_state import CoopState
from .jev_client import TypedJudgeClient, TypedJudgeError
from .survival_needs import (
    _counts_with_equipment,
    format_ore_stock_zh,
    ore_deficit_for_block,
    recommend_survival_action,
)

System1Mode = Literal["off", "shadow", "active"]

SYSTEM1_INSTRUCTIONS = (
    "根据当前 Minecraft 局势，判断伙伴 Bot 此刻最应该做什么（只选最匹配的一项）。"
)

SYSTEM1_STANCE_CRITERIA: dict[str, str] = {
    "stay_silent": "玩家原地空闲或正在按自己方向挖地道/造东西，保持安静陪伴不乱插手",
    "assist_gather": "附近发现露面的紧缺稀有矿石（如铁/金/钻石，或缺煤时的煤矿），顺手一起采集",
    "support_logistics": "地面有掉落物去捡起，或光线太暗顺手插火把照明",
    "self_supply": "Bot 背包已有材料可顺手合成急需的武器/镐子/火把",
    "regroup_near": "玩家离 Bot 较远，主动走回玩家身边陪伴",
    "escalate_llm": "发生天黑/新变化或复杂局面，需要开口和玩家聊聊或先征求意见再动手",
}

DEFAULT_SYSTEM1_MIN_CONFIDENCE = 0.45
DEFAULT_SYSTEM1_SILENT_MIN_CONFIDENCE = 0.52
DEFAULT_SYSTEM1_TIMEOUT_S = 1.5

_TIMELINE_MINE_RE = re.compile(r"挖掘\s+([a-z0-9_]+)")

_WOOD_PICKAXE_OR_BETTER = (
    "wooden_pickaxe",
    "stone_pickaxe",
    "iron_pickaxe",
    "diamond_pickaxe",
    "netherite_pickaxe",
)
_STONE_PICKAXE_OR_BETTER = (
    "stone_pickaxe",
    "iron_pickaxe",
    "diamond_pickaxe",
    "netherite_pickaxe",
)
_IRON_PICKAXE_OR_BETTER = (
    "iron_pickaxe",
    "diamond_pickaxe",
    "netherite_pickaxe",
)

_GATHERABLE_ORES_WOOD_TIER = frozenset({"coal_ore", "deepslate_coal_ore", "stone", "cobblestone"})
_GATHERABLE_ORES_STONE_TIER = frozenset(
    {"iron_ore", "deepslate_iron_ore", "copper_ore", "deepslate_copper_ore", "lapis_ore", "deepslate_lapis_ore"}
)
_GATHERABLE_ORES_IRON_TIER = frozenset(
    {"gold_ore", "deepslate_gold_ore", "diamond_ore", "deepslate_diamond_ore", "redstone_ore", "deepslate_redstone_ore"}
)
_GATHERABLE_HAND_OK = frozenset(
    {
        "oak_log",
        "birch_log",
        "spruce_log",
        "jungle_log",
        "acacia_log",
        "dark_oak_log",
        "cherry_log",
        "mangrove_log",
        "dirt",
        "sand",
        "gravel",
        "clay",
        "wheat",
        "sugar_cane",
    }
)

_BLOCK_ZH: dict[str, str] = {
    "coal_ore": "煤矿",
    "deepslate_coal_ore": "深层煤矿",
    "iron_ore": "铁矿",
    "deepslate_iron_ore": "深层铁矿",
    "copper_ore": "铜矿",
    "deepslate_copper_ore": "深层铜矿",
    "gold_ore": "金矿",
    "deepslate_gold_ore": "深层金矿",
    "diamond_ore": "钻石矿",
    "deepslate_diamond_ore": "深层钻石矿",
    "stone": "石头",
    "cobblestone": "圆石",
    "oak_log": "橡木",
    "birch_log": "白桦木",
    "spruce_log": "云杉木",
    "acacia_log": "金合欢木",
    "dark_oak_log": "深色橡木",
    "cherry_log": "樱花木",
    "jungle_log": "丛林木",
    "mangrove_log": "红树林木",
}


@dataclass
class BoundSystem1Action:
    skill_id: str
    params: dict[str, Any] = field(default_factory=dict)
    say: str | None = None
    topic: str = "general"
    activity_label: str | None = None
    survival_need_key: str | None = None


@dataclass
class System1Verdict:
    mode: System1Mode
    stance: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    latency_ms: float = 0.0
    bound: BoundSystem1Action | None = None
    decision_kind: Literal["silent", "act", "escalate", "shadow"] = "escalate"
    reason: str = ""


def _bare(name: str) -> str:
    return name.split(":")[-1].strip().lower()


def _bot_can_harvest(block: str, counts: Mapping[str, int]) -> bool:
    b = _bare(block)
    if b in _GATHERABLE_HAND_OK or b.endswith("_log"):
        return True
    if b in _GATHERABLE_ORES_WOOD_TIER:
        return any(counts.get(p, 0) > 0 for p in _WOOD_PICKAXE_OR_BETTER)
    if b in _GATHERABLE_ORES_STONE_TIER:
        return any(counts.get(p, 0) > 0 for p in _STONE_PICKAXE_OR_BETTER)
    if b in _GATHERABLE_ORES_IRON_TIER:
        return any(counts.get(p, 0) > 0 for p in _IRON_PICKAXE_OR_BETTER)
    return False


def _has_visible_drops(observation: Mapping[str, Any] | None) -> bool:
    if not isinstance(observation, Mapping):
        return False
    entities = observation.get("entities")
    if not isinstance(entities, list):
        return False
    for ent in entities:
        if not isinstance(ent, Mapping):
            continue
        if str(ent.get("name") or "") == "item" or str(ent.get("type") or "") == "object":
            return True
    return False


_RARE_SCARCE_ORES = frozenset(
    {
        "iron_ore",
        "deepslate_iron_ore",
        "gold_ore",
        "deepslate_gold_ore",
        "diamond_ore",
        "deepslate_diamond_ore",
        "emerald_ore",
        "deepslate_emerald_ore",
        "lapis_ore",
        "deepslate_lapis_ore",
        "redstone_ore",
        "deepslate_redstone_ore",
        "ancient_debris",
    }
)
_COAL_ORES = frozenset({"coal_ore", "deepslate_coal_ore"})


def _extract_gather_target(
    observation: Mapping[str, Any] | None,
    counts: Mapping[str, int],
    world_memory: Any | None = None,
) -> tuple[str, int, int, int] | None:
    """Auto-bind nearby exposed ores that are currently below target stock (inventory + chests).

    Never unpromptedly digs generic terrain (stone/cobblestone/dirt/sand/gravel)
    or chops trees — those follow explicit player instructions or confirmed proposals.
    Once total stock (backpack + warehouse memory) reaches target, stops mining that ore.
    Returns ``(block_name, count_to_mine, current_stock, target_stock)`` or ``None``.
    """
    if not isinstance(observation, Mapping):
        return None
    world = observation.get("world") if isinstance(observation.get("world"), Mapping) else {}
    nearby_res = world.get("nearbyResources") if isinstance(world, Mapping) else None
    if not isinstance(nearby_res, list) or not nearby_res:
        return None

    # Each candidate: (priority, -dist, blk, mine_count, stock, target)
    candidates: dict[str, tuple[int, float, str, int, int, int]] = {}
    for entry in nearby_res:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
            continue
        blk = _bare(entry["name"])
        dist = entry.get("nearestDistance")
        d = float(dist) if isinstance(dist, (int, float)) else 99.0
        if d > 12.0:
            continue
        if not _bot_can_harvest(blk, counts):
            continue
        info = ore_deficit_for_block(blk, observation, world_memory)
        if info is None:
            continue
        stock, target, deficit, spec = info
        if deficit <= 0:
            continue
        mine_count = max(1, min(8, deficit))
        prev = candidates.get(blk)
        cand = (spec.priority, -d, blk, mine_count, stock, target)
        if prev is None or cand[:2] > prev[:2]:
            candidates[blk] = cand

    if not candidates:
        return None

    host = observation.get("host") if isinstance(observation.get("host"), Mapping) else {}
    # 1. Prefer a needed ore the player is already mining or looking at
    timeline = host.get("timeline") if isinstance(host, Mapping) else None
    if isinstance(timeline, list):
        for item in reversed(timeline):
            if not isinstance(item, str):
                continue
            m = _TIMELINE_MINE_RE.search(item)
            if m:
                blk = _bare(m.group(1))
                if blk in candidates:
                    _, _, b, cnt, st, tgt = candidates[blk]
                    return b, cnt, st, tgt
    gaze = host.get("gazeTarget") if isinstance(host, Mapping) else None
    if isinstance(gaze, Mapping) and isinstance(gaze.get("name"), str):
        gblk = _bare(gaze["name"])
        if gblk in candidates:
            _, _, b, cnt, st, tgt = candidates[gblk]
            return b, cnt, st, tgt

    # 2. Otherwise pick the highest-priority (rarest, then closest) needed exposed ore
    best = max(candidates.values(), key=lambda tup: tup[:2])
    return best[2], best[3], best[4], best[5]


def bind_system1_action(
    stance: str,
    observation: Mapping[str, Any] | None,
    coop: CoopState,
    *,
    now_wall: float,
    world_memory: Any | None = None,
) -> BoundSystem1Action | None:
    """Bind a high-level System 1 stance to a grounded, verifiable skill action."""
    if not isinstance(observation, Mapping):
        return None
    counts = _counts_with_equipment(observation)

    if stance == "assist_gather":
        picked = _extract_gather_target(observation, counts, world_memory=world_memory)
        if not picked:
            return None
        target, mine_count, stock, goal = picked
        if coop.was_skill_recently_completed("collect_blocks", within_s=35.0, now=now_wall):
            return None
        label_zh = _BLOCK_ZH.get(target, target)
        say_zh = f"旁边有露面的{label_zh}（当前存量{stock}/{goal}），我顺手采{mine_count}个补够！"
        return BoundSystem1Action(
            skill_id="collect_blocks",
            params={"block": target, "count": mine_count, "radius": 14},
            say=say_zh,
            topic="mine",
            activity_label=f"补采缺口矿石 {target}({stock}/{goal})",
        )

    if stance == "support_logistics":
        if _has_visible_drops(observation) and not coop.was_skill_recently_completed(
            "pickup_items", within_s=12.0, now=now_wall
        ):
            return BoundSystem1Action(
                skill_id="pickup_items",
                params={"maxDistance": 14},
                say="我去把地上掉的东西顺手捡一下！",
                topic="supply",
                activity_label="捡取地面掉落物",
            )
        world = observation.get("world") if isinstance(observation.get("world"), Mapping) else {}
        light = world.get("lightLevel") if isinstance(world, Mapping) else None
        sky = world.get("skyLight") if isinstance(world, Mapping) else None
        outdoors = world.get("outdoors") if isinstance(world, Mapping) else None
        is_outdoors = outdoors is True or (isinstance(sky, (int, float)) and sky >= 11)
        # Never waste torches outdoors under open sky; only auto-torch in genuinely
        # dark caves/tunnels/indoors (light <= 4) so we don't spam near existing torches.
        is_dark_indoors = (not is_outdoors) and isinstance(light, (int, float)) and light <= 4
        if is_dark_indoors and counts.get("torch", 0) >= 1 and not coop.was_skill_recently_completed(
            "place_torch", within_s=30.0, now=now_wall
        ):
            return BoundSystem1Action(
                skill_id="place_torch",
                params={"near": "bot", "skipIfLit": True},
                say=None,
                topic="supply",
                activity_label="顺手插火把照明",
            )
        return None

    if stance == "self_supply":
        need = recommend_survival_action(observation, world_memory=world_memory)
        if (
            need is not None
            and need.skill_id
            and coop.can_attempt_survival_need(need.key, cooldown_s=60.0, now=now_wall)
            and not coop.was_skill_recently_completed(need.skill_id, within_s=15.0, now=now_wall)
        ):
            return BoundSystem1Action(
                skill_id=need.skill_id,
                params=dict(need.params),
                say=need.say_zh,
                topic="supply",
                activity_label=f"补齐生存缺口:{need.label_zh}",
                survival_need_key=need.key,
            )
        return None

    if stance == "regroup_near":
        host = observation.get("host") if isinstance(observation.get("host"), Mapping) else {}
        if not isinstance(host, Mapping) or not host.get("present"):
            return None
        dist = host.get("distance")
        if not isinstance(dist, (int, float)) or dist <= 7.0 or dist > 64.0:
            return None
        if coop.was_skill_recently_completed("go_to_host", within_s=10.0, now=now_wall):
            return None
        return BoundSystem1Action(
            skill_id="go_to_host",
            params={"range": 3},
            say=None,
            topic="general",
            activity_label="靠回玩家身边",
        )

    return None


def build_system1_state(
    signals: Sequence[Mapping[str, Any]],
    observation: Mapping[str, Any] | None,
    coop: CoopState,
    *,
    now_wall: float,
    world_memory: Any | None = None,
) -> str:
    """Build a concise, zero-clutter factual state card tailored for local 0.5B JEV."""
    lines: list[str] = []
    sig_summaries = [str(s.get("summary") or s.get("code") or "") for s in signals[-3:] if isinstance(s, Mapping)]
    if sig_summaries:
        lines.append("最新事件：" + "；".join(sig_summaries))

    if isinstance(observation, Mapping):
        host = observation.get("host") if isinstance(observation.get("host"), Mapping) else {}
        if isinstance(host, Mapping) and host.get("present"):
            dist = host.get("distance")
            dist_txt = f"{float(dist):.1f}米" if isinstance(dist, (int, float)) else "未知距离"
            act = str(host.get("activity") or "idle")
            act_zh = {
                "mining": "正在挖矿/采方块",
                "building": "正在建造/放置方块",
                "fighting": "正在战斗",
                "moving": "正在移动",
                "organizing": "正在整理物品",
                "idle": "原地静止",
            }.get(act, act)
            timeline = host.get("timeline")
            tl_txt = ""
            if isinstance(timeline, list) and timeline:
                tl_txt = "；近期行为=" + " -> ".join(str(x) for x in timeline[-3:])
            lines.append(f"玩家：距离{dist_txt}，{act_zh}{tl_txt}")

        world = observation.get("world") if isinstance(observation.get("world"), Mapping) else {}
        phase = str(world.get("dayPhase") or "day") if isinstance(world, Mapping) else "day"
        phase_zh = {"dawn": "黎明", "day": "白天", "dusk": "黄昏", "night": "夜晚"}.get(phase, phase)
        light = world.get("lightLevel") if isinstance(world, Mapping) else None
        light_txt = f"光照{int(light)}({'暗' if int(light) <= 6 else '亮'})" if isinstance(light, (int, float)) else "光照未知"
        outdoors = world.get("outdoors") if isinstance(world, Mapping) else None
        sky = world.get("skyLight") if isinstance(world, Mapping) else None
        loc_txt = (
            "，野外露天"
            if outdoors is True or (outdoors is None and isinstance(sky, (int, float)) and sky >= 11)
            else ("，室内/矿洞" if outdoors is False or (isinstance(sky, (int, float)) and sky <= 6) else "")
        )
        lines.append(f"环境：{phase_zh}，{light_txt}{loc_txt}")

        nearby_res = world.get("nearbyResources") if isinstance(world, Mapping) else None
        if isinstance(nearby_res, list) and nearby_res:
            res_txt = "、".join(
                f"{r.get('name')}x{r.get('count', 1)}({r.get('nearestDistance', '?')}m)"
                for r in nearby_res[:4]
                if isinstance(r, Mapping) and r.get("name")
            )
            if res_txt:
                lines.append(f"附近可见资源：{res_txt}")
                lines.append(format_ore_stock_zh(observation, world_memory))

        entities = observation.get("entities")
        drops: list[str] = []
        animals: list[tuple[float, str]] = []
        if isinstance(entities, list):
            for ent in entities:
                if not isinstance(ent, Mapping):
                    continue
                if str(ent.get("name") or "") == "item" or str(ent.get("type") or "") == "object":
                    di = ent.get("droppedItem")
                    dname = di.get("name") if isinstance(di, Mapping) and di.get("name") else "item"
                    dcnt = di.get("count", 1) if isinstance(di, Mapping) else 1
                    ddist = ent.get("distance")
                    dtxt = f"{float(ddist):.1f}m" if isinstance(ddist, (int, float)) else "?"
                    drops.append(f"{dname}x{dcnt}({dtxt})")
                else:
                    ename = _bare(str(ent.get("name") or ""))
                    if ename in ("cow", "pig", "sheep", "chicken", "rabbit"):
                        adist = ent.get("distance")
                        ad_val = float(adist) if isinstance(adist, (int, float)) else 999.0
                        ad_txt = f"{ad_val:.1f}m" if ad_val < 999.0 else "?"
                        animals.append((ad_val, f"{ename}({ad_txt})"))
        if drops:
            lines.append("发现地面掉落物：" + "、".join(drops[:4]))
        if animals:
            animals.sort(key=lambda pair: pair[0])
            lines.append("附近动物：" + "、".join(label for _, label in animals[:4]))

        need = recommend_survival_action(observation)
        if need is not None:
            lines.append(f"Bot缺少生存物资：{need.label_zh}（{need.detail_zh}）")

    if coop.shared_goal:
        lines.append(f"当前共同目标：{coop.shared_goal}")
    active_coop = coop.current_active_coop(now=now_wall)
    if active_coop:
        lines.append(f"进行中协作：{active_coop}")
    return "\n".join(lines)


def build_grounded_candidates(
    observation: Mapping[str, Any] | None,
    coop: CoopState,
    *,
    now_wall: float,
    bot_busy: bool = False,
    world_memory: Any | None = None,
) -> tuple[dict[str, str], dict[str, BoundSystem1Action]]:
    """Construct only the currently grounded, physically feasible stances + silent/escalate."""
    criteria: dict[str, str] = {
        "stay_silent": SYSTEM1_STANCE_CRITERIA["stay_silent"],
    }
    bindings: dict[str, BoundSystem1Action] = {}
    if not bot_busy:
        for stance in ("assist_gather", "support_logistics", "self_supply", "regroup_near"):
            bound = bind_system1_action(
                stance, observation, coop, now_wall=now_wall, world_memory=world_memory
            )
            if bound is None:
                continue
            bindings[stance] = bound
            if stance == "assist_gather":
                blk = str(bound.params.get("block") or "")
                label = _BLOCK_ZH.get(blk, blk)
                criteria[stance] = f"玩家正在挖矿/采集，一起去挖附近的{label}"
            elif stance == "support_logistics":
                if bound.skill_id == "pickup_items":
                    criteria[stance] = "发现地面掉落物，立刻去把地上的物品捡起来"
                else:
                    criteria[stance] = "周围光线很暗，立刻插一根火把照明"
            elif stance == "self_supply":
                criteria[stance] = f"Bot缺少生存物资，先自己补齐（{bound.activity_label or bound.skill_id}）"
            elif stance == "regroup_near":
                criteria[stance] = "玩家距离太远，主动走回玩家身边"
    criteria["escalate_llm"] = SYSTEM1_STANCE_CRITERIA["escalate_llm"]
    return criteria, bindings


class System1Gate:
    """Fast local JEV situational intuition & gating layer before Cloud LLM."""

    def __init__(
        self,
        *,
        client: TypedJudgeClient,
        mode: System1Mode = "active",
        min_confidence: float = DEFAULT_SYSTEM1_MIN_CONFIDENCE,
        silent_min_confidence: float = DEFAULT_SYSTEM1_SILENT_MIN_CONFIDENCE,
        timeout_s: float = DEFAULT_SYSTEM1_TIMEOUT_S,
        clock=time.monotonic,
        log=None,
    ) -> None:
        self.client = client
        self.mode: System1Mode = mode
        self.min_confidence = float(min_confidence)
        self.silent_min_confidence = float(silent_min_confidence)
        self.timeout_s = float(timeout_s)
        self._clock = clock
        self._log = log or (lambda message: None)

    def evaluate(
        self,
        signals: Sequence[Mapping[str, Any]],
        observation: Mapping[str, Any] | None,
        coop: CoopState,
        *,
        now_wall: float,
        urgent: bool = False,
        bot_busy: bool = False,
        world_memory: Any | None = None,
    ) -> System1Verdict | None:
        if self.mode == "off" or not signals:
            return None
        state_text = build_system1_state(
            signals, observation, coop, now_wall=now_wall, world_memory=world_memory
        )
        criteria, bindings = build_grounded_candidates(
            observation, coop, now_wall=now_wall, bot_busy=bot_busy, world_memory=world_memory
        )
        deadline = self._clock() + max(0.3, self.timeout_s)
        try:
            res = self.client.decide(
                state=state_text,
                criteria=criteria,
                instructions=SYSTEM1_INSTRUCTIONS,
                deadline=deadline,
            )
        except TypedJudgeError as exc:
            self._log(f"system1 jev unavailable: {exc}")
            return None

        stance = res.choice
        conf = float(res.confidence)
        bound = bindings.get(stance)

        if self.mode == "shadow":
            self._log(
                f"system1[shadow] stance={stance} conf={conf:.2f} "
                f"bound={bound.skill_id if bound else None} latency={res.latency_ms:.0f}ms"
            )
            return System1Verdict(
                mode="shadow",
                stance=stance,
                confidence=conf,
                probabilities=dict(res.probabilities),
                latency_ms=res.latency_ms,
                bound=bound,
                decision_kind="shadow",
                reason="shadow_logged",
            )

        # Active mode decision routing
        if stance == "stay_silent":
            if not urgent and conf >= self.silent_min_confidence:
                self._log(
                    f"system1[active] silent conf={conf:.2f} latency={res.latency_ms:.0f}ms (saved cloud LLM)"
                )
                return System1Verdict(
                    mode="active",
                    stance=stance,
                    confidence=conf,
                    probabilities=dict(res.probabilities),
                    latency_ms=res.latency_ms,
                    bound=None,
                    decision_kind="silent",
                    reason="high_confidence_silent",
                )
            return System1Verdict(
                mode="active",
                stance=stance,
                confidence=conf,
                probabilities=dict(res.probabilities),
                latency_ms=res.latency_ms,
                bound=None,
                decision_kind="escalate",
                reason="urgent_or_low_conf_silent",
            )

        if stance == "escalate_llm":
            self._log(
                f"system1[active] escalate_llm conf={conf:.2f} latency={res.latency_ms:.0f}ms"
            )
            return System1Verdict(
                mode="active",
                stance=stance,
                confidence=conf,
                probabilities=dict(res.probabilities),
                latency_ms=res.latency_ms,
                bound=None,
                decision_kind="escalate",
                reason="stance_escalate",
            )

        if conf >= self.min_confidence and bound is not None and not bot_busy:
            self._log(
                f"system1[active] act stance={stance} skill={bound.skill_id} "
                f"conf={conf:.2f} latency={res.latency_ms:.0f}ms"
            )
            return System1Verdict(
                mode="active",
                stance=stance,
                confidence=conf,
                probabilities=dict(res.probabilities),
                latency_ms=res.latency_ms,
                bound=bound,
                decision_kind="act",
                reason="grounded_action_bound",
            )

        # Low confidence or ungrounded stance: never hallucinate an action; escalate or stay quiet.
        self._log(
            f"system1[active] ungrounded_or_low_conf stance={stance} conf={conf:.2f} "
            f"bound={bound.skill_id if bound else None} -> escalate"
        )
        return System1Verdict(
            mode="active",
            stance=stance,
            confidence=conf,
            probabilities=dict(res.probabilities),
            latency_ms=res.latency_ms,
            bound=None,
            decision_kind="escalate",
            reason="ungrounded_or_low_confidence",
        )


__all__ = [
    "System1Mode",
    "System1Gate",
    "System1Verdict",
    "BoundSystem1Action",
    "SYSTEM1_STANCE_CRITERIA",
    "SYSTEM1_INSTRUCTIONS",
    "DEFAULT_SYSTEM1_MIN_CONFIDENCE",
    "DEFAULT_SYSTEM1_SILENT_MIN_CONFIDENCE",
    "DEFAULT_SYSTEM1_TIMEOUT_S",
    "bind_system1_action",
    "build_system1_state",
]
