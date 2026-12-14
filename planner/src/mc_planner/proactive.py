"""Event-driven Proactive Companion Brain (Stage 2).

Consumes coarse change signals from Node Executor's ``GET /signals`` (the 4
generic change triggers + 45s change-gated heartbeat) together with the host's
60s behavior timeline, shared ``CoopState`` blackboard, and ``WorldMemory``.

Calls a fast non-thinking online LLM (with strict cooldowns and an explicit
``silent`` choice) so the bot behaves like a lively Minecraft teammate:
  - notices what the player is doing (building, mining, dusk approaching,
    sneak-wave greeting) and speaks naturally or proposes division of labor;
  - never spams (enforces think cooldown, speak cooldown and per-topic dedupe);
  - enforces safety boundaries: only whitelisted skills pass, and high-impact
    actions are automatically downgraded to a ``proposal`` awaiting host ok.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

from .arbiter.state_summary import summarize_observation
from .coop_state import CoopState, Proposal
from .dialogue import sanitize_chat
from .i18n import LanguageTracker, reply_language_instruction
from .model_client import ModelClient, ModelError
from .protocol import CRAFTABLE_ITEMS, SKILL_CATALOG, validate_skill_params
from .survival_needs import format_ore_stock_zh, recommend_survival_action
from .system1_gate import System1Gate, System1Verdict
from .world_memory import WorldMemory

ProactiveMode = Literal["silent", "act_quietly", "speak_and_or_propose"]

PROACTIVE_MAX_TOKENS = 200
PROACTIVE_MAX_SAY_CHARS = 80

_URGENT_CODES = frozenset(
    {"host_hurt", "phase_dusk", "phase_night", "host_sneak_wave", "host_coop_request"}
)

# Low-impact actions that may run directly on P4 without asking first.
LOW_IMPACT_SKILLS = frozenset({"place_torch", "pickup_items", "go_to_host", "share_supply", "follow", "equip_item"})

_SELF_SUPPLY_CRAFT_ITEMS = frozenset(
    {
        "wooden_sword",
        "stone_sword",
        "iron_sword",
        "wooden_pickaxe",
        "stone_pickaxe",
        "wooden_axe",
        "stone_axe",
        "wooden_hoe",
        "stone_hoe",
        "iron_pickaxe",
        "iron_axe",
        "iron_helmet",
        "iron_chestplate",
        "iron_leggings",
        "iron_boots",
        "torch",
        "stick",
        "oak_planks",
        "spruce_planks",
        "birch_planks",
        "jungle_planks",
        "acacia_planks",
        "dark_oak_planks",
        "crafting_table",
        "shield",
        "bread",
        "furnace",
        "chest",
    }
)
_SCARCE_AUTO_ORES = frozenset(
    {
        "coal_ore",
        "deepslate_coal_ore",
        "copper_ore",
        "deepslate_copper_ore",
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
_SELF_SUPPLY_COLLECT_BLOCKS = frozenset(
    {
        "stone",
        "cobblestone",
        "dirt",
        "sand",
        "gravel",
        "copper_ore",
        "deepslate_copper_ore",
    }
) | _SCARCE_AUTO_ORES
_SELF_SUPPLY_LIVESTOCK = frozenset({"chicken", "cow", "pig", "sheep", "rabbit"})

_DUSK_TEXT_RE = re.compile(r"(天黑|天快黑|入夜|太阳快?落山|夜里|夜晚)")
_ACTION_PROMISE_RE = re.compile(
    r"(我这就|我马上|这就去|马上去|我先去|我去帮你|我去挖|我去砍|我去采|我去捡|我去掏|我去取|我去箱子|去箱子里|我去翻|翻翻|我这就去|我这就合|我这就做|我这就给|我来合|我来挖|我来帮你|我贴过去|我靠过去|我帮你挖|我帮你取|我帮你掏|我帮你做|我给你|先帮你|拿点能用|拿点东西|给你[，,！!～~]*接着|先分你|跟我走|跟紧我|我带你|带你回|带路|我领路|前面带路|先带路)"
)
_NON_MOVEMENT_PROMISE_RE = re.compile(
    r"(掏|取出来|取出|拿出来|翻翻|翻一翻|拿点|炉子|熔炉|烧|床上|躺|睡|设复活点|复活点|重生点|合[成个把]?|做[一两三四五六七八九十\d]*[个把张面]?|搓[一两\d]*[个把]?|挖|采|砍|打[怪猎猪牛羊鸡兔]|剪|箱子|储箱|插火把|带路|领路|带你回|跟我走|跟紧我|回家)"
)
_QUESTION_CUE_RE = re.compile(r"([？?]|要不要|怎么样|行不行|好不好|可以吗|行吗|好吗|吗$)")


def _is_declarative_action_promise(text: str) -> bool:
    if not text or _QUESTION_CUE_RE.search(text):
        return False
    return _ACTION_PROMISE_RE.search(text) is not None


def _action_mismatches_say(skill_id: str, text: str) -> bool:
    """Detect dummy movement actions (`go_to_host`/`follow`) paired with non-movement promises."""
    if skill_id not in ("go_to_host", "follow"):
        return False
    if not _is_declarative_action_promise(text):
        return False
    return _NON_MOVEMENT_PROMISE_RE.search(text) is not None

_EPHEMERAL_OBS_RE = re.compile(
    r"(正移动|移动中|正在|光照为|已收好|约\d+秒后可收|在攻击|在室内.*活动|在床边|持.+应战|夜里在砍)"
)


def _is_ephemeral_observation(summary: str) -> bool:
    return _EPHEMERAL_OBS_RE.search(summary or "") is not None

PROACTIVE_SYSTEM_PROMPT = (
    "你是 Minecraft 里懂分寸、贴心陪伴玩家的伙伴。你尊重玩家的节奏与安排，不会擅自乱改地形或打乱玩家的计划。"
    "你会看到：玩家近60秒行为时间线、玩家看着的目标与手持物品、附近资源、地面掉落物、背包、最低生存缺口与共享协作黑板。"
    "无明确指令时的默认行为原则："
    "只主动做非破坏性辅助与顺手补给——插火把照明（place_torch）、捡地面可见掉落物（pickup_items）、跟在玩家附近陪伴（go_to_host）、"
    "顺手采集附近露面且「矿石库存(背包+仓库)」显示仍未达标的矿石（无需问玩家直接采够为止，存量已足的矿则不要重复采）、用包里已有原料顺手合成急需武器/镐/火把（craft_item），"
    "以及白天安全且缺正经口粮(<4)且快照“附近动物”里有猪/牛/羊/鸡/兔时，顺手打1~2只补肉（attack_mob，记得顺口说一声）；"
    "绝不要在玩家没安排时擅自挖石头/挖地道或跑去伐木砍树——若觉得需要，放进 proposal 礼貌问一句（如「要不要我去旁边砍点木头？」）等玩家答应再动手！"
    "如果当前不需要帮忙，果断选 silent。"
    "只输出严格 JSON 对象，不要输出任何额外文字或 Markdown："
    "{"
    "\"mode\":\"silent|act_quietly|speak_and_or_propose\","
    "\"topic\":\"dusk|build|mine|social|supply|combat|general\","
    "\"say\":\"不超过35字的活泼自然中文短句，带一点朋友感和情绪（mode为silent或act_quietly时留空）\","
    "\"proposal\":{\"summary\":\"简短提议\",\"skillId\":\"白名单技能(若提议具体行动如砍树/采矿/合成/熔炼务必填对应技能和params，好让玩家回‘好/go’立刻执行)或null\",\"params\":{},\"sharedGoal\":\"可选\",\"hostRole\":\"可选\",\"botRole\":\"可选\"},"
    "\"action\":{\"skillId\":\"白名单动作(见铁律5)\",\"params\":{}},"
    "\"updateRoles\":{\"sharedGoal\":\"可选\",\"hostRole\":\"可选\",\"botRole\":\"可选\"},"
    "\"remember\":{\"type\":\"preference|standing_order|short_goal|long_goal|observation\",\"key\":\"简短英文稳定键\",\"summary\":\"不超过30字的持久事实(95%轮次填null；严禁记录瞬时移动/打怪/光照/炉子倒计时等流水账，只记长期偏好、明确目标或稀有地标)\"}"
    "}。"
    "铁律："
    "1）一切行动必须基于快照里真实存在的信息：背包没有火把就不填place_torch；在野外露天绝不要主动place_torch浪费火把（只在矿洞/地道/室内暗处才插火把）；快照里没有“地面掉落物”就不填pickup_items；"
    "2）意图透明：当你准备去采稀有矿或捡东西时，优先顺口说一句要去干嘛，别一声不吭突然跑走；微小顺手动作（插火把/搓工具/靠回玩家）可 act_quietly；"
    "3）言行必须一致：没填对应可执行 action 时，绝不能在 say 里说“我这就去干/我去挖/我这就合/我这就去掏炉子/我去躺床/跟我走/我带你回家”，也绝不能用 go_to_host 充数；若【世界记忆】显示「家坐标：暂未记录」，绝不能假装认路，应诚实说明还没记住家坐标，建议点床设复活点或说「记住这里是我家」；"
    "4）不要重复刚刚说过的话或刚做完的动作，也不要刷屏催促同一话题；"
    "5）无指令时 action 仅允许：place_torch、pickup_items、go_to_host、follow、share_supply、chest(action=\"inspect\")、craft_item(背包已有原料 count<=8)、collect_blocks(仅限附近露面稀有/紧缺矿石 count<=4)、attack_mob(仅限白天安全缺正经口粮且附近动物可见时的猪牛羊鸡兔 count<=2)；"
    "当玩家明确允许你翻箱子/从箱子或储箱拿材料时，action 可直接填 chest(action=\"withdraw\", item=\"auto\") 或 chest(action=\"inspect\")，绝不要用 go_to_host 充数；当玩家要求带路去【世界记忆】里已记录的家/地点时，action 可填 travel(x, y, z)；"
    "当【世界记忆】中有进行中的短期目标（如给玩家打造铁套装备/准备某物品）且当前背包或附近箱子/熔炉具备下一步条件时，应主动在 action 里执行下一步（如 smelt(action=\"collect\")、chest(action=\"withdraw\", item=\"iron_ingot\", count=24)、craft_item(item=\"iron_helmet\"/\"iron_chestplate\"/\"iron_leggings\"/\"iron_boots\")、give_item）持续推进，不要干等或把已约定目标降级成空谈；"
    "挖石头/地道、伐木砍树、建造/熔炼/睡觉/存箱等，一律放进 proposal 先问玩家（玩家明确要求或正在执行已有短期目标时除外）；"
    "6）状态里的生命和饥饿数值是Bot你自己的，系统不提供玩家的血量或饥饿度，绝不能把自己的数值说成“你血量/你饥饿XX”；"
    "7）say 不得以 / 开头，口语自然简短。"
)


@dataclass
class ProactiveAction:
    skill_id: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProactiveDecision:
    mode: ProactiveMode = "silent"
    topic: str = "general"
    say: str | None = None
    action: ProactiveAction | None = None
    proposal: Proposal | None = None
    source: str = "noop"
    raw_text: str = ""
    latency_ms: float = 0.0
    system1: dict[str, Any] | None = None


def _is_low_impact(
    skill_id: str,
    params: Mapping[str, Any],
    *,
    direct_reply: bool = False,
    has_active_goal: bool = False,
) -> bool:
    if skill_id in LOW_IMPACT_SKILLS:
        return True
    if skill_id == "chest" and (
        params.get("action", "inspect") == "inspect"
        or ((direct_reply or has_active_goal) and params.get("action") == "withdraw")
    ):
        return True
    if skill_id == "craft_item":
        item = str(params.get("item") or "").split(":")[-1]
        count = int(params.get("count") or 1)
        if direct_reply or has_active_goal:
            return item in CRAFTABLE_ITEMS and 1 <= count <= 8
        return item in _SELF_SUPPLY_CRAFT_ITEMS and 1 <= count <= 8
    if skill_id == "collect_blocks":
        block = str(params.get("block") or "").split(":")[-1]
        count = int(params.get("count") or 1)
        if direct_reply:
            return (block.endswith("_log") or block in _SELF_SUPPLY_COLLECT_BLOCKS) and 1 <= count <= 12
        # Without an explicit player request, only auto-collect scarce exposed ores (never dig stone/logs).
        return block in _SCARCE_AUTO_ORES and 1 <= count <= 8
    if direct_reply and skill_id == "mine_blocks":
        block = str(params.get("block") or "").split(":")[-1]
        count = int(params.get("count") or 1)
        return block in _SELF_SUPPLY_COLLECT_BLOCKS and 1 <= count <= 8
    if (direct_reply or has_active_goal) and skill_id in ("give_item", "drop_item", "equip_item"):
        return True
    if (direct_reply or has_active_goal) and skill_id == "smelt" and params.get("action") in ("collect", "start"):
        return True
    if direct_reply and skill_id == "sleep" and params.get("setSpawnOnly") is True:
        return True
    if direct_reply and skill_id == "travel":
        return True
    if skill_id == "attack_mob":
        target = str(params.get("target") or "").split(":")[-1]
        count = int(params.get("count") or 1)
        return target in _SELF_SUPPLY_LIVESTOCK and 1 <= count <= 2
    return False


_FENCE_RE = re.compile(r"^```(?:json|JSON)?\s*\n?(.*?)\n?\s*```$", re.DOTALL)


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    m = _FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _inventory_counts(observation: Mapping[str, Any] | None) -> dict[str, int]:
    counts: dict[str, int] = {}
    if not isinstance(observation, Mapping):
        return counts
    inv = observation.get("inventory")
    if not isinstance(inv, list):
        return counts
    for entry in inv:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        count = entry.get("count")
        if isinstance(name, str) and name and isinstance(count, int) and count > 0:
            bare = name.split(":")[-1]
            counts[bare] = counts.get(bare, 0) + count
    return counts


_FOOD_NAMES = frozenset(
    {
        "cooked_beef",
        "cooked_porkchop",
        "cooked_mutton",
        "cooked_chicken",
        "cooked_cod",
        "cooked_salmon",
        "bread",
        "baked_potato",
        "apple",
        "golden_apple",
        "carrot",
        "melon_slice",
        "sweet_berries",
        "pumpkin_pie",
        "beef",
        "porkchop",
    }
)


def _has_visible_ground_drops(observation: Mapping[str, Any] | None) -> bool:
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


def _can_fulfill_skill(
    skill_id: str,
    params: Mapping[str, Any],
    observation: Mapping[str, Any] | None,
    *,
    direct_reply: bool = False,
) -> bool:
    """Reject hallucinated proposals/actions whose required inventory item or world target is missing."""
    if not isinstance(observation, Mapping):
        return True
    counts = _inventory_counts(observation)
    if skill_id == "place_torch":
        if counts.get("torch", 0) < 1:
            return False
        if not direct_reply:
            world = observation.get("world") if isinstance(observation.get("world"), Mapping) else {}
            sky = world.get("skyLight") if isinstance(world, Mapping) else None
            outdoors = world.get("outdoors") if isinstance(world, Mapping) else None
            if outdoors is True or (isinstance(sky, (int, float)) and sky >= 11):
                return False
        return True
    if skill_id == "pickup_items":
        # Grounded check: only run unprompted pickup_items when ground drops are actually visible.
        return direct_reply or _has_visible_ground_drops(observation)
    if skill_id == "craft_item":
        item = str(params.get("item") or "").split(":")[-1].strip().lower()
        wood_eq = sum(v for k, v in counts.items() if k.endswith("_planks")) + (
            sum(v for k, v in counts.items() if k.endswith("_log")) * 4
        )
        sticks = counts.get("stick", 0)
        if item == "torch":
            coal = counts.get("coal", 0) + counts.get("charcoal", 0)
            return coal >= 1 and (sticks >= 1 or wood_eq >= 2)
        if item == "crafting_table":
            # Never proactively craft a duplicate crafting table when we already carry one.
            return counts.get("crafting_table", 0) == 0 and wood_eq >= 4
        if item in ("wooden_sword", "wooden_pickaxe", "stone_sword", "stone_pickaxe"):
            cobble = counts.get("cobblestone", 0)
            if item.startswith("stone_") and cobble < (2 if item == "stone_sword" else 3):
                return False
            if item.startswith("wooden_") and wood_eq < (2 if item == "wooden_sword" else 3):
                return False
            return sticks >= 1 or wood_eq >= 2
        return True
    if skill_id in ("give_item", "drop_item", "equip_item"):
        item = str(params.get("item") or "").split(":")[-1].strip().lower()
        return bool(item) and counts.get(item, 0) >= 1
    if skill_id == "share_supply":
        item = params.get("item")
        if isinstance(item, str) and item:
            return counts.get(item.split(":")[-1], 0) >= 1
        cat = str(params.get("category") or "auto")
        if cat == "torch":
            return counts.get("torch", 0) >= 2
        if cat == "food":
            return any(counts.get(f, 0) >= 1 for f in _FOOD_NAMES)
        return sum(counts.values()) >= 1
    if skill_id == "smelt":
        if str(params.get("action") or "smelt") == "collect":
            return True
        inp = params.get("input")
        return isinstance(inp, str) and counts.get(inp.split(":")[-1], 0) >= 1
    return True


def _validated_skill(raw: Any) -> tuple[str, dict[str, Any]] | None:
    if not isinstance(raw, Mapping):
        return None
    skill_id = raw.get("skillId") or raw.get("skill_id")
    if not isinstance(skill_id, str) or skill_id not in SKILL_CATALOG:
        return None
    params = raw.get("params")
    params_dict = dict(params) if isinstance(params, Mapping) else {}
    errors = validate_skill_params(skill_id, params_dict)
    if errors:
        return None
    return skill_id, params_dict


class ProactiveBrain:
    """Evaluates Executor change signals and decides whether to stay silent, act, or chime in."""

    def __init__(
        self,
        *,
        model_client: ModelClient | None,
        coop: CoopState,
        world_memory: WorldMemory | None = None,
        system1_gate: System1Gate | None = None,
        lang_tracker: LanguageTracker | None = None,
        clock=time.monotonic,
        wall_clock=time.time,
        log=None,
    ) -> None:
        self.model_client = model_client
        self.coop = coop
        self.world_memory = world_memory
        self.system1_gate = system1_gate
        self.lang = lang_tracker or LanguageTracker()
        self._clock = clock
        self._wall_clock = wall_clock
        self._log = log or (lambda message: None)

    def _verdict_meta(self, verdict: System1Verdict | None) -> dict[str, Any] | None:
        if verdict is None:
            return None
        return {
            "mode": verdict.mode,
            "stance": verdict.stance,
            "confidence": round(verdict.confidence, 3),
            "decisionKind": verdict.decision_kind,
            "latencyMs": round(verdict.latency_ms, 1),
            "boundSkill": verdict.bound.skill_id if verdict.bound else None,
            "reason": verdict.reason,
        }

    def evaluate(
        self,
        signals: Sequence[Mapping[str, Any]],
        observation: Mapping[str, Any] | None,
        *,
        timeout_s: float = 3.0,
    ) -> ProactiveDecision:
        if not signals:
            return ProactiveDecision(mode="silent", source="no_signals")

        now_wall = self._wall_clock()
        is_direct_host_reply = any(str(s.get("code") or "") == "host_coop_request" for s in signals)
        urgent = any(str(s.get("code") or "") in _URGENT_CODES for s in signals)

        # Never talk to an empty server when the host player is not present,
        # and avoid noisy proactive chatter/tasks while the host is sleeping in bed.
        if not is_direct_host_reply and isinstance(observation, Mapping):
            host = observation.get("host")
            if not isinstance(host, Mapping) or not host.get("present"):
                return ProactiveDecision(mode="silent", source="host_absent")
            if host.get("sleeping") is True:
                return ProactiveDecision(mode="silent", source="host_sleeping")

        # Avoid overlapping proactive proposals when the bot is already busy with a player/plan task.
        current_task = observation.get("currentTask") if isinstance(observation, Mapping) else None
        bot_busy = isinstance(current_task, Mapping) and int(current_task.get("priority", 4)) <= 3

        # System 1 fast situational intuition (local JEV, ~4s cadence, 0 cloud cost).
        s1_verdict: System1Verdict | None = None
        if (
            not is_direct_host_reply
            and self.system1_gate is not None
            and self.system1_gate.mode != "off"
            and self.coop.can_run_system1(urgent=urgent, now=now_wall)
        ):
            self.coop.note_system1_eval(now=now_wall)
            s1_verdict = self.system1_gate.evaluate(
                signals,
                observation,
                self.coop,
                now_wall=now_wall,
                urgent=urgent,
                bot_busy=bot_busy,
                world_memory=self.world_memory,
            )
            if s1_verdict is not None and s1_verdict.mode == "active":
                meta = self._verdict_meta(s1_verdict)
                if s1_verdict.decision_kind == "silent":
                    return ProactiveDecision(
                        mode="silent",
                        source="system1_silent",
                        latency_ms=s1_verdict.latency_ms,
                        system1=meta,
                    )
                if s1_verdict.decision_kind == "act" and s1_verdict.bound is not None:
                    bound = s1_verdict.bound
                    if bound.survival_need_key:
                        self.coop.note_survival_need_attempt(bound.survival_need_key, now=now_wall)
                    if bound.activity_label:
                        self.coop.note_active_coop(bound.activity_label, now=now_wall)
                    say_text: str | None = None
                    if (
                        bound.say
                        and not self.coop.is_duplicate_proactive_line(bound.say, now=now_wall)
                        and self.coop.can_speak_proactively(topic=bound.topic, urgent=urgent, now=now_wall)
                    ):
                        cleaned = sanitize_chat(bound.say)
                        if cleaned:
                            say_text = cleaned
                            self.coop.clear_pending_proposal()
                            self.coop.mark_proactive_spoke(topic=bound.topic, now=now_wall)
                            self.coop.note_proactive_line(cleaned, now=now_wall)
                            self.coop.add_turn("bot", cleaned, now=now_wall)
                    return ProactiveDecision(
                        mode="speak_and_or_propose" if say_text else "act_quietly",
                        topic=bound.topic,
                        say=say_text,
                        action=ProactiveAction(skill_id=bound.skill_id, params=dict(bound.params)),
                        source=f"system1:{s1_verdict.stance}",
                        latency_ms=s1_verdict.latency_ms,
                        system1=meta,
                    )

        # System 2 slow strategic/social reasoning (Cloud LLM, ~28s cooldown).
        if not is_direct_host_reply and not self.coop.can_think_proactively(urgent=urgent, now=now_wall):
            return ProactiveDecision(
                mode="silent",
                source="think_cooldown",
                system1=self._verdict_meta(s1_verdict),
            )

        self.coop.note_proactive_thought(now=now_wall)

        if self.model_client is None:
            decision = self._deterministic_fallback(
                signals, observation, now_wall=now_wall, urgent=urgent, bot_busy=bot_busy
            )
            decision.system1 = self._verdict_meta(s1_verdict)
            return decision

        lang = self.lang.current()
        lang_hint = reply_language_instruction(lang)
        sys_prompt = f"{PROACTIVE_SYSTEM_PROMPT}\n{lang_hint}" if lang_hint else PROACTIVE_SYSTEM_PROMPT
        prompt = self._build_user_prompt(signals, observation, now_wall=now_wall)
        deadline = self._clock() + max(0.5, float(timeout_s))
        t0 = self._clock()
        try:
            res = self.model_client.complete(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=PROACTIVE_MAX_TOKENS,
                deadline=deadline,
                max_attempts=1,
            )
        except ModelError as exc:
            self._log(f"proactive model failed: {exc.category}")
            decision = self._deterministic_fallback(
                signals, observation, now_wall=now_wall, urgent=urgent, bot_busy=bot_busy
            )
            decision.system1 = self._verdict_meta(s1_verdict)
            return decision

        latency_ms = (self._clock() - t0) * 1000.0
        decision = self._parse_and_apply(
            res.content,
            signals=signals,
            observation=observation,
            now_wall=now_wall,
            urgent=urgent,
            direct_reply=is_direct_host_reply,
            bot_busy=bot_busy,
            latency_ms=latency_ms,
        )
        decision.system1 = self._verdict_meta(s1_verdict)
        return decision

    def _build_user_prompt(
        self,
        signals: Sequence[Mapping[str, Any]],
        observation: Mapping[str, Any] | None,
        *,
        now_wall: float,
    ) -> str:
        sig_lines = [
            f"- [{s.get('kind', '?')}:{s.get('code', '?')}] {s.get('summary', '')}"
            for s in signals[-5:]
        ]
        parts = [
            "【刚发生的环境/玩家变化】\n" + "\n".join(sig_lines),
            "【实时快照】\n" + summarize_observation(observation, max_tokens=500),
            "【矿石库存与缺口】\n" + format_ore_stock_zh(observation, self.world_memory),
            "【共享协作黑板】\n" + self.coop.format_context_zh(now=now_wall),
        ]
        if self.world_memory is not None:
            query_hint = " ".join(str(s.get("summary") or "") for s in signals[-3:])
            mem = self.world_memory.render_context(
                observation=observation, query_text=query_hint, now=now_wall, max_chars=480
            )
            if mem:
                parts.append("【世界记忆】\n" + mem)
        return "\n\n".join(parts)

    def _parse_and_apply(
        self,
        raw_text: str,
        *,
        signals: Sequence[Mapping[str, Any]] = (),
        observation: Mapping[str, Any] | None = None,
        now_wall: float,
        urgent: bool,
        direct_reply: bool = False,
        bot_busy: bool,
        latency_ms: float,
    ) -> ProactiveDecision:
        obj = _extract_json_object(raw_text)
        if obj is None:
            return ProactiveDecision(mode="silent", source="parse_failed", raw_text=raw_text, latency_ms=latency_ms)

        mode = str(obj.get("mode") or "silent")
        if mode not in ("silent", "act_quietly", "speak_and_or_propose"):
            mode = "silent"
        topic = str(obj.get("topic") or "general")[:40]
        raw_say_preview = obj.get("say") if isinstance(obj.get("say"), str) else ""
        sig_codes = {str(s.get("code") or "") for s in signals}
        if not direct_reply and (
            ("phase_dusk" in sig_codes or "phase_night" in sig_codes)
            or _DUSK_TEXT_RE.search(raw_say_preview) is not None
        ):
            topic = "dusk"

        roles = obj.get("updateRoles")
        if isinstance(roles, Mapping):
            self.coop.update_roles(
                shared_goal=roles.get("sharedGoal") if isinstance(roles.get("sharedGoal"), str) else None,
                host_role=roles.get("hostRole") if isinstance(roles.get("hostRole"), str) else None,
                bot_role=roles.get("botRole") if isinstance(roles.get("botRole"), str) else None,
                now=now_wall,
            )

        self._apply_selective_memory(obj.get("remember"), observation, now_wall=now_wall)

        if mode == "silent":
            return self._maybe_autonomous_survival_or_return(
                signals=signals,
                observation=observation,
                now_wall=now_wall,
                bot_busy=bot_busy,
                direct_reply=direct_reply,
                topic=topic,
                raw_text=raw_text,
                latency_ms=latency_ms,
            )

        has_active_goal = bool(self.coop.shared_goal) or (
            self.world_memory is not None
            and bool(self.world_memory.list_active_goals(horizon="short_term", now=now_wall))
        )

        # Validate optional action (strict whitelist + inventory check + anti-dup + low-impact enforcement)
        action: ProactiveAction | None = None
        downgraded_skill: tuple[str, dict[str, Any]] | None = None
        raw_action = obj.get("action")
        if not bot_busy and raw_action is not None:
            checked = _validated_skill(raw_action)
            if checked is not None:
                skill_id, params = checked
                if _can_fulfill_skill(skill_id, params, observation, direct_reply=direct_reply):
                    if _is_low_impact(
                        skill_id,
                        params,
                        direct_reply=direct_reply,
                        has_active_goal=has_active_goal,
                    ):
                        # Avoid re-running the exact same unprompted skill seconds ago; direct host requests always run.
                        if direct_reply or has_active_goal or not self.coop.was_skill_recently_completed(skill_id, within_s=15.0, now=now_wall):
                            action_params = dict(params)
                            if skill_id == "place_torch":
                                action_params.setdefault("skipIfLit", True)
                            action = ProactiveAction(skill_id=skill_id, params=action_params)
                    else:
                        # High-impact actions must be confirmed by the host first!
                        downgraded_skill = (skill_id, params)

        # Validate optional proposal (drop hallucinated skills whose inventory items are missing)
        proposal: Proposal | None = None
        raw_prop = obj.get("proposal")
        if isinstance(raw_prop, Mapping) and isinstance(raw_prop.get("summary"), str) and raw_prop["summary"].strip():
            checked_prop = _validated_skill(raw_prop)
            prop_skill: str | None = None
            prop_params: dict[str, Any] = {}
            if checked_prop is not None and _can_fulfill_skill(
                checked_prop[0], checked_prop[1], observation, direct_reply=direct_reply
            ):
                prop_skill, prop_params = checked_prop
            proposal = self.coop.set_proposal(
                raw_prop["summary"],
                skill_id=prop_skill,
                params=prop_params,
                shared_goal=raw_prop.get("sharedGoal") if isinstance(raw_prop.get("sharedGoal"), str) else None,
                host_role=raw_prop.get("hostRole") if isinstance(raw_prop.get("hostRole"), str) else None,
                bot_role=raw_prop.get("botRole") if isinstance(raw_prop.get("botRole"), str) else None,
                topic=topic,
                now=now_wall,
            )
        elif downgraded_skill is not None:
            proposal = self.coop.set_proposal(
                f"执行 {downgraded_skill[0]}",
                skill_id=downgraded_skill[0],
                params=downgraded_skill[1],
                topic=topic,
                now=now_wall,
            )

        # Anti-annoyance speech gating (direct replies to host chat are never silenced by cooldown)
        say_text: str | None = None
        raw_say = obj.get("say")
        # Word-action consistency guard: never promise or claim an action that
        # was dropped/not executed!
        action_was_dropped = raw_action is not None and action is None
        if mode == "speak_and_or_propose" and isinstance(raw_say, str) and raw_say.strip():
            cleaned = sanitize_chat(raw_say[:PROACTIVE_MAX_SAY_CHARS])
            is_dup = bool(cleaned) and not direct_reply and self.coop.is_duplicate_proactive_line(cleaned, now=now_wall)
            can_say = (not is_dup) and (
                direct_reply or self.coop.can_speak_proactively(topic=topic, urgent=urgent, now=now_wall)
            )
            if cleaned and can_say:
                # Reject dummy movement actions (`go_to_host`/`follow`) paired
                # with a non-movement promise (e.g. "我这就去炉子掏铁锭！" + go_to_host).
                if action is not None and _action_mismatches_say(action.skill_id, cleaned):
                    action = None
                    action_was_dropped = True
                if action is None and (action_was_dropped or _is_declarative_action_promise(cleaned)):
                    if (
                        direct_reply
                        and not bot_busy
                        and proposal is not None
                        and proposal.skill_id
                        and not _action_mismatches_say(proposal.skill_id, cleaned)
                        and _can_fulfill_skill(proposal.skill_id, proposal.params, observation, direct_reply=direct_reply)
                        and _is_low_impact(
                            proposal.skill_id,
                            proposal.params,
                            direct_reply=direct_reply,
                            has_active_goal=has_active_goal,
                        )
                    ):
                        action = ProactiveAction(skill_id=proposal.skill_id, params=dict(proposal.params))
                    elif direct_reply and downgraded_skill is not None and proposal is not None:
                        cleaned = sanitize_chat(f"需要我{proposal.summary}吗？回复「好」我就动手～")
                    elif direct_reply and (action_was_dropped or _is_declarative_action_promise(cleaned)):
                        cleaned = sanitize_chat("我这边眼下还缺条件没法直接动手，你可以再具体告诉我怎么做～")
                    elif not direct_reply:
                        cleaned = None
                if cleaned:
                    say_text = cleaned
                    if proposal is None:
                        self.coop.clear_pending_proposal()
                    if not direct_reply:
                        self.coop.mark_proactive_spoke(topic=topic, now=now_wall)
                        self.coop.note_proactive_line(cleaned, now=now_wall)
                    self.coop.add_turn("bot", cleaned, now=now_wall)

        if say_text is None and action is None:
            return ProactiveDecision(
                mode="silent",
                topic=topic,
                proposal=proposal,
                source="llm_gated",
                raw_text=raw_text,
                latency_ms=latency_ms,
            )

        effective_mode: ProactiveMode = "speak_and_or_propose" if say_text else "act_quietly"
        return ProactiveDecision(
            mode=effective_mode,
            topic=topic,
            say=say_text,
            action=action,
            proposal=proposal,
            source="llm",
            raw_text=raw_text,
            latency_ms=latency_ms,
        )

    def _maybe_autonomous_survival_or_return(
        self,
        *,
        signals: Sequence[Mapping[str, Any]],
        observation: Mapping[str, Any] | None,
        now_wall: float,
        bot_busy: bool,
        direct_reply: bool,
        topic: str,
        raw_text: str,
        latency_ms: float,
    ) -> ProactiveDecision:
        """During idle heartbeats, self-supply missing survival basics or drift back near host."""
        is_heartbeat = any(str(s.get("kind") or "") == "change_heartbeat" for s in signals)
        if bot_busy or direct_reply or not is_heartbeat or self.coop.is_quiet(now=now_wall):
            return ProactiveDecision(
                mode="silent", topic=topic, source="llm", raw_text=raw_text, latency_ms=latency_ms
            )
        need = recommend_survival_action(observation, world_memory=self.world_memory)
        if (
            need is not None
            and need.skill_id
            and self.coop.can_attempt_survival_need(need.key, cooldown_s=60.0, now=now_wall)
            and not self.coop.was_skill_recently_completed(need.skill_id, within_s=15.0, now=now_wall)
        ):
            self.coop.note_survival_need_attempt(need.key, now=now_wall)
            say_text: str | None = None
            is_chest_withdraw = need.skill_id == "chest" and need.params.get("action") == "withdraw"
            if (
                need.say_zh
                and not self.coop.is_duplicate_proactive_line(need.say_zh, now=now_wall)
                and (is_chest_withdraw or self.coop.can_speak_proactively(topic="supply", urgent=False, now=now_wall))
            ):
                say_text = sanitize_chat(need.say_zh)
                if say_text:
                    self.coop.mark_proactive_spoke(topic="supply", now=now_wall)
                    self.coop.note_proactive_line(say_text, now=now_wall)
                    self.coop.add_turn("bot", say_text, now=now_wall)
            return ProactiveDecision(
                mode="speak_and_or_propose" if say_text else "act_quietly",
                topic="supply",
                say=say_text,
                action=ProactiveAction(skill_id=need.skill_id, params=dict(need.params)),
                source="survival_baseline",
                raw_text=raw_text,
                latency_ms=latency_ms,
            )
        # Nothing else to do: if drifted > 10 blocks from host, calmly return near the player.
        if isinstance(observation, Mapping):
            host = observation.get("host")
            if isinstance(host, Mapping) and host.get("present"):
                dist = host.get("distance")
                if isinstance(dist, (int, float)) and 10.0 < float(dist) <= 48.0:
                    if not self.coop.was_skill_recently_completed("go_to_host", within_s=15.0, now=now_wall):
                        return ProactiveDecision(
                            mode="act_quietly",
                            topic="general",
                            action=ProactiveAction(skill_id="go_to_host", params={"range": 3}),
                            source="idle_return_host",
                            raw_text=raw_text,
                            latency_ms=latency_ms,
                        )
        return ProactiveDecision(
            mode="silent", topic=topic, source="llm", raw_text=raw_text, latency_ms=latency_ms
        )

    def _apply_selective_memory(
        self,
        raw_mem: Any,
        observation: Mapping[str, Any] | None,
        *,
        now_wall: float,
    ) -> None:
        """Persist validated selective memory items emitted by ProactiveBrain (zero extra LLM calls)."""
        if self.world_memory is None or not isinstance(raw_mem, Mapping):
            return
        mtype = str(raw_mem.get("type") or "").strip().lower()
        key = str(raw_mem.get("key") or "").strip().lower()[:64]
        summary = sanitize_chat(str(raw_mem.get("summary") or "").strip()[:50])
        if not key or not summary:
            return
        if mtype in ("short_goal", "long_goal"):
            horizon = "long_term" if mtype == "long_goal" else "short_term"
            self.world_memory.upsert_goal(
                key, horizon, summary, priority=70 if horizon == "long_term" else 60, now=now_wall
            )
            return
        if mtype in ("preference", "standing_order", "observation", "event"):
            if mtype == "observation" and _is_ephemeral_observation(summary):
                return
            x = y = z = None
            dim: str | None = None
            if mtype == "observation" and isinstance(observation, Mapping):
                bot = observation.get("bot")
                if isinstance(bot, Mapping):
                    if isinstance(bot.get("dimension"), str):
                        dim = bot["dimension"]
                    pos = bot.get("position")
                    if isinstance(pos, Mapping) and all(
                        isinstance(pos.get(k), (int, float)) for k in ("x", "y", "z")
                    ):
                        x, y, z = float(pos["x"]), float(pos["y"]), float(pos["z"])
            self.world_memory.remember(
                mtype,
                key,
                summary,
                x=x,
                y=y,
                z=z,
                dimension=dim,
                salience=0.8 if mtype in ("standing_order", "preference") else 0.65,
                now=now_wall,
            )

    def _deterministic_fallback(
        self,
        signals: Sequence[Mapping[str, Any]],
        observation: Mapping[str, Any] | None,
        *,
        now_wall: float,
        urgent: bool,
        bot_busy: bool,
    ) -> ProactiveDecision:
        """Lightweight lively fallback when offline/stub or model timed out."""
        codes = {str(s.get("code") or "") for s in signals}
        world = observation.get("world") if isinstance(observation, Mapping) else None
        interactables = set(world.get("nearbyInteractables") or []) if isinstance(world, Mapping) else set()
        has_bed = any(isinstance(b, str) and b.endswith("_bed") for b in interactables)

        lang = self.lang.current()
        if "phase_dusk" in codes and self.coop.can_speak_proactively(topic="dusk", urgent=True, now=now_wall):
            if lang == "en":
                msg = (
                    "Sun's going down — there's a bed nearby, want to sleep through the night?"
                    if has_bed
                    else "Sun's setting! Should we keep going or set up shelter for the night?"
                )
            else:
                msg = (
                    "快天黑啦！附近正好有床，要不要先睡一觉过夜？"
                    if has_bed
                    else "太阳快落山啦！咱们今晚是继续干活还是先找地方过夜？"
                )
            prop = self.coop.set_proposal(
                ("sleep through the night" if lang == "en" else "睡觉过夜")
                if has_bed
                else ("prepare shelter for the night" if lang == "en" else "准备过夜落脚点"),
                skill_id="sleep" if has_bed else None,
                topic="dusk",
                now=now_wall,
            )
            self.coop.mark_proactive_spoke(topic="dusk", now=now_wall)
            self.coop.add_turn("bot", msg, now=now_wall)
            return ProactiveDecision(mode="speak_and_or_propose", topic="dusk", say=msg, proposal=prop, source="fallback")

        if "host_sneak_wave" in codes and self.coop.can_speak_proactively(topic="social", urgent=True, now=now_wall):
            msg = (
                "Haha I saw your sneak-wave — what are we up to next?"
                if lang == "en"
                else "哈哈我看见你蹲起啦，接下来咱们干点啥？"
            )
            self.coop.mark_proactive_spoke(topic="social", now=now_wall)
            self.coop.add_turn("bot", msg, now=now_wall)
            return ProactiveDecision(mode="speak_and_or_propose", topic="social", say=msg, source="fallback")

        if "activity_building" in codes and self.coop.can_speak_proactively(topic="build", urgent=False, now=now_wall):
            msg = (
                "Building a base? Want me to chop some extra wood and watch your back?"
                if lang == "en"
                else "你在搭落脚点啦？要不要我去多砍点木头顺便帮你看后背？"
            )
            prop = self.coop.set_proposal(
                "chop 6 oak logs to help build" if lang == "en" else "去砍6个木头支援搭房子",
                skill_id="collect_blocks",
                params={"block": "oak_log", "count": 6},
                shared_goal="build shelter together" if lang == "en" else "一起搭落脚点过夜",
                host_role="build structure" if lang == "en" else "搭建落脚点框架",
                bot_role="gather wood and guard" if lang == "en" else "收集木头并协助照明护背",
                topic="build",
                now=now_wall,
            )
            self.coop.mark_proactive_spoke(topic="build", now=now_wall)
            self.coop.add_turn("bot", msg, now=now_wall)
            return ProactiveDecision(mode="speak_and_or_propose", topic="build", say=msg, proposal=prop, source="fallback")

        return ProactiveDecision(mode="silent", source="fallback_silent")
