"""Read-only dialogue: local replies first, bounded LLM chat as a fallback.

Chat/query commands never authorise body actions.  The local replies (greeting,
status, inventory) are answered without any model call and without touching the
executor.  Longer chat goes through the same OpenAI-compatible client with
``max_tokens=180``; the final text is hard-capped at 180 characters, newlines
are removed and a leading ``/`` (a command) is rejected.  This is a length and
shape guard, not a complete prompt-injection defence.
"""

from __future__ import annotations

import re
import time
from collections import Counter
from typing import Any, Mapping, Sequence

from .i18n import LangCode, detect_message_lang, en_item, reply_language_instruction
from .model_client import ModelClient, ModelError

CHAT_MAX_TOKENS = 180
CHAT_MAX_CHARS = 180
LOCAL_MAX_CHARS = 190
FALLBACK_CHAT = "我在听，请继续说。"
FALLBACK_CHAT_EN = "I'm listening, go ahead!"

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE = re.compile(r"\s+")

_GREETINGS = ("你好", "您好", "嗨", "哈喽", "早上好", "晚上好", "hello", "hi", "hey")
_STATUS_WORDS = (
    "状态",
    "在干嘛",
    "干什么",
    "怎么样",
    "还好吗",
    "血量",
    "生命",
    "饥饿",
    "吃了吗",
    "status",
    "how are you",
    "what are you doing",
    "your health",
)
_INVENTORY_WORDS = (
    "背包",
    "包里",
    "包里面",
    "身上有什么",
    "带着什么",
    "带了什么",
    "库存",
    "物品栏",
    "有什么东西",
    "有什么物品",
    "有几个",
    "inventory",
    "backpack",
    "what do you have",
)



# Natural-language rendering of inventory totals (the host reads chat, not JSON).
_ITEM_ZH = {
    "oak_log": "橡木原木",
    "spruce_log": "云杉原木",
    "birch_log": "白桦原木",
    "jungle_log": "丛林原木",
    "acacia_log": "金合欢原木",
    "dark_oak_log": "深色橡木原木",
    "cherry_log": "樱花原木",
    "mangrove_log": "红树林原木",
    "logs": "原木",
    "oak_planks": "橡木木板",
    "spruce_planks": "云杉木板",
    "birch_planks": "白桦木板",
    "jungle_planks": "丛林木板",
    "acacia_planks": "金合欢木板",
    "dark_oak_planks": "深色橡木木板",
    "planks": "木板",
    "crafting_table": "工作台",
    "stick": "木棍",
    "wooden_sword": "木剑",
    "stone_sword": "石剑",
    "iron_sword": "铁剑",
    "diamond_sword": "钻石剑",
    "wooden_axe": "木斧",
    "stone_axe": "石斧",
    "iron_axe": "铁斧",
    "diamond_axe": "钻石斧",
    "wooden_shovel": "木铲",
    "stone_shovel": "石铲",
    "iron_shovel": "铁铲",
    "diamond_shovel": "钻石铲",
    "wooden_pickaxe": "木镐",
    "stone_pickaxe": "石镐",
    "iron_pickaxe": "铁镐",
    "diamond_pickaxe": "钻石镐",
    "wooden_hoe": "木锄",
    "stone_hoe": "石锄",
    "iron_hoe": "铁锄",
    "shield": "盾牌",
    "furnace": "熔炉",
    "chest": "箱子",
    "shears": "剪刀",
    "bucket": "铁桶",
    "flint_and_steel": "打火石",
    "bow": "弓",
    "arrow": "箭",
    "white_bed": "白床",
    "red_bed": "红床",
    "oak_door": "橡木门",
    "iron_helmet": "铁头盔",
    "iron_chestplate": "铁胸甲",
    "iron_leggings": "铁护腿",
    "iron_boots": "铁靴子",
    "diamond_helmet": "钻石头盔",
    "diamond_chestplate": "钻石胸甲",
    "diamond_leggings": "钻石护腿",
    "diamond_boots": "钻石靴子",
    "raw_iron": "粗铁",
    "raw_copper": "粗铜",
    "raw_gold": "粗金",
    "iron_ingot": "铁锭",
    "gold_ingot": "金锭",
    "copper_ingot": "铜锭",
    "diamond": "钻石",
    "coal": "煤炭",
    "charcoal": "木炭",
    "flint": "燧石",
    "string": "线",
    "leather": "皮革",
    "feather": "羽毛",
    "white_wool": "白羊毛",
    "wheat": "小麦",
    "obsidian": "黑曜石",
    "cooked_beef": "熟牛排",
    "beef": "生牛肉",
    "cooked_porkchop": "熟猪排",
    "porkchop": "生猪肉",
    "chicken": "生鸡肉",
    "cooked_chicken": "熟鸡肉",
    "mutton": "生羊肉",
    "cooked_mutton": "熟羊肉",
    "bread": "面包",
    "apple": "苹果",
    "stone": "石头",
    "cobblestone": "圆石",
    "cobbled_deepslate": "深板岩圆石",
    "blackstone": "黑石",
    "dirt": "泥土",
    "sand": "沙子",
    "torch": "火把",
}
_ITEM_UNITS = (
    ("planks", "块"),
    ("log", "根"),
    ("table", "张"),
    ("pickaxe", "把"),
    ("axe", "把"),
    ("sword", "把"),
    ("shovel", "把"),
    ("hoe", "把"),
    ("shears", "把"),
    ("bow", "把"),
    ("arrow", "支"),
    ("bucket", "个"),
    ("bed", "张"),
    ("shield", "面"),
    ("stick", "根"),
    ("beef", "块"),
    ("porkchop", "块"),
    ("mutton", "块"),
    ("bread", "个"),
)
_REASONING_WORDS = (
    "够",
    "能不能",
    "可以做",
    "能做",
    "需要",
    "建议",
    "推荐",
    "值不值",
    "哪个多",
    "比较",
    "缺",
    "差",
    "材料",
    "配方",
    "怎么",
)


def _bare(name: str) -> str:
    return name.split(":")[-1]


def _zh_item(name: str) -> str:
    bare = _bare(name)
    return _ITEM_ZH.get(bare, bare.replace("_", " "))


def zh_item(name: str) -> str:
    """Public Chinese display name for a Minecraft item/block ID."""
    return _zh_item(name)


def _unit_for(name: str) -> str:
    bare = _bare(name)
    for key, unit in _ITEM_UNITS:
        if key in bare:
            return unit
    return "个"


def format_shortages_zh(shortages: Any) -> str:
    """Render a crafting shortage list ([{name, count}, ...]) as natural Chinese."""
    if not isinstance(shortages, list):
        return ""
    parts: list[str] = []
    for entry in shortages:
        if not isinstance(entry, Mapping):
            continue
        name = entry.get("name")
        count = entry.get("count")
        if isinstance(name, str) and name and isinstance(count, int) and count > 0:
            parts.append(f"{count} {_unit_for(name)}{_zh_item(name)}")
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return "、".join(parts[:-1]) + "和 " + parts[-1]


_KEY_ITEM_SUFFIXES = (
    "_sword",
    "_pickaxe",
    "_axe",
    "_shovel",
    "_helmet",
    "_chestplate",
    "_leggings",
    "_boots",
    "_log",
    "_planks",
    "_ore",
    "_ingot",
)
_KEY_ITEMS = frozenset(
    {
        "coal",
        "charcoal",
        "stick",
        "torch",
        "cobblestone",
        "stone",
        "crafting_table",
        "furnace",
        "chest",
        "shield",
        "diamond",
        "cooked_beef",
        "cooked_porkchop",
        "cooked_chicken",
        "cooked_mutton",
        "bread",
        "apple",
        "beef",
        "porkchop",
        "chicken",
        "mutton",
    }
)


def _is_key_survival_item(name: str) -> bool:
    bare = _bare(name)
    return bare in _KEY_ITEMS or any(bare.endswith(sfx) for sfx in _KEY_ITEM_SUFFIXES)


def _inventory_phrase(totals: list[tuple[str, int]], *, limit: int = 24) -> str:
    # Prioritize survival/crafting essentials (tools, coal, stick, torch, food, logs)
    # ahead of bulk clutter (dirt, seeds, rotten flesh) so dialogue never misses coal/sticks.
    ordered = sorted(
        totals,
        key=lambda pair: (0 if _is_key_survival_item(pair[0]) else 1, -pair[1], pair[0]),
    )
    pieces = [f"{count} {_unit_for(name)}{_zh_item(name)}" for name, count in ordered[:limit]]
    if not pieces:
        return "什么都没有"
    if len(pieces) == 1:
        return pieces[0]
    return "、".join(pieces[:-1]) + "和 " + pieces[-1]


def inventory_summary(observation: Mapping[str, Any] | None) -> str:
    """One natural Chinese sentence about the current inventory."""
    totals = aggregate_inventory(observation)
    if not totals:
        return "背包是空的"
    return _inventory_phrase(totals, limit=24)

def classify_local(text: str) -> str | None:
    """Return ``greeting``/``status``/``inventory`` or ``None``."""
    lowered = (text or "").strip().lower()
    if not lowered:
        return None
    if any(word in lowered for word in _INVENTORY_WORDS):
        return "inventory"
    if any(word in lowered for word in _STATUS_WORDS):
        return "status"
    latin = re.search(r"\b(hello|hi|hey)\b", lowered) is not None
    chinese = any(word in lowered for word in ("你好", "您好", "哈喽", "早上好", "晚上好", "嗨"))
    if (latin or chinese) and len(lowered) <= 20:
        return "greeting"
    return None


def sanitize_chat(text: Any) -> str | None:
    """Normalise chat for ``POST /say``; ``None`` means "do not send"."""
    if not isinstance(text, str):
        return None
    cleaned = _CONTROL.sub(" ", text.replace("\r", " ").replace("\n", " ").replace("\t", " "))
    cleaned = _WHITESPACE.sub(" ", cleaned).strip()
    if not cleaned or cleaned.startswith("/"):
        return None
    if len(cleaned) > CHAT_MAX_CHARS:
        cleaned = cleaned[:CHAT_MAX_CHARS]
    return cleaned


def aggregate_inventory(observation: Mapping[str, Any] | None) -> list[tuple[str, int]]:
    """Sum stacks by name (only the inventory skill does this, spec 7.1)."""
    if not isinstance(observation, Mapping):
        return []
    inventory = observation.get("inventory")
    if not isinstance(inventory, list):
        return []
    totals: Counter[str] = Counter()
    for stack in inventory:
        if not isinstance(stack, Mapping):
            continue
        name = stack.get("name")
        count = stack.get("count")
        if isinstance(name, str) and isinstance(count, int) and not isinstance(count, bool):
            totals[name] += max(0, count)
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


def _task_text(observation: Mapping[str, Any] | None) -> str:
    if not isinstance(observation, Mapping):
        return "没有当前任务"
    current = observation.get("currentTask")
    if not isinstance(current, Mapping):
        return "没有当前任务"
    skill = current.get("skillId")
    return f"正在执行 {skill}" if isinstance(skill, str) and skill else "没有当前任务"


def _host_text(observation: Mapping[str, Any] | None) -> str:
    if not isinstance(observation, Mapping):
        return ""
    host = observation.get("host")
    if not isinstance(host, Mapping) or not host.get("present"):
        return ""
    username = host.get("username")
    distance = host.get("distance")
    if isinstance(username, str) and isinstance(distance, (int, float)):
        return f"主人在附近（{distance:.1f}米）"
    return "主人在附近" if isinstance(username, str) else ""


def _bot_text(observation: Mapping[str, Any] | None) -> str:
    if not isinstance(observation, Mapping):
        return ""
    bot = observation.get("bot")
    if not isinstance(bot, Mapping):
        return ""
    health = bot.get("health")
    food = bot.get("food")
    pieces = []
    if isinstance(health, (int, float)):
        pieces.append(f"生命 {health:g}")
    if isinstance(food, (int, float)):
        pieces.append(f"饥饿 {food:g}")
    return "，".join(pieces)


def _trim(text: str, limit: int = LOCAL_MAX_CHARS) -> str:
    text = _WHITESPACE.sub(" ", text.replace("\n", " ")).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Dialogue:
    """Local read-only replies plus a bounded chat fallback."""

    def __init__(
        self,
        chat_client: ModelClient | None = None,
        *,
        clock=time.monotonic,
        log=None,
    ) -> None:
        self.chat_client = chat_client
        self._clock = clock
        self._log = log or (lambda message: None)

    def local_reply(
        self,
        text: str,
        observation: Mapping[str, Any] | None = None,
        *,
        lang: LangCode | None = None,
    ) -> str | None:
        kind = classify_local(text)
        if kind is None:
            return None
        eff_lang: LangCode = lang if lang in ("zh", "en") else (detect_message_lang(text) or "zh")
        if eff_lang == "en":
            bot = observation.get("bot") if isinstance(observation, Mapping) else None
            hp = bot.get("health") if isinstance(bot, Mapping) else None
            food = bot.get("food") if isinstance(bot, Mapping) else None
            cur = observation.get("currentTask") if isinstance(observation, Mapping) else None
            task_en = (
                f"running {cur.get('skillId')}"
                if isinstance(cur, Mapping) and isinstance(cur.get("skillId"), str) and cur.get("skillId")
                else "idle"
            )
            stats_en = ", ".join(
                bit
                for bit in (
                    f"HP {hp:g}" if isinstance(hp, (int, float)) else "",
                    f"food {food:g}" if isinstance(food, (int, float)) else "",
                )
                if bit
            )
            if kind == "greeting":
                parts = ["Hey!", stats_en, task_en]
                return _trim(", ".join(p for p in parts if p))
            if kind == "status":
                dim = bot.get("dimension") if isinstance(bot, Mapping) and isinstance(bot.get("dimension"), str) else ""
                parts = [task_en, stats_en, f"in {dim}" if dim else ""]
                return _trim(", ".join(p for p in parts if p))
            lowered = (text or "").lower()
            if any(word in lowered for word in ("enough", "can we", "missing", "need", "craft", "make")):
                return None
            totals = aggregate_inventory(observation)
            if not totals:
                return "My inventory is empty."
            for name, count in totals:
                if name in lowered or en_item(name) in lowered:
                    return _trim(f"I have {count} {en_item(name)} in my inventory.")
            ordered = sorted(
                totals,
                key=lambda pair: (0 if _is_key_survival_item(pair[0]) else 1, -pair[1], pair[0]),
            )
            summary = ", ".join(f"{cnt} {en_item(nm)}" for nm, cnt in ordered[:8])
            suffix = f" (+{len(totals) - 8} more)" if len(totals) > 8 else ""
            return _trim(f"Inventory: {summary}{suffix}.")

        if kind == "greeting":
            host = _host_text(observation)
            status = _bot_text(observation)
            parts = ["你好！"]
            if status:
                parts.append(status)
            if host:
                parts.append(host)
            parts.append(_task_text(observation))
            return _trim("，".join(parts))
        if kind == "status":
            parts = [_task_text(observation)]
            status = _bot_text(observation)
            if status:
                parts.append(status)
            host = _host_text(observation)
            if host:
                parts.append(host)
            bot = observation.get("bot") if isinstance(observation, Mapping) else None
            if isinstance(bot, Mapping):
                dimension = bot.get("dimension")
                if isinstance(dimension, str):
                    parts.append(f"位于 {dimension}")
            return _trim("，".join(parts))
        # inventory
        lowered = (text or "").lower()
        if any(word in lowered for word in _REASONING_WORDS):
            # Questions like "这些够做个工作台吗" or "做石剑还缺什么材料"
            # need the model to reason over the backpack + recipe check even
            # when the backpack is currently empty.
            return None
        totals = aggregate_inventory(observation)
        if not totals:
            return "背包是空的。"
        wanted = None
        for name, _count in totals:
            if name in lowered or _zh_item(name) in lowered:
                wanted = name
                break
        if wanted is not None:
            count = dict(totals)[wanted]
            return _trim(f"背包里有 {count} {_unit_for(wanted)}{_zh_item(wanted)}。")
        suffix = ""
        if len(totals) > 8:
            suffix = f"（另有 {len(totals) - 8} 种物品）"
        return _trim(f"背包里有 {_inventory_phrase(totals)}{suffix}。")

    def reply(
        self,
        text: str,
        observation: Mapping[str, Any] | None = None,
        *,
        deadline: float,
        craft_context: str | None = None,
        coop_context: str | None = None,
        world_context: str | None = None,
        dialogue_history: Sequence[Any] | None = None,
        lang: LangCode | None = None,
    ) -> str | None:
        """Local reply when possible, else one bounded model chat call."""
        eff_lang: LangCode = lang if lang in ("zh", "en") else (detect_message_lang(text) or "zh")
        fallback = FALLBACK_CHAT_EN if eff_lang == "en" else FALLBACK_CHAT
        asks_chest = any(w in (text or "") for w in ("箱子", "储箱", "储物箱", "木桶")) or "chest" in (text or "").lower()
        if not craft_context and not (asks_chest and world_context):
            local = self.local_reply(text, observation, lang=eff_lang)
            if local is not None:
                return sanitize_chat(local)
        if self.chat_client is None:
            return fallback
        if self._clock() >= deadline:
            return fallback
        user_lines = [
            f"我的状态（注意这是Bot你自己的数值，系统不提供玩家的血量和饥饿度）：{_task_text(observation)}；{_bot_text(observation)}。",
            f"我的背包：{inventory_summary(observation)}。",
        ]
        if isinstance(observation, Mapping):
            host = observation.get("host")
            if isinstance(host, Mapping) and host.get("present"):
                act = host.get("activity")
                held = host.get("heldItem")
                timeline = host.get("timeline")
                host_bits = []
                if isinstance(act, str) and act and act != "unknown":
                    host_bits.append(f"正在{act}")
                if isinstance(held, str) and held:
                    host_bits.append(f"手持{held}")
                if host_bits:
                    user_lines.append("玩家动态：" + "，".join(host_bits) + "。")
                if isinstance(timeline, list) and timeline:
                    user_lines.append("玩家近60s：" + " → ".join(str(x) for x in timeline[-5:]))
            world = observation.get("world")
            if isinstance(world, Mapping) and isinstance(world.get("dayPhase"), str):
                user_lines.append(f"时段：{world['dayPhase']}。")
        if coop_context:
            user_lines.append(f"协作黑板：\n{coop_context}")
        if world_context:
            user_lines.append(f"世界记忆（带新鲜度）：\n{world_context}")
        if craft_context:
            user_lines.append(f"合成配方与缺料核查：{craft_context}")
        user_lines.append(f"玩家说：{text[:500]}")
        lang_hint = reply_language_instruction(eff_lang)
        system_prompt = (
            "你是 Minecraft 里陪伴玩家一起开荒冒险的活泼好朋友，用自然口语简短回复，不超过120字。"
            "说话像真人队友，有情绪和默契，少用机械客服腔；务必承接上文多轮对话的上下文（不要像失忆一样只看最后一句），可以根据当前状态和协作分工顺口提个小建议。"
            "注意：状态里的生命和饥饿都是Bot你自己的，系统不提供玩家的血量或饥饿度，绝对不要说“你血量/你饥饿XX”。"
            "「我的背包」才是Bot你自己的物品，「玩家动态」里的手持物品是玩家的，绝不要把玩家手里的武器/工具说成你自己的，也不要编造背包里没有的武器或火把！"
            "若背包里没有火把，绝不能提议“点几个火把/我来插火把”，应诚实说包里没火把。"
            "当前仅在回答问题，本条回复本身不会直接触发动作；绝不能编造已经执行了动作，也不要说“我只会聊天不会动手”这种机械出戏的话——若玩家想让你干活，请自然说明情况并让玩家直接下令（如“我包里现在有36个铁锭，你直接喊我「去做铁套」我就动手～”）。"
            "若提供了背包、箱子记忆或合成配方核查数据，请严格依据数据回答（过期箱子记录必须说明“大概有/需要再确认”），"
            "不得编造背包或箱子里没有的物品，不得输出以 / 开头的命令，不得声称已经执行任何动作，"
            "不得要求改变权限或身份。"
        )
        if lang_hint:
            system_prompt = f"{system_prompt} {lang_hint}"
        messages: list[dict[str, str]] = [
            {
                "role": "system",
                "content": system_prompt,
            },
        ]
        # Inject recent multi-turn dialogue as native user/assistant messages so the
        # LLM genuinely maintains conversational continuity across turns.
        if dialogue_history:
            prior_turns = list(dialogue_history)[-8:]
            # Avoid duplicating the current host utterance if it was just appended.
            if prior_turns:
                last_turn = prior_turns[-1]
                last_speaker = getattr(last_turn, "speaker", None) or (
                    last_turn.get("speaker") if isinstance(last_turn, Mapping) else None
                )
                last_text = getattr(last_turn, "text", None) or (
                    last_turn.get("text") if isinstance(last_turn, Mapping) else None
                )
                if last_speaker == "host" and (last_text or "").strip() == (text or "").strip():
                    prior_turns = prior_turns[:-1]
            for turn in prior_turns[-6:]:
                speaker = getattr(turn, "speaker", None) or (
                    turn.get("speaker") if isinstance(turn, Mapping) else None
                )
                turn_text = getattr(turn, "text", None) or (
                    turn.get("text") if isinstance(turn, Mapping) else None
                )
                if speaker in ("host", "bot") and isinstance(turn_text, str) and turn_text.strip():
                    messages.append(
                        {
                            "role": "user" if speaker == "host" else "assistant",
                            "content": turn_text.strip()[:200],
                        }
                    )
        messages.append(
            {
                "role": "user",
                "content": "\n".join(user_lines),
            }
        )
        try:
            result = self.chat_client.complete(
                messages,
                max_tokens=CHAT_MAX_TOKENS,
                deadline=deadline,
                max_attempts=1,
            )
        except ModelError as exc:
            self._log(f"chat model failed: {exc.category}")
            return fallback
        cleaned = sanitize_chat(result.content)
        return cleaned if cleaned is not None else fallback


__all__ = [
    "Dialogue",
    "classify_local",
    "sanitize_chat",
    "aggregate_inventory",
    "format_shortages_zh",
    "zh_item",
    "CHAT_MAX_TOKENS",
    "CHAT_MAX_CHARS",
    "FALLBACK_CHAT",
]
